"""Protocol-slack evaluation for saved vessel-segmentation predictions.

Ticket 28, tool 1.  Read-only over saved prediction PNGs, GT, and FOV masks;
outputs go to ``--out`` (default ``<results-root>/_eval_tools``) and never into
``results/*/perf``.

Why this exists
---------------
A model comparison can move because of the model, or because of evaluation
rules.  This tool re-scores the *same saved predictions* under a matrix of
protocol knobs so the protocol contribution can be quantified ("slack budget":

    gap = Dice(run) - Dice(reference)
    gap_change(knob) = gap(under knob) - gap(under default protocol)

Knobs (each row of the output is one combination)
--------------------------------------------------
threshold ``thr``
    * ``source``       -- ``opt_t`` read from
      ``<results-root>/<train-dataset>/experiments/<run>/perf/training_performance.csv``
      (the value analyze_results.py derived on DRIVE training predictions and
      serialized; it is *not* recomputed here).
    * ``0.5``          -- fixed probability threshold.
    * ``dataset-opt``  -- single threshold maximizing pooled Dice on this
      target dataset, grid ``0..1`` step ``0.005`` (201 points); computed
      separately for each FOV convention because the mask changes the pool.
    * ``image-opt``    -- per-image threshold maximizing that image's Dice on
      the same grid; evaluated as an upper bound.  When aggregated as
      ``pooled``, each image is binarized at its own threshold and the counts
      are pooled; when aggregated as ``per-image-macro`` the mean of the
      per-image maxima is reported (a true oracle upper bound).  The
      ``thr_value`` column is blank for this knob because no single threshold
      is used.
FOV ``fov``
    * ``masked``   -- only pixels where the dataset FOV mask is true
      (analyze_results' current default; required by the FDPR plan).
    * ``unmasked`` -- all pixels, including out-of-FOV pixels.  This is the
      legacy convention under which historical CHASE/STARE rows were stored.
aggregation ``agg``
    * ``pooled``          -- concatenate pixels across images, then compute.
    * ``per-image-macro`` -- compute per image, then take the unweighted mean.
post-processing ``pp``
    * ``none``
    * ``binary_opening3x3`` -- ``skimage.morphology.binary_opening`` with a
      ``3x3`` square footprint applied to the binarized prediction.
    * ``binary_closing3x3`` -- ``binary_closing`` with the same footprint.
    Morphology is applied spatially on the FOV-restricted binary map: pixels
    outside the mask are zeroed before the operation and re-zeroed after it, so
    no component can grow past the FOV boundary.  The threshold is selected on
    the raw (pre-morphology) probabilities; ``pp`` never re-optimizes it.  The
    "upper bound" reading of ``image-opt`` therefore applies to ``pp=none``;
    with a post-processing row the per-image threshold is simply fixed before
    the morphology is applied.

Default combination
-------------------
``source`` + ``masked`` + ``pooled`` + ``none``.  This path reproduces
``analyze_results.py``'s test Dice *exactly* (float equality): it uses the same
PNG/GT/mask readers, the same ``img_as_float`` convention, the same CSV choice
(``test.csv`` for the training dataset, else ``test_all.csv``), and the same
Dice formula (including its empty-input convention).  The known-answer unit
test checks this on synthetic fixtures; a real-data check on DRIVE/LES-AV/
DR-HAGIS/HRF should match the stored ``perf/test_performance.csv`` Dice.  The
historical CHASE/STARE stored rows were produced with *unmasked* evaluation, so
they intentionally differ from the masked default (use ``--ref-run`` or the
CSV to compare like with like).

Metrics
-------
* Dice: ``2*TP/(|GT|+|pred|)`` on the evaluated domain; both-empty returns 1
  (``utils/evaluation.dice_score`` convention).
* MCC: Matthews correlation from the confusion counts; degenerate denominator
  returns 0 (sklearn convention).  Macro MCC is the unweighted mean of the
  per-image MCCs, including those 0 values.
* AUC: probability-ranking AUC (threshold-free, so it does not change with
  ``thr`` or ``pp``), computed exactly from value histograms as
  ``(sum_pos #neg_below + 0.5 #neg_equal) / (n_pos*n_neg)``.  Pooled rows use
  the merged histogram; macro rows average per-image AUCs that are defined.

Out of scope (residual uncertainty in any comparison)
-----------------------------------------------------
These knobs live *before* the saved prediction and cannot be recovered from
the PNGs, so this tool deliberately does not model them:
    * CLAHE / contrast preprocessing at inference,
    * input resizing / interpolation policy,
    * test-time augmentation (flips, averaging).
They remain residual uncertainty when comparing against a paper whose
inference pipeline differs; only threshold/FOV/aggregation/post-processing
slack is quantified here.

CLI
---
    python tools/protocol_slack.py --results-root results \
        --run <run> [--ref-run <run>] [--out <dir>]
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from skimage.morphology import closing, opening

import eval_common as ec

THR_KNOBS: Sequence[str] = ("source", "0.5", "dataset-opt", "image-opt")
FOV_KNOBS: Sequence[str] = ("masked", "unmasked")
AGG_KNOBS: Sequence[str] = ("pooled", "per-image-macro")
PP_KNOBS: Sequence[str] = ("none", "binary_opening3x3", "binary_closing3x3")

DEFAULT_COMBO = ("source", "masked", "pooled", "none")
_PP_FOOTPRINT = np.ones((3, 3), dtype=bool)
_PP_FUNCS = {
    "binary_opening3x3": opening,
    "binary_closing3x3": closing,
}


@dataclass
class ImageStats:
    """Exact value histogram for one image on one FOV domain.

    Prediction PNGs are 8-bit, so the set of possible scores is small even for
    large images.  Storing unique float values plus counts lets every
    thresholded quantity (TP/FP/FN/TN, Dice, MCC) and the ranking AUC be
    computed exactly without holding pooled pixel arrays.
    """

    values: np.ndarray
    counts: np.ndarray
    suffix: np.ndarray
    values_pos: np.ndarray
    counts_pos: np.ndarray
    suffix_pos: np.ndarray
    n_gt: int
    n_pix: int

    @classmethod
    def from_arrays(cls, pred_values: np.ndarray, gt_values: np.ndarray):
        values, counts = np.unique(pred_values, return_counts=True)
        values = np.asarray(values, dtype=np.float64)
        counts = np.asarray(counts, dtype=np.int64)
        suffix = _suffix_sum(counts)

        positive = pred_values[np.asarray(gt_values, dtype=bool)]
        if positive.size:
            values_pos, counts_pos = np.unique(positive, return_counts=True)
            values_pos = np.asarray(values_pos, dtype=np.float64)
            counts_pos = np.asarray(counts_pos, dtype=np.int64)
        else:
            values_pos = np.empty(0, dtype=np.float64)
            counts_pos = np.empty(0, dtype=np.int64)
        suffix_pos = _suffix_sum(counts_pos)
        return cls(
            values=values,
            counts=counts,
            suffix=suffix,
            values_pos=values_pos,
            counts_pos=counts_pos,
            suffix_pos=suffix_pos,
            n_gt=int(np.asarray(gt_values, dtype=bool).sum()),
            n_pix=int(np.asarray(gt_values).size),
        )

    def confusion(self, threshold: float) -> Tuple[int, int, int, int]:
        n_pred = _count_above(self.values, self.suffix, threshold)
        tp = _count_above(self.values_pos, self.suffix_pos, threshold)
        fp = n_pred - tp
        fn = self.n_gt - tp
        tn = self.n_pix - n_pred - fn
        return int(tp), int(fp), int(fn), int(tn)


def _suffix_sum(counts: np.ndarray) -> np.ndarray:
    """``suffix[i]`` is the sum of ``counts[i:]``; last entry is 0."""
    if counts.size == 0:
        return np.zeros(1, dtype=np.int64)
    return np.concatenate(
        (np.cumsum(counts[::-1], dtype=np.int64)[::-1], np.zeros(1, dtype=np.int64))
    )


def _count_above(values: np.ndarray, suffix: np.ndarray, threshold: float) -> int:
    """Exact count of values strictly greater than ``threshold``."""
    if values.size == 0:
        return 0
    index = int(np.searchsorted(values, threshold, side="right"))
    return int(suffix[index])


def _merge_values(
    values: np.ndarray, counts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge duplicate score values from several images."""
    if values.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    order = np.argsort(values, kind="mergesort")
    values = values[order]
    counts = counts[order]
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    return values[starts], np.add.reduceat(counts, starts)


def merge_stats(stats: Iterable[ImageStats]) -> ImageStats:
    """Combine per-image histograms into a pooled histogram."""
    stats = list(stats)
    values, counts = _merge_values(
        np.concatenate([s.values for s in stats]),
        np.concatenate([s.counts for s in stats]),
    )
    values_pos, counts_pos = _merge_values(
        np.concatenate([s.values_pos for s in stats]),
        np.concatenate([s.counts_pos for s in stats]),
    )
    return ImageStats(
        values=values,
        counts=counts,
        suffix=_suffix_sum(counts),
        values_pos=values_pos,
        counts_pos=counts_pos,
        suffix_pos=_suffix_sum(counts_pos),
        n_gt=sum(s.n_gt for s in stats),
        n_pix=sum(s.n_pix for s in stats),
    )


def auc_from_stats(stats: ImageStats) -> float:
    """Exact Mann-Whitney AUC from value histograms (0.5 for ties)."""
    n_pos = stats.n_gt
    n_neg = stats.n_pix - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    indices = np.searchsorted(stats.values, stats.values_pos)
    cumulative_all = np.cumsum(stats.counts)
    counts_at = stats.counts[indices]
    below_all = cumulative_all[indices] - counts_at
    cumulative_pos = np.cumsum(stats.counts_pos)
    below_pos = cumulative_pos - stats.counts_pos
    below_neg = below_all - below_pos
    equal_neg = counts_at - stats.counts_pos
    numerator = float(
        (stats.counts_pos * (below_neg + 0.5 * equal_neg)).sum()
    )
    return numerator / float(n_pos * n_neg)


def dice_from_confusion(tp: int, fp: int, fn: int) -> float:
    return ec.dice_from_confusion(tp, n_gt=tp + fn, n_pred=tp + fp)


def mcc_from_confusion(tp: int, fp: int, fn: int, tn: int) -> float:
    return ec.mcc_from_confusion(tp, fp, fn, tn)


def combine_confusions(
    confusions: Sequence[Tuple[int, int, int, int]]
) -> Tuple[int, int, int, int]:
    tp = sum(c[0] for c in confusions)
    fp = sum(c[1] for c in confusions)
    fn = sum(c[2] for c in confusions)
    tn = sum(c[3] for c in confusions)
    return tp, fp, fn, tn


def metrics_from_confusions(
    confusions: Sequence[Tuple[int, int, int, int]], aggregation: str
) -> Tuple[float, float]:
    """Return ``(dice, mcc)`` for pooled or per-image-macro aggregation."""
    if not confusions:
        return float("nan"), float("nan")
    if aggregation == "pooled":
        tp, fp, fn, tn = combine_confusions(confusions)
        return dice_from_confusion(tp, fp, fn), mcc_from_confusion(tp, fp, fn, tn)
    dices = [dice_from_confusion(tp, fp, fn) for tp, fp, fn, _ in confusions]
    mccs = [mcc_from_confusion(tp, fp, fn, tn) for tp, fp, fn, tn in confusions]
    return float(np.mean(dices)), float(np.mean(mccs))


def _nanmean(values: Sequence[float]) -> float:
    finite = [v for v in values if v == v]
    return float(np.mean(finite)) if finite else float("nan")


def aggregate_auc(stats: Sequence[ImageStats], aggregation: str) -> float:
    if aggregation == "pooled":
        return auc_from_stats(merge_stats(stats))
    return _nanmean([auc_from_stats(s) for s in stats])


def _pooled_dice_at(stats: Sequence[ImageStats], threshold: float) -> float:
    tp = fp = fn = 0
    for item in stats:
        c_tp, c_fp, c_fn, _ = item.confusion(threshold)
        tp += c_tp
        fp += c_fp
        fn += c_fn
    return dice_from_confusion(tp, fp, fn)


def choose_dataset_threshold(
    stats: Sequence[ImageStats], grid: np.ndarray = ec.THRESHOLD_GRID
) -> float:
    """Threshold maximizing pooled Dice (ties keep the lowest threshold)."""
    dices = np.array([_pooled_dice_at(stats, t) for t in grid])
    return float(grid[int(np.argmax(dices))])


def choose_image_thresholds(
    stats: Sequence[ImageStats], grid: np.ndarray = ec.THRESHOLD_GRID
) -> Tuple[List[float], List[float]]:
    thresholds: List[float] = []
    best_dices: List[float] = []
    for item in stats:
        dices = np.array(
            [dice_from_confusion(*item.confusion(t)[:3]) for t in grid]
        )
        index = int(np.argmax(dices))
        thresholds.append(float(grid[index]))
        best_dices.append(float(dices[index]))
    return thresholds, best_dices


@dataclass
class FovPlan:
    fov: str
    stats: List[ImageStats]
    dataset_opt: float
    image_opts: List[float]


def build_fov_plan(fov: str, stats: List[ImageStats]) -> FovPlan:
    image_opts, _ = choose_image_thresholds(stats)
    return FovPlan(
        fov=fov,
        stats=stats,
        dataset_opt=choose_dataset_threshold(stats),
        image_opts=image_opts,
    )


def _threshold_value(
    plan: FovPlan, knob: str, source_threshold: float, image_index: int
) -> float:
    if knob == "source":
        return source_threshold
    if knob == "0.5":
        return 0.5
    if knob == "dataset-opt":
        return plan.dataset_opt
    if knob == "image-opt":
        return plan.image_opts[image_index]
    raise ValueError("unknown threshold knob {!r}".format(knob))


def _confusions_for_knob(
    plan: FovPlan, knob: str, source_threshold: float
) -> List[Tuple[int, int, int, int]]:
    if knob == "image-opt":
        return [s.confusion(t) for s, t in zip(plan.stats, plan.image_opts)]
    threshold = _threshold_value(plan, knob, source_threshold, 0)
    return [s.confusion(threshold) for s in plan.stats]


def _apply_pp(binary: np.ndarray, kind: str) -> np.ndarray:
    if kind == "none":
        return binary
    # ``mode='ignore'`` preserves the historical binary_* border semantics:
    # pixels outside the array are not treated as foreground.
    return _PP_FUNCS[kind](
        binary, footprint=_PP_FOOTPRINT, mode="ignore"
    )


def _confusion_maps(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    threshold: float,
    fov: str,
    pp_kind: str,
) -> Tuple[int, int, int, int]:
    if fov == "masked":
        domain = mask
        binary = (pred > threshold) & domain
        binary = _apply_pp(binary, pp_kind) & domain
        target = gt & domain
        tp = int(np.logical_and(binary, target).sum())
        fp = int(np.logical_and(binary, np.logical_not(target)).sum())
        fn = int(np.logical_and(target, np.logical_not(binary)).sum())
        tn = int(
            np.logical_and(
                domain, np.logical_and(np.logical_not(binary), np.logical_not(target))
            ).sum()
        )
    else:
        binary = _apply_pp(pred > threshold, pp_kind)
        target = gt
        tp = int(np.logical_and(binary, target).sum())
        fp = int(np.logical_and(binary, np.logical_not(target)).sum())
        fn = int(np.logical_and(target, np.logical_not(binary)).sum())
        tn = int(
            np.logical_and(np.logical_not(binary), np.logical_not(target)).sum()
        )
    return tp, fp, fn, tn


def _row(
    run: str,
    dataset: str,
    threshold_knob: str,
    threshold_value,
    fov: str,
    aggregation: str,
    pp: str,
    confusions: Sequence[Tuple[int, int, int, int]],
    auc: float,
    source_threshold: float,
) -> Dict[str, object]:
    dice, mcc = metrics_from_confusions(confusions, aggregation)
    tp, fp, fn, tn = combine_confusions(confusions)
    return {
        "run": run,
        "dataset": dataset,
        "thr_knob": threshold_knob,
        "thr_value": threshold_value,
        # Exact serialization (ticket 53 fix 4); the decimal float columns may
        # lose a ULP through CSV readers, the hex columns never do.
        "thr_value_hex": (
            ec.threshold_to_hex(threshold_value)
            if threshold_value is not None
            else None
        ),
        "source_thr": source_threshold,
        "source_thr_hex": ec.threshold_to_hex(source_threshold),
        "fov": fov,
        "agg": aggregation,
        "pp": pp,
        "dice": dice,
        "mcc": mcc,
        "auc": auc,
        "n_images": len(confusions),
        "n_pixels": tp + fp + fn + tn,
        "n_gt_positive": tp + fn,
        "n_pred_positive": tp + fp,
    }


def evaluate_dataset(
    results_root: str,
    data_root: str,
    dataset: str,
    run: str,
    source_threshold: float,
    train_dataset: str,
) -> List[Dict[str, object]]:
    """Evaluate one dataset/run under the full knob matrix."""
    stats_by_fov: Dict[str, List[ImageStats]] = {
        fov: [] for fov in FOV_KNOBS
    }
    for record in ec.iter_dataset_images(
        results_root, data_root, dataset, run, train_dataset
    ):
        for fov in FOV_KNOBS:
            pred_values, gt_values = ec.masked_domain(
                record.pred, record.gt, record.mask, fov == "masked"
            )
            stats_by_fov[fov].append(
                ImageStats.from_arrays(pred_values, gt_values)
            )

    plans = {fov: build_fov_plan(fov, stats_by_fov[fov]) for fov in FOV_KNOBS}
    aucs = {
        (fov, aggregation): aggregate_auc(plans[fov].stats, aggregation)
        for fov in FOV_KNOBS
        for aggregation in AGG_KNOBS
    }

    rows: List[Dict[str, object]] = []
    for fov in FOV_KNOBS:
        plan = plans[fov]
        for threshold_knob in THR_KNOBS:
            confusions = _confusions_for_knob(
                plan, threshold_knob, source_threshold
            )
            threshold_value = (
                None
                if threshold_knob == "image-opt"
                else _threshold_value(plan, threshold_knob, source_threshold, 0)
            )
            for aggregation in AGG_KNOBS:
                rows.append(
                    _row(
                        run,
                        dataset,
                        threshold_knob,
                        threshold_value,
                        fov,
                        aggregation,
                        "none",
                        confusions,
                        aucs[(fov, aggregation)],
                        source_threshold,
                    )
                )

    # Second pass: morphology needs the spatial binary map, which is not
    # recoverable from histograms.  Images are reloaded one at a time so peak
    # memory stays at roughly one image.
    pp_confusions: Dict[
        Tuple[str, str, str], List[Tuple[int, int, int, int]]
    ] = {
        (fov, threshold_knob, pp_kind): []
        for fov in FOV_KNOBS
        for threshold_knob in THR_KNOBS
        for pp_kind in PP_KNOBS[1:]
    }
    second_pass = ec.iter_dataset_images(
        results_root, data_root, dataset, run, train_dataset
    )
    for image_index, record in enumerate(second_pass):
        for fov in FOV_KNOBS:
            plan = plans[fov]
            for threshold_knob in THR_KNOBS:
                threshold = _threshold_value(
                    plan, threshold_knob, source_threshold, image_index
                )
                for pp_kind in PP_KNOBS[1:]:
                    pp_confusions[(fov, threshold_knob, pp_kind)].append(
                        _confusion_maps(
                            record.pred,
                            record.gt,
                            record.mask,
                            threshold,
                            fov,
                            pp_kind,
                        )
                    )

    for fov in FOV_KNOBS:
        plan = plans[fov]
        for threshold_knob in THR_KNOBS:
            threshold_value = (
                None
                if threshold_knob == "image-opt"
                else _threshold_value(plan, threshold_knob, source_threshold, 0)
            )
            for pp_kind in PP_KNOBS[1:]:
                confusions = pp_confusions[(fov, threshold_knob, pp_kind)]
                for aggregation in AGG_KNOBS:
                    rows.append(
                        _row(
                            run,
                            dataset,
                            threshold_knob,
                            threshold_value,
                            fov,
                            aggregation,
                            pp_kind,
                            confusions,
                            aucs[(fov, aggregation)],
                            source_threshold,
                        )
                    )
    return rows


def _select(
    rows: List[Dict[str, object]],
    dataset: str,
    threshold_knob: str,
    fov: str,
    aggregation: str,
    pp: str,
) -> Optional[Dict[str, object]]:
    for row in rows:
        if (
            row["dataset"] == dataset
            and row["thr_knob"] == threshold_knob
            and row["fov"] == fov
            and row["agg"] == aggregation
            and row["pp"] == pp
        ):
            return row
    return None


def slack_budget(
    run_rows: List[Dict[str, object]],
    ref_rows: List[Dict[str, object]],
    run: str,
    ref_run: str,
) -> pd.DataFrame:
    """One-at-a-time knob decomposition of the run-vs-reference gap."""
    datasets = [
        d
        for d in dict.fromkeys(row["dataset"] for row in run_rows)
        if any(row["dataset"] == d for row in ref_rows)
    ]
    variants = [
        ("default", "source/masked/pooled/none"),
        ("thr", "0.5"),
        ("thr", "dataset-opt"),
        ("thr", "image-opt"),
        ("fov", "unmasked"),
        ("agg", "per-image-macro"),
        ("pp", "binary_opening3x3"),
        ("pp", "binary_closing3x3"),
    ]
    records: List[Dict[str, object]] = []
    for dataset in datasets:
        run_default = _select(run_rows, dataset, *DEFAULT_COMBO)
        ref_default = _select(ref_rows, dataset, *DEFAULT_COMBO)
        if run_default is None or ref_default is None:
            continue
        default_gap = run_default["dice"] - ref_default["dice"]
        for knob, value in variants:
            if knob == "default":
                run_row, ref_row = run_default, ref_default
            elif knob == "thr":
                run_row = _select(run_rows, dataset, value, "masked", "pooled", "none")
                ref_row = _select(ref_rows, dataset, value, "masked", "pooled", "none")
            elif knob == "fov":
                run_row = _select(run_rows, dataset, "source", value, "pooled", "none")
                ref_row = _select(ref_rows, dataset, "source", value, "pooled", "none")
            elif knob == "agg":
                run_row = _select(run_rows, dataset, "source", "masked", value, "none")
                ref_row = _select(ref_rows, dataset, "source", "masked", value, "none")
            else:  # pp
                run_row = _select(run_rows, dataset, "source", "masked", "pooled", value)
                ref_row = _select(ref_rows, dataset, "source", "masked", "pooled", value)
            if run_row is None or ref_row is None:
                continue
            gap = run_row["dice"] - ref_row["dice"]
            records.append(
                {
                    "dataset": dataset,
                    "knob": knob,
                    "value": value,
                    "run": run,
                    "ref_run": ref_run,
                    "run_default_dice": run_default["dice"],
                    "run_dice": run_row["dice"],
                    "run_shift": run_row["dice"] - run_default["dice"],
                    "ref_default_dice": ref_default["dice"],
                    "ref_dice": ref_row["dice"],
                    "ref_shift": ref_row["dice"] - ref_default["dice"],
                    "gap_default": default_gap,
                    "gap_knob": gap,
                    "gap_change": gap - default_gap,
                }
            )
    return pd.DataFrame(records)


def _format_knob(thr: str, fov: str, agg: str, pp: str) -> str:
    agg_short = "pool" if agg == "pooled" else "macro"
    pp_short = {
        "none": "none",
        "binary_opening3x3": "open",
        "binary_closing3x3": "close",
    }[pp]
    thr_short = {
        "source": "src",
        "0.5": "0.5",
        "dataset-opt": "ds-opt",
        "image-opt": "img-opt",
    }[thr]
    return "{}/{}/{}/{}".format(thr_short, fov, agg_short, pp_short)


def print_summary(
    rows: List[Dict[str, object]], run: str, ref_run: Optional[str] = None
) -> None:
    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    print()
    print("== protocol slack: run {}{} ==".format(
        run, "" if ref_run is None else " (vs {})".format(ref_run)
    ))
    header = "{:<10} {:>8} {:>8} {:>7} {:>8} {:>8} {:>18}".format(
        "dataset", "def_dice", "def_mcc", "def_auc", "max_dice", "min_dice", "max_knob"
    )
    print(header)
    print("-" * len(header))
    for dataset in datasets:
        subset = [row for row in rows if row["dataset"] == dataset]
        default = _select(rows, dataset, *DEFAULT_COMBO)
        best = max(subset, key=lambda row: row["dice"])
        worst = min(subset, key=lambda row: row["dice"])
        print(
            "{:<10} {:>8.4f} {:>8.4f} {:>7.4f} {:>8.4f} {:>8.4f} {:>18}".format(
                dataset,
                default["dice"],
                default["mcc"],
                default["auc"],
                best["dice"],
                worst["dice"],
                _format_knob(
                    best["thr_knob"], best["fov"], best["agg"], best["pp"]
                ),
            )
        )


def _mean_or_nan(values: Sequence[float]) -> float:
    finite = [v for v in values if v == v]
    return float(np.mean(finite)) if finite else float("nan")


def print_budget(budget: pd.DataFrame) -> None:
    if budget.empty:
        print("\n== slack budget: no overlapping datasets ==")
        return
    print("\n== slack budget (dataset mean; one knob changed at a time) ==")
    header = "{:<12} {:>24} {:>10} {:>10} {:>11} {:>9} {:>11} {:>3}".format(
        "knob", "value", "ref_shift", "run_shift", "gap_default",
        "gap_knob", "gap_change", "n",
    )
    print(header)
    print("-" * len(header))
    order = [
        ("default", "source/masked/pooled/none"),
        ("thr", "0.5"),
        ("thr", "dataset-opt"),
        ("thr", "image-opt"),
        ("fov", "unmasked"),
        ("agg", "per-image-macro"),
        ("pp", "binary_opening3x3"),
        ("pp", "binary_closing3x3"),
    ]
    for knob, value in order:
        subset = budget[(budget["knob"] == knob) & (budget["value"] == value)]
        if subset.empty:
            continue
        print(
            "{:<12} {:>24} {:>10.4f} {:>10.4f} {:>11.4f} {:>9.4f} {:>11.4f} {:>3}".format(
                knob,
                value,
                _mean_or_nan(subset["ref_shift"].tolist()),
                _mean_or_nan(subset["run_shift"].tolist()),
                _mean_or_nan(subset["gap_default"].tolist()),
                _mean_or_nan(subset["gap_knob"].tolist()),
                _mean_or_nan(subset["gap_change"].tolist()),
                len(subset),
            )
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-score saved predictions under a protocol knob matrix."
    )
    parser.add_argument(
        "--results-root", default="results", help="root containing <dataset>/experiments/<run>"
    )
    parser.add_argument("--run", required=True, help="run name (experiments/<run>)")
    parser.add_argument("--ref-run", default=None, help="optional reference run")
    parser.add_argument(
        "--out",
        default=None,
        help="output directory (default <results-root>/_eval_tools)",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="root containing <dataset>/test(.all).csv (default: auto-detect)",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="datasets to evaluate (default: CHASEDB STARE AV-WIDE LES-AV "
        "DR-HAGIS HRF DRIVE)",
    )
    parser.add_argument(
        "--train-dataset",
        default="DRIVE",
        help="source dataset used for the opt_t CSV and test-CSV rule",
    )
    parser.add_argument(
        "--source-threshold",
        type=float,
        default=None,
        help="override the per-run opt_t threshold (for tests/experiments)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    results_root = args.results_root
    out_dir = args.out or osp.join(results_root, "_eval_tools")
    os.makedirs(out_dir, exist_ok=True)
    data_root = ec.resolve_data_root(results_root, args.data_root)
    datasets = list(args.datasets) if args.datasets else list(
        ec.DEFAULT_ALL_DATASETS
    )
    if args.ref_run is not None and args.ref_run == args.run:
        raise SystemExit("--ref-run must differ from --run")

    def threshold_for(run_name: str) -> float:
        if args.source_threshold is not None:
            return float(args.source_threshold)
        return ec.read_source_threshold(
            results_root, run_name, args.train_dataset
        )

    run_threshold = threshold_for(args.run)
    ref_threshold = (
        threshold_for(args.ref_run) if args.ref_run is not None else None
    )

    run_rows: List[Dict[str, object]] = []
    ref_rows: List[Dict[str, object]] = []
    for dataset in datasets:
        try:
            run_rows.extend(
                evaluate_dataset(
                    results_root,
                    data_root,
                    dataset,
                    args.run,
                    run_threshold,
                    args.train_dataset,
                )
            )
        except ec.DatasetUnavailable as exc:
            print("SKIP {}: {}".format(dataset, exc))
            continue
        print("evaluated {} for {}".format(dataset, args.run))
        if args.ref_run is not None:
            try:
                ref_rows.extend(
                    evaluate_dataset(
                        results_root,
                        data_root,
                        dataset,
                        args.ref_run,
                        ref_threshold,
                        args.train_dataset,
                    )
                )
            except ec.DatasetUnavailable as exc:
                print("SKIP ref {}: {}".format(dataset, exc))
                continue
            print("evaluated {} for {}".format(dataset, args.ref_run))

    if not run_rows:
        print("no datasets evaluated for run {}".format(args.run))
        return 1

    run_frame = pd.DataFrame(run_rows)
    run_csv = osp.join(out_dir, "protocol_slack_{}.csv".format(args.run))
    # NIT-1: explicit exact float writing on threshold-bearing CSVs; the
    # canonical threshold identity is the *_hex columns.
    run_frame.to_csv(run_csv, index=False, float_format=ec.exact_float_format)
    print("\nwrote {}".format(run_csv))

    if args.ref_run is not None and ref_rows:
        ref_frame = pd.DataFrame(ref_rows)
        ref_csv = osp.join(out_dir, "protocol_slack_{}.csv".format(args.ref_run))
        ref_frame.to_csv(ref_csv, index=False, float_format=ec.exact_float_format)
        print("wrote {}".format(ref_csv))

        budget = slack_budget(run_rows, ref_rows, args.run, args.ref_run)
        budget_csv = osp.join(
            out_dir,
            "slack_budget_{}_vs_{}.csv".format(args.run, args.ref_run),
        )
        budget.to_csv(budget_csv, index=False, float_format=ec.exact_float_format)
        print("wrote {}".format(budget_csv))
        print_budget(budget)
    elif args.ref_run is not None:
        print("no reference predictions evaluated; budget table skipped")

    print_summary(run_rows, args.run, args.ref_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
