"""Thin-vessel failure-proxy metrics for saved predictions (ticket 28, tool 2).

Read-only over saved prediction PNGs, GT, and FOV masks.  Every metric is
computed at the run's extracted source threshold (``opt_t`` from
``training_performance.csv``) on the FOV-masked domain by default, matching the
declared source-only DG protocol.  Outputs go to ``--out``.

What the proxy measures (and what it does not)
----------------------------------------------
These are cheap DIAGNOSTIC proxies computed on binarized maps, not a
branch-level topology evaluation:

* The "thin band" is defined by a fixed pixel EDT radius, so the outer rim of
  a THICK vessel (and of a FOV-clipped thick blob) counts as "thin" while its
  interior does not.  ``thin_recall`` and ``skeleton_coverage`` are recall
  only: they cannot see spurious predicted pixels (a thick or over-predicted
  mask inflates them).  Fixed pixel radii also change meaning across
  resolutions (~6x across the declared datasets).
* The connectivity score counts matched-branch continuity failures.  A GT
  branch is a connected component of the dilated GT corridor; a branch with
  more than one predicted fragment contributes one failure per extra fragment
  (a break) and a branch with no predicted fragment contributes one failure
  (a MISS).  **Missing branches count as failures** (the chosen ticket-53
  policy): an empty or absent prediction pays one failure per branch and can
  never score as best, in contrast to the legacy raw fragment count below.
* Scope note (review findings F-1 + adjudication): the per-defect scale is
  unit -- ``(k - 1)`` failures for a branch broken into ``k`` predicted
  fragments, ``1`` for a missed branch -- and every defect is counted once.
  Spurious bridges between branches and detached false-positive islands are
  UNPENALIZED by this proxy (a bridge merges fragments without breaking
  per-branch continuity; an island outside the corridor is invisible), so
  pair this score with Dice or a precision measure (Reviewer A's design pairs
  branch continuity with prediction precision).
* ``connectivity_components`` is the legacy raw count of predicted fragments
  inside the corridor, kept as a labeled diagnostic only (it is not normalized
  by vessel length and an absent prediction trivially yields 0 fragments --
  never rank runs on this column alone).  Compare runs on the same dataset
  only.

Formulas (per image; ``GT`` and ``pred`` are binary on the FOV domain)
---------------------------------------------------------------------
Thin-GT recall
    ``GT_thin = GT & (EDT(GT) <= r)`` where ``EDT`` is
    ``scipy.ndimage.distance_transform_edt`` evaluated on the binary GT: each
    GT pixel's Euclidean distance to the nearest background pixel.  ``r`` is
    ``--thin-radius`` (default 2).  A 1-px vessel has EDT 1 everywhere, so it is
    fully "thin"; the interior of a thick blob has EDT > r and is excluded
    (its boundary band within r px of background remains).  The metric is
    ``|pred & GT_thin| / |GT_thin|``, averaged over images with a non-empty
    ``GT_thin``.  Images with no thin GT are reported as NaN and excluded from
    the mean.
Skeleton coverage
    ``skel = skeletonize(GT)`` (``skimage.morphology.skeletonize``), and
    ``coverage = |skel & dilate1(pred)| / |skel|``.  ``dilate1`` is one binary
    dilation iteration with skimage's default 3x3 cross footprint (1 px in the
    four axis directions, diagonal neighbours not included).  Higher is better.
    Images with no skeleton pixels (empty GT) are NaN.
Connectivity failure score (primary; lower is better)
    ``corridor = dilate2(GT)`` (two dilation iterations, default footprint);
    GT branches are the 8-connected components of ``corridor``; predicted
    fragments are the 8-connected components of ``pred & corridor``.  Per
    branch, ``connectivity_failures`` adds ``max(0, fragments - 1)`` for a
    broken branch and ``+1`` for a missed branch.  ``connectivity_coverage``
    is the fraction of branches detected at least once (explicit coverage).
    Images with no GT branch are NaN and excluded from the means.  A perfect
    prediction scores 0; an absent prediction scores one failure per branch.
Connectivity proxy (legacy diagnostic; lower is better, NOT a score)
    ``components = label(pred & dilate2(GT), connectivity=2).max()`` where
    ``label`` uses 8-connectivity.  A prediction broken into many pieces
    inside the GT corridor yields a larger count.  Note this is a raw
    component *count*, not normalised by vessel length, so compare runs on
    the same dataset only.

Choices:
* Threshold: the same ``opt_t`` source threshold used for the main protocol
  table (override with ``--source-threshold`` for tests).  Every
  threshold-bearing CSV written by this tool carries an exact ``threshold_hex``
  companion (``float.hex()``; ticket 53 fix 4) and is written with the exact
  float formatter, so CSV round-trips never alter a threshold at bin
  boundaries.
* FOV: ``--fov masked`` (default) restricts both GT and prediction to the mask;
  ``--fov unmasked`` is available only for legacy-provenance comparisons.
* Prediction binarization is ``pred > threshold`` exactly as analyze_results.

CLI
---
    python tools/thin_vessel_metrics.py --results-root results --run <run> \
        [--thin-radius 2] [--out <dir>]
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from skimage.measure import label
from skimage.morphology import dilation, skeletonize

import eval_common as ec


def image_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    threshold: float,
    thin_radius: float = 2.0,
    fov: str = "masked",
) -> Dict[str, float]:
    """Compute thin-recall / skeleton-coverage / connectivity for one image."""
    if fov == "masked":
        domain = mask
    elif fov == "unmasked":
        domain = np.ones_like(gt, dtype=bool)
    else:
        raise ValueError("unknown FOV convention {!r}".format(fov))

    target = np.logical_and(gt, domain)
    binary = np.logical_and(pred > threshold, domain)

    distance = distance_transform_edt(target)
    thin = np.logical_and(target, distance <= float(thin_radius))
    n_thin = int(thin.sum())
    thin_recall = (
        float(np.logical_and(binary, thin).sum()) / n_thin
        if n_thin > 0
        else float("nan")
    )

    # One dilate1(pred) serves the skeleton-coverage support check (hoisted
    # once per image; review finding F-2).
    supported = dilation(binary, mode="ignore")
    skeleton = skeletonize(target)
    n_skeleton = int(skeleton.sum())
    if n_skeleton > 0:
        skeleton_coverage = (
            float(np.logical_and(skeleton, supported).sum()) / n_skeleton
        )
    else:
        skeleton_coverage = float("nan")

    # One dilate2(GT) corridor serves both the legacy fragment count and the
    # per-branch failure score.
    corridor = dilation(
        dilation(target, mode="ignore"), mode="ignore"
    )
    components_map = np.logical_and(binary, corridor)
    components = (
        int(label(components_map, connectivity=2).max())
        if components_map.any()
        else 0
    )

    # Ticket 53 fix 2 (canonical per-branch semantics): matched-branch
    # continuity failures.  Missing branches count as failures, so an absent
    # prediction scores one failure per GT branch instead of the legacy
    # "0 components looks optimal".
    branch_labels = label(corridor, connectivity=2)
    n_branches = int(branch_labels.max())
    fragment_labels = label(components_map, connectivity=2)
    n_missed = 0
    n_failures = 0
    for branch_id in range(1, n_branches + 1):
        branch_mask = branch_labels == branch_id
        fragments = set(np.unique(fragment_labels[branch_mask & components_map]))
        fragments.discard(0)
        n_fragments = len(fragments)
        if n_fragments == 0:
            n_missed += 1
            n_failures += 1
        else:
            n_failures += max(0, n_fragments - 1)
    if n_branches > 0:
        coverage = float(n_branches - n_missed) / n_branches
    else:
        coverage = float("nan")

    return {
        "thin_recall": thin_recall,
        "skeleton_coverage": skeleton_coverage,
        "connectivity_components": float(components),
        "connectivity_failures": (
            float(n_failures) if n_branches > 0 else float("nan")
        ),
        "connectivity_coverage": coverage,
        "n_gt_branches": n_branches,
        "n_missed_branches": n_missed,
        "n_thin_pixels": n_thin,
        "n_skeleton_pixels": n_skeleton,
        "n_pred_pixels": int(binary.sum()),
        "n_gt_pixels": int(target.sum()),
    }


def evaluate_run(
    results_root: str,
    data_root: str,
    run: str,
    datasets: Sequence[str],
    threshold: float,
    train_dataset: str,
    thin_radius: float,
    fov: str,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for dataset in datasets:
        try:
            records = ec.iter_dataset_images(
                results_root, data_root, dataset, run, train_dataset
            )
            for record in records:
                metrics = image_metrics(
                    record.pred,
                    record.gt,
                    record.mask,
                    threshold,
                    thin_radius=thin_radius,
                    fov=fov,
                )
                rows.append(
                    {
                        "run": run,
                        "dataset": dataset,
                        "image": record.name,
                        "threshold": threshold,
                        "threshold_hex": ec.threshold_to_hex(threshold),
                        "thin_radius": thin_radius,
                        "fov": fov,
                        **metrics,
                    }
                )
            print("evaluated {} for {}".format(dataset, run))
        except ec.DatasetUnavailable as exc:
            print("SKIP {}: {}".format(dataset, exc))
    return pd.DataFrame(rows)


def dataset_means(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    grouped = frame.groupby(["run", "dataset"], sort=False)
    records: List[Dict[str, object]] = []
    for (run, dataset), group in grouped:
        thin = group["thin_recall"].to_numpy(dtype=float)
        coverage = group["skeleton_coverage"].to_numpy(dtype=float)
        components = group["connectivity_components"].to_numpy(dtype=float)
        failures = group["connectivity_failures"].to_numpy(dtype=float)
        branch_coverage = group["connectivity_coverage"].to_numpy(dtype=float)
        thin_defined = thin[~np.isnan(thin)]
        coverage_defined = coverage[~np.isnan(coverage)]
        failures_defined = failures[~np.isnan(failures)]
        branch_coverage_defined = branch_coverage[~np.isnan(branch_coverage)]
        records.append(
            {
                "run": run,
                "dataset": dataset,
                "threshold": float(group["threshold"].iloc[0]),
                "threshold_hex": str(group["threshold_hex"].iloc[0]),
                "thin_radius": float(group["thin_radius"].iloc[0]),
                "fov": str(group["fov"].iloc[0]),
                "n_images": int(len(group)),
                "n_thin_defined": int(thin_defined.size),
                "thin_recall_mean": float(thin_defined.mean())
                if thin_defined.size
                else float("nan"),
                "skeleton_coverage_mean": float(coverage_defined.mean())
                if coverage_defined.size
                else float("nan"),
                "n_failures_defined": int(failures_defined.size),
                "connectivity_failures_mean": float(failures_defined.mean())
                if failures_defined.size
                else float("nan"),
                "connectivity_coverage_mean": float(
                    branch_coverage_defined.mean()
                )
                if branch_coverage_defined.size
                else float("nan"),
                "connectivity_components_mean": float(components.mean()),
                "connectivity_components_sd": float(components.std(ddof=1))
                if components.size > 1
                else float("nan"),
            }
        )
    return pd.DataFrame(records)


def print_means(means: pd.DataFrame, run: str) -> None:
    print()
    print("== thin-vessel metrics: run {} ==".format(run))
    if means.empty:
        print("no datasets evaluated")
        return
    header = "{:<10} {:>5} {:>11} {:>11} {:>11} {:>10} {:>10}".format(
        "dataset", "n", "thin_recall", "skel_cov", "failures", "branch_cov",
        "radius"
    )
    print(header)
    print("-" * len(header))
    for _, row in means.iterrows():
        print(
            "{:<10} {:>5d} {:>11.4f} {:>11.4f} {:>11.2f} {:>10.4f} {:>10.1f}".format(
                row["dataset"],
                int(row["n_images"]),
                row["thin_recall_mean"],
                row["skeleton_coverage_mean"],
                row["connectivity_failures_mean"],
                row["connectivity_coverage_mean"],
                row["thin_radius"],
            )
        )
    print("(images scored: {}; legacy raw component counts are in the CSVs)".format(
        int(means["n_images"].sum())))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Thin-vessel failure-proxy metrics at the source threshold."
    )
    parser.add_argument(
        "--results-root", default="results", help="root containing <dataset>/experiments/<run>"
    )
    parser.add_argument("--run", required=True, help="run name (experiments/<run>)")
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
        help="override the per-run opt_t threshold",
    )
    parser.add_argument(
        "--thin-radius",
        type=float,
        default=2.0,
        help="EDT distance in pixels defining the thin-GT band (default 2)",
    )
    parser.add_argument(
        "--fov",
        choices=("masked", "unmasked"),
        default="masked",
        help="FOV convention (default masked)",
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

    if args.source_threshold is not None:
        threshold = float(args.source_threshold)
    else:
        threshold = ec.read_source_threshold(
            results_root, args.run, args.train_dataset
        )

    frame = evaluate_run(
        results_root,
        data_root,
        args.run,
        datasets,
        threshold,
        args.train_dataset,
        args.thin_radius,
        args.fov,
    )
    if frame.empty:
        print("no datasets evaluated for run {}".format(args.run))
        return 1

    per_image_csv = osp.join(
        out_dir, "thin_metrics_{}.csv".format(args.run)
    )
    # Exact float writing (ticket 53 fix 4 NIT): never rely on pandas' default
    # float formatting for threshold-bearing outputs.
    frame.to_csv(per_image_csv, index=False, float_format=ec.exact_float_format)
    print("\nwrote {}".format(per_image_csv))

    means = dataset_means(frame)
    means_csv = osp.join(
        out_dir, "thin_metrics_{}_means.csv".format(args.run)
    )
    means.to_csv(means_csv, index=False, float_format=ec.exact_float_format)
    print("wrote {}".format(means_csv))
    print_means(means, args.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
