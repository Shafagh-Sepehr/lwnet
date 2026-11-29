"""Shared read-only helpers for the ticket-28 evaluation tools.

This module mirrors the loading and metric conventions of the repository's
``analyze_results.py`` (``get_labels_preds``, ``cutoff_dice``,
``compute_performance``) and ``utils/evaluation.py`` (``dice_score``) without
importing or modifying either file.  The reference artifacts stay untouched.

Key conventions mirrored from ``analyze_results.py``:

* GT is read as ``np.array(Image.open(gt_path)).astype(bool)``.
* The FOV mask is read as ``np.array(Image.open(mask_path).convert('L')).astype(bool)``.
* Predictions are PNG files named after the *basename* of ``im_paths`` with the
  last four characters replaced by ``.png``; they are read with
  ``skimage.img_as_float`` so uint8 PNGs become float64 in ``[0, 1]``.
* Test CSV choice: ``test.csv`` when the test dataset equals the training
  dataset, otherwise ``test_all.csv`` (``analyze_results.py`` logic).
* Dice is ``2 * |A & B| / (|A| + |B|)`` with the reference's empty-input
  convention (``1`` when both sums are zero).
* The source threshold is the ``opt_t`` column of
  ``<results-root>/<train-dataset>/experiments/<run>/perf/training_performance.csv``.
  Exact serialization (ticket 53 fix 4, alignment pass): the canonical
  representation is ``float.hex()`` in the ``opt_t_hex`` column (hex columns
  are parser-immune), reconstructed only in :func:`threshold_from_hex` via
  :func:`read_source_threshold`.  CSVs written before the fix (or before the
  alignment pass) have only the decimal ``opt_t`` cell, which is parsed from
  its raw text with Python's correctly-rounded ``float()`` -- never with
  pandas' default float parser, which perturbs values at bin boundaries
  (measured: 0.42745098039215684 -> 0.4274509803921568).  The decimal column
  is kept alongside the hex column and is written with
  :func:`exact_float_format` (exact ``repr()``) for human readability.

These tools are CPU-only and never write inside ``results/*/perf``.
"""

from __future__ import annotations

import os
import os.path as osp
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from skimage import img_as_float

DEFAULT_TARGET_DATASETS: Sequence[str] = (
    "CHASEDB",
    "STARE",
    "AV-WIDE",
    "LES-AV",
    "DR-HAGIS",
    "HRF",
)

# DRIVE is included only when its own test CSV exists (same-domain test).
DEFAULT_ALL_DATASETS: Sequence[str] = DEFAULT_TARGET_DATASETS + ("DRIVE",)

# Threshold grids.  ``analyze_results.cutoff_dice`` uses np.linspace(0, 1, 256);
# ticket 28 requests a 0..1 step-0.005 grid for the per-dataset/per-image
# optima, so 201 points are used here.
ANALYZE_THRESHOLD_GRID = np.linspace(0.0, 1.0, 256)
THRESHOLD_GRID = np.linspace(0.0, 1.0, 201)


class DatasetUnavailable(RuntimeError):
    """Raised when a dataset's CSV or prediction directory is missing."""


@dataclass(frozen=True)
class ImageRecord:
    name: str
    pred: np.ndarray
    gt: np.ndarray
    mask: np.ndarray


def resolve_data_root(
    results_root: str, data_root: Optional[str] = None
) -> str:
    """Resolve the data root holding ``<dataset>/test(.all).csv``.

    Priority: explicit argument, ``LWNET_DATA_ROOT``, ``./data``, then
    ``<results-root>/../data``.  Returns the first existing directory.
    """
    candidates: List[str] = []
    if data_root:
        candidates.append(data_root)
    env_root = os.environ.get("LWNET_DATA_ROOT")
    if env_root:
        candidates.append(env_root)
    candidates.append(osp.join(os.getcwd(), "data"))
    candidates.append(osp.join(os.path.dirname(osp.abspath(results_root)), "data"))
    for candidate in candidates:
        if osp.isdir(candidate):
            return candidate
    raise FileNotFoundError(
        "no data root found; pass --data-root or set LWNET_DATA_ROOT "
        "(tried: {})".format(", ".join(candidates))
    )


def test_csv_name(dataset: str, train_dataset: str) -> str:
    """Mirror ``analyze_results.py``'s test-CSV selection."""
    return "test.csv" if dataset == train_dataset else "test_all.csv"


def find_test_csv(
    data_root: str, dataset: str, train_dataset: str
) -> Optional[str]:
    """Return the dataset's test CSV path using analyze_results' rule.

    The rule is strict: ``test.csv`` for the training dataset and
    ``test_all.csv`` for every other dataset.  If that exact file is absent the
    dataset is unavailable; falling back to the other CSV would silently change
    the evaluated image set (notably for DRIVE, where ``test_all.csv`` includes
    training images), so no fallback is applied.
    """
    preferred = test_csv_name(dataset, train_dataset)
    path = osp.join(data_root, dataset, preferred)
    return path if osp.isfile(path) else None


def resolve_asset_path(raw: str, data_root: str) -> str:
    """Resolve a CSV path entry.

    Entries in the archived CSVs are relative to the repository root and
    contain the ``data/...`` prefix (with mixed ``\\`` and ``/`` separators).
    Absolute paths are returned unchanged.  Relative paths are tried against
    the CWD, the data root, and the data root's parent, in that order.
    """
    raw = str(raw)
    if osp.isabs(raw):
        return raw
    normalized = raw.replace("\\", "/")
    candidates = [
        normalized,
        osp.join(data_root, normalized),
        osp.join(osp.dirname(osp.abspath(data_root)), normalized),
    ]
    for candidate in candidates:
        if osp.isfile(candidate):
            return candidate
    # Return the most likely path so the caller's FileNotFoundError is useful.
    return candidates[-1]


def image_basename(raw_im_path: str) -> str:
    """Mirror analyze_results' basename extraction (mixed separators)."""
    return str(raw_im_path).replace("\\", "/").rsplit("/", 1)[-1]


def prediction_path(
    results_root: str, dataset: str, run: str, raw_im_path: str
) -> str:
    """Prediction PNG path for a CSV image entry (analyze_results convention)."""
    name = image_basename(raw_im_path)
    return osp.join(
        results_root, dataset, "experiments", run, name[:-4] + ".png"
    )


def load_prediction(path: str) -> np.ndarray:
    """Read a prediction with the reference's ``img_as_float`` convention."""
    try:
        array = np.array(Image.open(path))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "no predictions found at {} (generate them first?)".format(path)
        ) from exc
    return img_as_float(array)


def load_gt(path: str) -> np.ndarray:
    return np.array(Image.open(path)).astype(bool)


def load_mask(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("L")).astype(bool)


def iter_dataset_images(
    results_root: str,
    data_root: str,
    dataset: str,
    run: str,
    train_dataset: str = "DRIVE",
) -> Iterator[ImageRecord]:
    """Yield predictions, GT, and FOV mask for one dataset/run.

    Raises :class:`DatasetUnavailable` when the CSV or every prediction file is
    missing, and ``ValueError`` on a shape mismatch (analyze_results would fail
    on the same input).
    """
    csv_path = find_test_csv(data_root, dataset, train_dataset)
    if csv_path is None:
        raise DatasetUnavailable(
            "no test CSV for dataset {} under {}".format(dataset, data_root)
        )
    pred_dir = osp.join(results_root, dataset, "experiments", run)
    if not osp.isdir(pred_dir):
        raise DatasetUnavailable(
            "no prediction directory at {}".format(pred_dir)
        )

    frame = pd.read_csv(csv_path)
    missing = {"im_paths", "gt_paths", "mask_paths"} - set(frame.columns)
    if missing:
        raise DatasetUnavailable(
            "{} lacks columns {}".format(csv_path, sorted(missing))
        )

    for _, row in frame.iterrows():
        pred_path = prediction_path(results_root, dataset, run, row["im_paths"])
        if not osp.isfile(pred_path):
            raise DatasetUnavailable(
                "missing prediction {} for dataset {}".format(pred_path, dataset)
            )
        pred = load_prediction(pred_path)
        gt = load_gt(resolve_asset_path(row["gt_paths"], data_root))
        mask = load_mask(resolve_asset_path(row["mask_paths"], data_root))
        if pred.shape != gt.shape or gt.shape != mask.shape:
            raise ValueError(
                "shape mismatch for {}: pred {} gt {} mask {}".format(
                    pred_path, pred.shape, gt.shape, mask.shape
                )
            )
        yield ImageRecord(
            name=image_basename(row["im_paths"]), pred=pred, gt=gt, mask=mask
        )


def threshold_to_hex(value: float) -> str:
    """Canonical exact threshold serialization (ticket 53 fix 4).

    ``float.hex()`` is lossless, unambiguous and parser-immune; pair it with
    :func:`threshold_from_hex` as the single reconstruction path.
    """
    return float(value).hex()


def threshold_from_hex(text: str) -> float:
    """Single evaluator path reconstructing a threshold serialized by
    :func:`threshold_to_hex` (ticket 53 fix 4)."""
    return float.fromhex(text)


def exact_float_format(value) -> str:
    """Exact ``repr()`` float cell writer for threshold-bearing CSVs.

    Used as ``float_format`` on every threshold-bearing ``to_csv`` call so no
    pandas-default float formatting can round a threshold cell (ticket 53 fix
    4 / NIT-1).  The canonical *identity* of a threshold is still its hex
    companion column; the exact decimal exists for human readability and for
    legacy readers.
    """
    return repr(float(value))


def read_source_threshold(
    results_root: str, run: str, train_dataset: str = "DRIVE"
) -> float:
    """Read ``opt_t`` exactly as analyze_results writes it (ticket 53 fix 4).

    ``analyze_results.py`` derives the threshold with
    ``cutoff_dice`` over ``np.linspace(0, 1, 256)`` on the training split and
    serializes it in ``training_performance.csv``.  The archived artifacts make
    that CSV the canonical source; a missing file or column is an error rather
    than a silently invented threshold.

    Reconstruction order (one canonical path):
    1. ``opt_t_hex`` -> :func:`threshold_from_hex` (exact by construction);
    2. legacy CSVs without ``opt_t_hex``: the raw ``opt_t`` cell text parsed
       with Python's correctly-rounded ``float()`` (the pandas default parser
       loses a ULP at bin boundaries, flipping strict-``>`` decisions for
       uint8 prediction values sitting exactly on the threshold).

    The threshold columns are read as raw strings (no float parsing at all);
    ``float_precision="round_trip"`` remains on the read as an intermediate
    safety for any other numeric column in the frame.
    """
    perf_csv = osp.join(
        results_root,
        train_dataset,
        "experiments",
        run,
        "perf",
        "training_performance.csv",
    )
    if not osp.isfile(perf_csv):
        raise FileNotFoundError(
            "no source threshold at {}; run analyze_results.py for this run "
            "or pass --source-threshold".format(perf_csv)
        )
    frame = pd.read_csv(
        perf_csv,
        dtype={"opt_t": str, "opt_t_hex": str},
        float_precision="round_trip",
    )
    if frame.empty:
        raise ValueError(
            "{} is empty; expected an 'opt_t' column".format(perf_csv)
        )
    if "opt_t_hex" in frame.columns:
        cell = frame["opt_t_hex"].iloc[0]
        if isinstance(cell, str) and cell.strip():
            return threshold_from_hex(cell.strip())
    if "opt_t" not in frame.columns:
        raise ValueError(
            "{} is missing a non-empty 'opt_t' column".format(perf_csv)
        )
    cell = frame["opt_t"].iloc[0]
    if not isinstance(cell, str) or not cell.strip():
        raise ValueError(
            "{} is missing a non-empty 'opt_t' column".format(perf_csv)
        )
    return float(cell.strip())


def dice_score(actual, predicted) -> float:
    """Verbatim formula of ``utils.evaluation.dice_score``.

    ``im_sum == 0`` returns the integer ``1`` in the reference; a float ``1.0``
    is returned here, which is numerically identical.
    """
    actual = np.asarray(actual).astype(bool)
    predicted = np.asarray(predicted).astype(bool)
    im_sum = actual.sum() + predicted.sum()
    if im_sum == 0:
        return 1.0
    intersection = np.logical_and(actual, predicted)
    return 2.0 * intersection.sum() / im_sum


def dice_from_confusion(tp: int, n_gt: int, n_pred: int) -> float:
    """Same arithmetic as ``2.0 * intersection / im_sum`` on pooled counts.

    ``n_gt`` and ``n_pred`` are integer pixel counts, so this is exactly the
    reference expression (float64 multiplication followed by division).
    """
    im_sum = int(n_gt) + int(n_pred)
    if im_sum == 0:
        return 1.0
    return 2.0 * int(tp) / im_sum


def mcc_from_confusion(tp: int, fp: int, fn: int, tn: int) -> float:
    """Matthews correlation coefficient from confusion counts.

    Mirrors ``sklearn.metrics.matthews_corrcoef`` including its convention of
    returning ``0.0`` for a degenerate denominator.
    """
    tp, fp, fn, tn = int(tp), int(fp), int(fn), int(tn)
    denominator = float(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    ) ** 0.5
    if denominator == 0:
        return 0.0
    return (tp * tn - fp * fn) / denominator


def masked_domain(
    pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, masked: bool
):
    """Return flattened ``(pred_values, gt_values)`` for a FOV convention."""
    if masked:
        return pred[mask], gt[mask]
    return pred.ravel(), gt.ravel()
