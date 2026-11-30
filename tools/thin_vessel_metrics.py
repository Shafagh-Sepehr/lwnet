"""Versioned thin-vessel guardrails and non-gating diagnostic proxies.

All measurements are per image after ``pred > source_threshold`` and FOV
masking (unmasked is a legacy option). GT and prediction skeletons use
``skimage.morphology.skeletonize``. GT radius is EDT(GT) at GT skeleton pixels;
local diameter is twice that radius. Thin is diameter <= d_max; medium is
d_max < diameter <= 2*d_max; thick is diameter > 2*d_max. Stratum recall is
the fraction of its GT centerline pixels inside the binary prediction (exact
pixel overlap, tolerance zero). A missing stratum is NaN. On an empty
prediction over non-empty GT, present strata score recall 0 and thin F1 is
forced to 0, so the guardrail cannot be escaped through an absent stratum.
Images with no GT skeleton are undefined for recall, F1, and GT
branch/component coverage.

GATING CANDIDATES: ``thin_f1`` (alias ``guardrail_thin_f1``), branch matched
rate/missed/extra counts, and normalized connectivity error *together with*
GT component detection fraction. Registration and thresholds remain external
decisions, not automatic selection. Prediction skeleton precision is the
fraction of predicted skeleton pixels inside GT. The paired precision used in
F1 is the smaller of skeleton precision and full prediction pixel precision;
the latter catches thickening that skeletonization alone can hide. Precision
is zero for an empty prediction. F1 is the harmonic mean of paired precision
and thin recall, with 0/0 set to zero.

Graph branches are maximal paths between endpoints and connected junction
clusters. Skeleton pixels use eight-neighbor adjacency, except a diagonal edge
is omitted when either common orthogonal neighbor exists (avoids corner
shortcuts); junction-junction edges within a cluster are contracted. A loop
without junctions and an isolated pixel each count as one branch. Candidate
GT/prediction branch pairs must each have at least 80% of their own pixels
(path-deduplicated) within Euclidean distance 1 px of the other branch;
maximum-cardinality
one-to-one bipartite matching yields matched, missed and extra counts. Missing branches
are failures. A fragmented GT branch is unmatched but has partial adjacency
to at least two predicted branches; junction proximity can influence this count.

Connectivity uses the ordinary 8-connected skeleton component counts C_gt
and C_pred and error ``abs(C_pred-C_gt)/max(C_gt,1)`` (unbounded above).
The component detection fraction is the fraction of GT components with at
least one predicted skeleton pixel at Euclidean distance <= 1 px; miss fraction
is one minus detection. An empty prediction against nonempty GT gives error 1,
detection 0 and maximal miss fraction 1, although error alone is unbounded.

Default d_max is ``max(2, 4*sqrt(FOV area)/512)`` pixels; an explicitly
declared per-dataset d_max in pixels replaces it. The two-pixel floor handles
discrete one-pixel vessels but breaks linear scale equivariance at small sizes.
The scale-sensitivity helper reports scores and max-minus-min spread for three
or more settings. Undefined settings are counted, not silently called stable.

NON-GATING DIAGNOSTIC PROXIES: ``thin_recall``, ``skeleton_coverage``,
``connectivity_failures``, ``connectivity_coverage`` and
``connectivity_components`` retain the ticket-53 numeric definitions. In
particular the legacy EDT band includes the rim of a thick vessel; its
"branches" are corridor components, not skeleton-graph branches. These values
must not select a champion. Means are per-image macro means over defined values.
Versioned CSVs are created exclusively and never overwrite prior outputs.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree
from skimage.measure import label
from skimage.morphology import dilation, skeletonize

import eval_common as ec


def _centerline_strata(skeleton, distance, binary, thin_diameter):
    """Proposed local-diameter strata; exact centerline-to-mask coverage."""
    diameter = 2.0 * distance
    strata = {
        "thin": skeleton & (diameter <= thin_diameter),
        "medium": skeleton & (diameter > thin_diameter) & (diameter <= 2 * thin_diameter),
        "thick": skeleton & (diameter > 2 * thin_diameter),
    }
    metrics = {}
    for name, stratum in strata.items():
        count = int(stratum.sum())
        metrics["n_{}_centerline_pixels".format(name)] = count
        metrics["{}_centerline_recall".format(name)] = (
            float((stratum & binary).sum()) / count if count
            else float("nan")
        )
    return metrics


def _graph_branches(skeleton):
    """Extract unique-pixel paths from a contracted skeleton graph."""
    coords = [tuple(map(int, p)) for p in np.argwhere(skeleton)]
    index = {p: i for i, p in enumerate(coords)}
    neighbors = [[] for _ in coords]
    for i, (y, x) in enumerate(coords):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dy or dx):
                    continue
                j = index.get((y + dy, x + dx))
                if j is None:
                    continue
                if dy and dx and ((y + dy, x) in index or (y, x + dx) in index):
                    continue
                neighbors[i].append(j)

    degree = [len(n) for n in neighbors]
    visited = set()
    branches = []

    def edge(a, b):
        return (min(a, b), max(a, b))

    def trace(start, nxt):
        path = [start]
        previous, current = start, nxt
        visited.add(edge(previous, current))
        while True:
            path.append(current)
            if degree[current] != 2:
                break
            following = next(n for n in neighbors[current] if n != previous)
            if edge(current, following) in visited:
                break
            visited.add(edge(current, following))
            previous, current = current, following
        branches.append(np.asarray([coords[i] for i in dict.fromkeys(path)], dtype=int))

    for i, adjacent in enumerate(neighbors):
        if degree[i] == 0:
            branches.append(np.asarray([coords[i]], dtype=int))
        if degree[i] == 2:
            continue
        for j in adjacent:
            if degree[i] >= 3 and degree[j] >= 3:
                visited.add(edge(i, j))
            elif edge(i, j) not in visited:
                trace(i, j)
    for i, adjacent in enumerate(neighbors):
        for j in adjacent:
            if edge(i, j) not in visited:
                trace(i, j)
    return branches


def _branch_metrics(gt_skeleton, pred_skeleton):
    gt_branches = _graph_branches(gt_skeleton)
    pred_branches = _graph_branches(pred_skeleton)
    n_gt, n_pred = len(gt_branches), len(pred_branches)
    candidates = []
    partial_counts = [0] * n_gt
    if n_gt and n_pred:
        pred_coords = np.argwhere(pred_skeleton)
        pred_index = {tuple(p): i for i, p in enumerate(pred_coords)}
        memberships = [[] for _ in pred_coords]
        for branch_id, branch in enumerate(pred_branches):
            for p in branch:
                memberships[pred_index[tuple(p)]].append(branch_id)
        tree = cKDTree(pred_coords)
        for gt_id, gt_branch in enumerate(gt_branches):
            gt_hits, pred_hits = {}, {}
            for gt_pixel, near in enumerate(tree.query_ball_point(gt_branch, 1.0)):
                for pred_pixel in near:
                    for pred_id in memberships[pred_pixel]:
                        gt_hits.setdefault(pred_id, set()).add(gt_pixel)
                        pred_hits.setdefault(pred_id, set()).add(pred_pixel)
            partial_counts[gt_id] = len(gt_hits)
            for pred_id in gt_hits:
                if (len(gt_hits[pred_id]) / len(gt_branch) >= 0.8
                        and len(pred_hits[pred_id]) / len(pred_branches[pred_id]) >= 0.8):
                    candidates.append((gt_id, pred_id))
    if candidates:
        rows, cols = zip(*candidates)
        matrix = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_gt, n_pred))
        assignment = maximum_bipartite_matching(matrix, perm_type="column")
        matched = int(np.count_nonzero(assignment >= 0))
    else:
        assignment = np.full(n_gt, -1, dtype=int)
        matched = 0
    fragmented = sum(count >= 2 and assignment[i] < 0
                     for i, count in enumerate(partial_counts))
    return {
        "gt_graph_branches": n_gt,
        "pred_graph_branches": n_pred,
        "branch_matched": matched,
        "branch_missed": n_gt - matched,
        "branch_extra": n_pred - matched,
        "gt_branches_fragmented": fragmented,
        "branch_matched_rate": matched / n_gt if n_gt else float("nan"),
    }


def image_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    threshold: float,
    thin_radius: float = 2.0,
    fov: str = "masked",
    thin_diameter: Optional[float] = None,
    *,
    scale_mode: str = "normalized",
    scale_value: Optional[float] = None,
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
    if scale_mode not in ("normalized", "dataset"):
        raise ValueError("unknown scale mode {!r}".format(scale_mode))
    if thin_diameter is not None:
        if scale_value is not None or scale_mode != "normalized":
            raise ValueError("thin_diameter cannot be combined with a scale declaration")
        scale_mode, scale_value = "dataset", thin_diameter
    if scale_value is None:
        if scale_mode == "dataset":
            raise ValueError("dataset scale requires a declared d_max")
        scale_value = 4.0
    scale_value = float(scale_value)
    if not np.isfinite(scale_value) or scale_value <= 0:
        raise ValueError("scale_value must be finite and positive")
    if scale_mode == "normalized":
        thin_diameter = max(2.0, scale_value * np.sqrt(float(domain.sum())) / 512.0)
    else:
        thin_diameter = scale_value
    thin_diameter = float(thin_diameter)
    if not np.isfinite(thin_diameter) or thin_diameter <= 0:
        raise ValueError("thin_diameter must be finite and positive")
    centerline_metrics = _centerline_strata(skeleton, distance, binary, thin_diameter)
    pred_skeleton = skeletonize(binary)
    n_pred_skeleton = int(pred_skeleton.sum())
    n_pred = int(binary.sum())
    skeleton_precision = (
        float((pred_skeleton & target).sum()) / n_pred_skeleton
        if n_pred_skeleton else 0.0
    )
    pixel_precision = float((binary & target).sum()) / n_pred if n_pred else 0.0
    paired_precision = min(skeleton_precision, pixel_precision)
    thin_centerline_recall = centerline_metrics["thin_centerline_recall"]
    if n_pred == 0 and skeleton.any():
        # An empty prediction on non-empty GT cannot escape via an absent thin
        # stratum; absent non-thin strata stay NaN (review S1).
        thin_f1 = 0.0
    elif np.isnan(thin_centerline_recall):
        thin_f1 = float("nan")
    elif paired_precision + thin_centerline_recall == 0:
        thin_f1 = 0.0
    else:
        thin_f1 = (2 * paired_precision * thin_centerline_recall /
                   (paired_precision + thin_centerline_recall))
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

    component_gt = label(skeleton, connectivity=2)
    component_pred = label(pred_skeleton, connectivity=2)
    n_component_gt, n_component_pred = int(component_gt.max()), int(component_pred.max())
    if n_component_gt:
        near_pred = dilation(pred_skeleton, mode="ignore") if n_component_pred else pred_skeleton
        detected = len(np.unique(component_gt[near_pred & skeleton]))
        detection_fraction = detected / n_component_gt
    else:
        detection_fraction = float("nan")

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
        "thin_diameter_px": thin_diameter,
        "n_pred_skeleton_pixels": n_pred_skeleton,
        "prediction_skeleton_precision": skeleton_precision,
        "prediction_pixel_precision": pixel_precision,
        "paired_precision": paired_precision,
        "guardrail_thin_f1": thin_f1,
        **centerline_metrics,
        **{f"n_centerline_{name}": centerline_metrics[f"n_{name}_centerline_pixels"]
           for name in ("thin", "medium", "thick")},
        **{f"centerline_recall_{name}": centerline_metrics[f"{name}_centerline_recall"]
           for name in ("thin", "medium", "thick")},
        "thin_f1": thin_f1,
        "scale_mode": scale_mode,
        "scale_value": scale_value,
        "d_max": thin_diameter,
        "legacy_metric_role": "non-gating diagnostic proxies",
        "guardrail_metric_role": "gating candidates: thin F1, branch continuity, connectivity and component detection",
        "gt_skeleton_components": n_component_gt,
        "pred_skeleton_components": n_component_pred,
        "connectivity_error_normalized": abs(n_component_pred - n_component_gt) / max(n_component_gt, 1),
        "gt_component_detection_fraction": detection_fraction,
        "gt_component_miss_fraction": 1.0 - detection_fraction,
        **_branch_metrics(skeleton, pred_skeleton),
    }


def scale_sensitivity(pred, gt, mask, threshold, scales, *, scale_mode="normalized", fov="masked"):
    """Return per-scale guardrails, defined counts, and max-minus-min spreads."""
    scales = tuple(float(value) for value in scales)
    if len(scales) < 3 or len(set(scales)) < 3:
        raise ValueError("at least three distinct scale settings are required")
    keys = ("thin_f1", "branch_matched_rate", "branch_missed", "branch_extra",
            "connectivity_error_normalized", "gt_component_detection_fraction")
    settings = []
    for value in scales:
        metrics = image_metrics(pred, gt, mask, threshold, fov=fov,
                                scale_mode=scale_mode, scale_value=value)
        settings.append({"scale_value": value, "d_max": metrics["d_max"],
                         **{key: metrics[key] for key in keys}})
    spread, defined = {}, {}
    for key in keys:
        values = [row[key] for row in settings if np.isfinite(row[key])]
        defined[key] = len(values)
        spread[key] = max(values) - min(values) if len(values) == len(settings) else float("nan")
    return {"scale_mode": scale_mode, "settings": settings, "spread": spread,
            "defined": defined}


def evaluate_run(
    results_root: str,
    data_root: str,
    run: str,
    datasets: Sequence[str],
    threshold: float,
    train_dataset: str,
    thin_radius: float,
    fov: str,
    dataset_scales=None,
    sensitivity_scales=None,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for dataset in datasets:
        try:
            records = ec.iter_dataset_images(
                results_root, data_root, dataset, run, train_dataset
            )
            for record in records:
                declared = (dataset_scales or {}).get(dataset)
                metrics = image_metrics(
                    record.pred,
                    record.gt,
                    record.mask,
                    threshold,
                    thin_radius=thin_radius,
                    fov=fov,
                    scale_mode="dataset" if declared is not None else "normalized",
                    scale_value=declared,
                )
                if sensitivity_scales is not None:
                    sensitivity = scale_sensitivity(
                        record.pred, record.gt, record.mask, threshold,
                        sensitivity_scales, fov=fov,
                        scale_mode=metrics["scale_mode"],
                    )
                    metrics["sensitivity_scale_values"] = ",".join(
                        repr(float(value)) for value in sensitivity_scales
                    )
                    metrics["sensitivity_metrics"] = json.dumps([
                        {key: value if np.isfinite(value) else None for key, value in setting.items()}
                        for setting in sensitivity["settings"]
                    ], separators=(",", ":"))
                    for key, value in sensitivity["spread"].items():
                        metrics["sensitivity_{}_spread".format(key)] = value
                        metrics["sensitivity_{}_defined".format(key)] = sensitivity["defined"][key]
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
        summary = records[-1]
        for key in ("scale_mode", "scale_value", "legacy_metric_role", "guardrail_metric_role",
                    "sensitivity_scale_values"):
            if key in group:
                summary[key] = group[key].iloc[0]
        for key in (
            "d_max", "centerline_recall_thin", "centerline_recall_medium",
            "centerline_recall_thick", "prediction_skeleton_precision",
            "prediction_pixel_precision", "paired_precision", "thin_f1",
            "branch_matched_rate", "branch_matched", "branch_missed", "branch_extra",
            "gt_branches_fragmented", "gt_graph_branches", "pred_graph_branches",
            "connectivity_error_normalized", "gt_component_detection_fraction",
            "gt_component_miss_fraction", "gt_skeleton_components", "pred_skeleton_components",
            "n_centerline_thin", "n_centerline_medium", "n_centerline_thick",
        ) + tuple(c for c in group.columns if c.startswith("sensitivity_") and c.endswith("_spread")):
            if key in group:
                values = group[key].to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                summary[key + "_mean"] = float(values.mean()) if values.size else float("nan")
                summary[key + "_n_defined"] = int(values.size)
        if "d_max" in group:
            summary["d_max_min"] = float(group["d_max"].min())
            summary["d_max_max"] = float(group["d_max"].max())
    return pd.DataFrame(records)


def print_means(means: pd.DataFrame, run: str) -> None:
    print()
    print("== thin-vessel metrics: run {} ==".format(run))
    if means.empty:
        print("no datasets evaluated")
        return
    print("GATING CANDIDATES: thin F1, branch continuity, connectivity plus GT detection")
    header = "{:<10} {:>5} {:>9} {:>9} {:>9} {:>9} {:>9}".format(
        "dataset", "n", "thin_F1", "match_rate", "missed", "conn_err", "GT_detect")
    print(header)
    print("-" * len(header))
    for _, row in means.iterrows():
        print(
            "{:<10} {:>5d} {:>9.4f} {:>9.4f} {:>9.2f} {:>9.4f} {:>9.4f}".format(
                row["dataset"],
                int(row["n_images"]),
                row["thin_f1_mean"],
                row["branch_matched_rate_mean"],
                row["branch_missed_mean"],
                row["connectivity_error_normalized_mean"],
                row["gt_component_detection_fraction_mean"],
            )
        )
    print("NON-GATING diagnostic proxies: thin_recall, skeleton_coverage, "
          "connectivity_failures, connectivity_coverage, connectivity_components (in CSV)")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Thin-vessel guardrails and non-gating diagnostic proxies at the source threshold."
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
        help="legacy non-gating EDT thin-band radius in pixels (default 2)",
    )
    parser.add_argument(
        "--dataset-scale", action="append", default=[], metavar="DATASET=D_MAX",
        help="declare the thin diameter bound in pixels for a dataset; repeat per dataset",
    )
    parser.add_argument(
        "--sensitivity-scales", nargs="+", type=float, default=None,
        help="at least three distinct scale values; in normalized mode they are "
        "multipliers of the 4*sqrt(FOV area)/512 term (default 4.0), not pixel "
        "d_max; in dataset mode they are d_max in pixels",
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
    dataset_scales = {}
    for declaration in args.dataset_scale:
        name, separator, value = declaration.partition("=")
        if not separator or not name or name in dataset_scales:
            raise ValueError("dataset scales must be distinct DATASET=D_MAX declarations")
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("dataset scale must be finite and positive")
        dataset_scales[name] = value
    if args.sensitivity_scales is not None and (
        len(args.sensitivity_scales) < 3 or len(set(args.sensitivity_scales)) < 3
        or any(not np.isfinite(x) or x <= 0 for x in args.sensitivity_scales)
    ):
        raise ValueError("sensitivity requires at least three distinct positive finite scales")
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
        dataset_scales,
        args.sensitivity_scales,
    )
    if frame.empty:
        print("no datasets evaluated for run {}".format(args.run))
        return 1

    per_image_csv = osp.join(
        out_dir, "thin_metrics_v2_{}.csv".format(args.run)
    )
    means = dataset_means(frame)
    means_csv = osp.join(
        out_dir, "thin_metrics_v2_{}_means.csv".format(args.run)
    )
    if osp.exists(per_image_csv) or osp.exists(means_csv):
        raise FileExistsError("versioned output already exists; choose a new --out directory")
    for path, table in ((per_image_csv, frame), (means_csv, means)):
        with open(path, "x", encoding="utf-8", newline="") as output:
            table.to_csv(output, index=False, float_format=ec.exact_float_format)
        print("wrote {}".format(path))
    # Preserve the historical CLI names for consumers only when absent; never
    # replace an existing legacy file. The v2 files above are authoritative.
    for name, table in (("thin_metrics_{}.csv", frame), ("thin_metrics_{}_means.csv", means)):
        path = osp.join(out_dir, name.format(args.run))
        try:
            with open(path, "x", encoding="utf-8", newline="") as output:
                table.to_csv(output, index=False, float_format=ec.exact_float_format)
        except FileExistsError:
            print("preserved existing legacy output {}".format(path))
    print_means(means, args.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
