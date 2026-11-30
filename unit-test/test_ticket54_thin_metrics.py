"""Synthetic acceptance tests for ticket 54's additive guardrail metrics."""

import os
import json
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import eval_common as ec  # noqa: E402
import thin_vessel_metrics as tv  # noqa: E402


def score(pred, gt, d_max=4.0, mask=None):
    if mask is None:
        mask = np.ones_like(gt, dtype=bool)
    return tv.image_metrics(
        pred.astype(float), gt, mask, 0.5,
        scale_mode="dataset", scale_value=d_max,
    )


def two_lines():
    gt = np.zeros((64, 64), dtype=bool)
    gt[12, 8:28] = True
    gt[32, 8:28] = True
    return gt


def test_centerline_radius_excludes_thick_rectangle_rim():
    gt = np.zeros((64, 64), dtype=bool)
    gt[20:35, 10:54] = True
    m = score(gt, gt)
    assert m["n_centerline_thin"] == 0
    assert m["n_centerline_medium"] == 0
    assert m["n_centerline_thick"] == m["n_skeleton_pixels"] > 0
    assert m["centerline_recall_thick"] == 1.0
    assert np.isnan(m["centerline_recall_thin"])
    # The old band is intentionally kept, including its thick-vessel rim.
    assert m["n_thin_pixels"] > m["n_centerline_thick"]


def test_empty_prediction_has_no_guardrail_credit():
    gt = two_lines()
    empty, perfect = score(np.zeros_like(gt), gt), score(gt, gt)
    assert empty["centerline_recall_thin"] == empty["thin_f1"] == 0.0
    assert empty["prediction_skeleton_precision"] == 0.0
    assert empty["branch_matched_rate"] == 0.0
    assert empty["branch_missed"] == 2
    assert empty["connectivity_error_normalized"] == 1.0
    assert empty["gt_component_detection_fraction"] == 0.0
    assert perfect["thin_f1"] == perfect["branch_matched_rate"] == 1.0
    assert perfect["connectivity_error_normalized"] == 0.0
    # S1: absent non-thin strata stay undefined; only the thin F1 is forced 0.
    thick_gt = np.zeros((64, 64), dtype=bool)
    thick_gt[20:35, 10:54] = True
    empty_thick = score(np.zeros_like(thick_gt), thick_gt)
    assert np.isnan(empty_thick["centerline_recall_thin"])
    assert np.isnan(empty_thick["centerline_recall_medium"])
    assert empty_thick["centerline_recall_thick"] == 0.0
    assert empty_thick["thin_f1"] == 0.0


def test_skeleton_precision_penalizes_extra_predicted_vessel():
    gt = two_lines()
    over = gt.copy()
    over[50, 4:60] = True
    perfect, inflated = score(gt, gt), score(over, gt)
    assert inflated["centerline_recall_thin"] == perfect["centerline_recall_thin"] == 1.0
    assert inflated["prediction_skeleton_precision"] < perfect["prediction_skeleton_precision"]
    assert inflated["thin_f1"] < perfect["thin_f1"]


def test_branch_matching_counts_matches_misses_and_extras():
    gt = two_lines()
    pred = np.zeros_like(gt)
    pred[12, 8:28] = True
    pred[50, 8:28] = True
    m = score(pred, gt)
    assert m["gt_graph_branches"] == 2
    assert m["pred_graph_branches"] == 2
    assert m["branch_matched"] == 1
    assert m["branch_missed"] == 1
    assert m["branch_extra"] == 1
    assert m["branch_matched_rate"] == 0.5


def test_cross_junction_has_four_graph_branches():
    gt = np.zeros((33, 33), dtype=bool)
    gt[16, 4:29] = True
    gt[4:29, 16] = True
    m = score(gt, gt)
    assert m["gt_graph_branches"] == m["pred_graph_branches"] == 4
    assert m["branch_matched"] == 4
    assert m["branch_missed"] == m["branch_extra"] == 0
    assert m["gt_branches_fragmented"] == 0


@pytest.mark.parametrize("shape", ["loop", "singleton", "diagonal"])
def test_graph_handles_loops_singletons_and_diagonals(shape):
    gt = np.zeros((32, 32), dtype=bool)
    if shape == "loop":
        gt[5, 5:20] = gt[19, 5:20] = True
        gt[5:20, 5] = gt[5:20, 19] = True
    elif shape == "singleton":
        gt[10, 10] = True
    else:
        for i in range(5, 20):
            gt[i, i] = True
    m = score(gt, gt)
    assert m["gt_graph_branches"] == m["branch_matched"] == 1
    assert m["branch_missed"] == m["branch_extra"] == 0


def test_broken_branch_is_missed_and_fragments_are_extra():
    gt = np.zeros((64, 64), dtype=bool)
    gt[30, 5:55] = True
    pred = gt.copy()
    pred[30, 28:32] = False
    m = score(pred, gt)
    assert m["gt_graph_branches"] == 1
    assert m["branch_matched"] == 0
    assert m["branch_missed"] == 1
    assert m["branch_extra"] == 2
    assert m["gt_branches_fragmented"] == 1


def test_matched_dice_predictions_separate_on_graph_continuity():
    gt = two_lines()
    deleted = np.zeros_like(gt)
    deleted[12, 8:28] = True
    extra = gt.copy()
    extra[50, 8:48] = True
    assert ec.dice_score(gt, deleted) == ec.dice_score(gt, extra)
    missing, preserved = score(deleted, gt), score(extra, gt)
    assert missing["branch_matched_rate"] == 0.5
    assert preserved["branch_matched_rate"] == 1.0
    assert missing["branch_missed"] == 1
    assert preserved["branch_extra"] == 1


def test_normalized_connectivity_and_gt_component_detection():
    gt = two_lines()
    pred = np.zeros_like(gt)
    pred[12, 8:28] = True
    pred[50, 8:28] = True
    m = score(pred, gt)
    # Equal component counts alone would miss the deleted component.
    assert m["connectivity_error_normalized"] == 0.0
    assert m["gt_component_detection_fraction"] == 0.5
    assert m["gt_component_miss_fraction"] == 0.5
    pred[55, 8:28] = True
    assert score(pred, gt)["connectivity_error_normalized"] == 0.5


def test_spurious_bridge_affects_graph_and_component_count():
    gt = two_lines()
    bridge = gt.copy()
    bridge[13:32, 18] = True
    m = score(bridge, gt)
    assert m["branch_extra"] > 0
    assert m["branch_missed"] > 0
    assert m["connectivity_error_normalized"] == 0.5
    assert m["gt_component_detection_fraction"] == 1.0


def test_thickening_costs_paired_precision():
    gt = two_lines()
    thickened = gt.copy()
    thickened[13, 8:28] = True
    m = score(thickened, gt)
    assert m["centerline_recall_thin"] == 1.0
    assert m["prediction_pixel_precision"] < 1.0
    assert m["thin_f1"] < 1.0


def test_empty_gt_is_undefined_not_perfect():
    gt = np.zeros((32, 32), dtype=bool)
    m = score(gt, gt)
    assert np.isnan(m["thin_f1"])
    assert np.isnan(m["branch_matched_rate"])
    assert np.isnan(m["gt_component_detection_fraction"])
    assert m["connectivity_error_normalized"] == 0.0


def test_fov_masks_ground_truth_predictions_and_normalization():
    gt = two_lines()
    mask = np.ones_like(gt)
    mask[30:35, :] = False
    pred = gt.copy()
    pred[32, :] = True
    m = score(pred, gt, mask=mask)
    assert m["n_gt_pixels"] == m["n_pred_pixels"] == 20
    assert m["thin_f1"] == 1.0
    assert m["gt_graph_branches"] == 1


def test_one_pixel_offset_prediction_is_detected():
    gt = np.zeros((64, 64), dtype=bool)
    gt[30, 8:40] = True
    pred = np.zeros_like(gt)
    pred[31, 8:40] = True
    m = score(pred, gt)
    assert m["gt_component_detection_fraction"] == 1.0
    assert m["connectivity_error_normalized"] == 0.0
    assert m["branch_matched_rate"] == 1.0


def test_fov_clipped_thick_vessel_has_no_thin_centerline():
    gt = np.zeros((64, 64), dtype=bool)
    gt[10:34, 8:56] = True
    mask = np.ones_like(gt)
    mask[26:, :] = False
    m = score(gt, gt, mask=mask)
    assert m["n_centerline_thin"] == 0
    assert m["n_centerline_medium"] == 0
    assert m["n_centerline_thick"] > 0
    assert m["centerline_recall_thick"] == 1.0
    # The legacy band still contains the clipped rim; it stays labeled.
    assert m["n_thin_pixels"] > m["n_centerline_thick"]


def test_scale_sensitivity_reports_three_settings_and_spreads():
    gt = np.zeros((64, 64), dtype=bool)
    gt[10, 5:55] = True
    gt[30:33, 5:55] = True
    pred = np.zeros_like(gt)
    pred[10, 5:55] = True
    result = tv.scale_sensitivity(
        pred.astype(float), gt, np.ones_like(gt), 0.5,
        (2.0, 4.0, 6.0), scale_mode="dataset",
    )
    assert len(result["settings"]) == 3
    assert [row["d_max"] for row in result["settings"]] == [2.0, 4.0, 6.0]
    assert result["spread"]["thin_f1"] > 0
    assert result["spread"]["branch_matched_rate"] == 0.0
    assert result["spread"]["connectivity_error_normalized"] == 0.0


def test_sensitivity_keeps_fixture_ranking_at_three_scales():
    gt = np.zeros((64, 64), dtype=bool)
    gt[10, 5:55] = True
    gt[30:33, 5:55] = True
    partial = np.zeros_like(gt)
    partial[10, 5:55] = True
    mask = np.ones_like(gt)
    complete = tv.scale_sensitivity(gt.astype(float), gt, mask, 0.5, (2, 4, 6), scale_mode="dataset")
    incomplete = tv.scale_sensitivity(partial.astype(float), gt, mask, 0.5, (2, 4, 6), scale_mode="dataset")
    assert all(a["thin_f1"] >= b["thin_f1"] for a, b in zip(complete["settings"], incomplete["settings"]))
    assert complete["spread"]["thin_f1"] == 0.0
    assert incomplete["spread"]["thin_f1"] > 0.0


def test_sensitivity_does_not_hide_undefined_settings():
    gt = np.zeros((32, 32), dtype=bool)
    gt[10:15, 5:25] = True
    result = tv.scale_sensitivity(gt.astype(float), gt, np.ones_like(gt), 0.5,
                                  (2, 4, 6), scale_mode="dataset")
    assert result["defined"]["thin_f1"] < 3
    assert np.isnan(result["spread"]["thin_f1"])


def test_normalized_scale_tracks_fov_area_and_declared_scale():
    gt = np.zeros((512, 512), dtype=bool)
    gt[200, 100:140] = True
    mask = np.ones_like(gt)
    a = tv.image_metrics(gt.astype(float), gt, mask, 0.5)
    scaled_gt = np.repeat(np.repeat(gt, 2, axis=0), 2, axis=1)
    b = tv.image_metrics(scaled_gt.astype(float), scaled_gt, np.ones_like(scaled_gt), 0.5)
    assert a["scale_mode"] == "normalized"
    assert b["d_max"] == pytest.approx(2 * a["d_max"])
    assert score(gt, gt, d_max=7)["d_max"] == 7.0


def test_legacy_values_are_unchanged():
    gt = np.zeros((16, 16), dtype=bool)
    gt[8, 2:14] = True
    pred = gt.copy()
    pred[8, 8] = False
    m = score(pred, gt)
    assert m["thin_recall"] == 11 / 12
    assert m["skeleton_coverage"] == 1.0
    assert m["connectivity_components"] == 2.0
    assert m["connectivity_failures"] == 1.0
    assert m["connectivity_coverage"] == 1.0
    assert m["n_gt_branches"] == 1
    assert m["n_missed_branches"] == 0


def test_ticket53_legacy_snapshot_without_new_arguments():
    gt = np.zeros((16, 16), dtype=bool)
    gt[8, 2:14] = True
    pred = gt.copy()
    pred[8, 8] = False
    m = tv.image_metrics(pred.astype(float), gt, np.ones_like(gt), 0.5, 2.0)
    assert m["thin_recall"] == 11 / 12
    assert m["skeleton_coverage"] == 1.0
    assert m["connectivity_components"] == 2.0
    assert m["connectivity_failures"] == 1.0
    assert m["connectivity_coverage"] == 1.0


def test_versioned_cli_outputs_and_preserves_existing_legacy_files(tmp_path, monkeypatch, capsys):
    gt = two_lines()
    monkeypatch.setattr(ec, "resolve_data_root", lambda *args: str(tmp_path))
    monkeypatch.setattr(
        ec, "iter_dataset_images",
        lambda *args: iter([ec.ImageRecord("fixture", gt.astype(float), gt, np.ones_like(gt))]),
    )
    old = tmp_path / "thin_metrics_demo.csv"
    old.write_text("historical,unchanged\n", encoding="utf-8")
    args = ["--run", "demo", "--results-root", str(tmp_path), "--out", str(tmp_path),
            "--datasets", "DS", "--source-threshold", "0.5", "--dataset-scale", "DS=4",
            "--sensitivity-scales", "2", "4", "6"]
    assert tv.main(args) == 0
    assert old.read_text(encoding="utf-8") == "historical,unchanged\n"
    frame = pd.read_csv(tmp_path / "thin_metrics_v2_demo.csv")
    means = pd.read_csv(tmp_path / "thin_metrics_v2_demo_means.csv")
    assert frame.loc[0, "scale_mode"] == "dataset"
    assert frame.loc[0, "scale_value"] == 4.0
    assert frame.loc[0, "d_max"] == 4.0
    assert len(json.loads(frame.loc[0, "sensitivity_metrics"])) == 3
    assert "thin_f1" in frame and "thin_f1_mean" in means
    assert "non-gating" in frame.loc[0, "legacy_metric_role"]
    assert "gating" in capsys.readouterr().out.lower()
    with pytest.raises(FileExistsError):
        tv.main(args)


def test_invalid_scales_are_rejected():
    gt = two_lines()
    for value in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            score(gt, gt, d_max=value)
    with pytest.raises(ValueError):
        tv.scale_sensitivity(gt.astype(float), gt, np.ones_like(gt), 0.5, (2.0, 4.0))
