"""Known-answer tests for the ticket-28 evaluation tools.

Covers:
(a) an 8x8 hand-computable pooled Dice equals both the tool and a direct
    reimplementation of ``analyze_results.py``'s formula;
(b) pooled vs per-image-macro aggregation differ detectably;
(c) threshold knobs order sensibly on an asymmetric fixture
    (per-image-opt >= per-dataset-opt >= source);
(d) thin-vessel metrics on a 1-px line, a thick blob, and a cross skeleton;
(e) end-to-end CLI smoke on a synthetic results tree;
(f) optional real-results consistency check gated by ``LWNET_REAL_RESULTS``.

Run:
    python -m unittest unit-test/test_eval_tools.py -v
"""

import os
import os.path as osp
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = osp.join(REPO_ROOT, "tools")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, TOOLS_DIR)

import eval_common as ec
import protocol_slack as ps
import thin_vessel_metrics as tv


def _analyze_like_dice(pred, gt, mask, threshold):
    """Direct reimplementation of get_labels_preds + compute_performance dice."""
    pred_flat = pred.ravel()
    gt_flat = gt.ravel()
    mask_flat = mask.ravel()
    nofov_gt = gt_flat[mask_flat == True]  # noqa: E712 (mirror reference)
    nofov_pred = pred_flat[mask_flat == True]  # noqa: E712
    bin_preds = nofov_pred > threshold
    im_sum = nofov_gt.sum() + bin_preds.sum()
    if im_sum == 0:
        return 1
    intersection = np.logical_and(nofov_gt, bin_preds)
    return 2.0 * intersection.sum() / im_sum


class TestProtocolSlackFormulas(unittest.TestCase):
    def test_pooled_dice_matches_reference_formula(self):
        gt = np.zeros((8, 8), dtype=bool)
        gt[2:4, 2:5] = True  # 6 GT pixels
        pred_binary = np.zeros((8, 8), dtype=bool)
        pred_binary[2:4, 3:6] = True  # 6 predicted, intersection 4
        pred = np.where(pred_binary, 1.0, 0.0)
        mask = np.ones((8, 8), dtype=bool)
        mask[7, 7] = False  # excluded pixel is outside both regions

        expected = _analyze_like_dice(pred, gt, mask, 0.5)
        self.assertAlmostEqual(expected, 2.0 * 4 / 12, places=15)

        pred_values, gt_values = ec.masked_domain(pred, gt, mask, masked=True)
        stats = ps.ImageStats.from_arrays(pred_values, gt_values)
        confusion = stats.confusion(0.5)
        self.assertEqual(confusion, (4, 2, 2, 55))
        dice = ps.dice_from_confusion(*confusion[:3])
        self.assertEqual(dice, expected)  # exact float equality

        # Sanity-check the other two metrics against sklearn.
        from sklearn.metrics import matthews_corrcoef, roc_auc_score

        bin_preds = pred_values > 0.5
        self.assertAlmostEqual(
            ps.mcc_from_confusion(*confusion),
            matthews_corrcoef(gt_values.astype(int), bin_preds.astype(int)),
            places=15,
        )
        self.assertAlmostEqual(
            ps.auc_from_stats(stats),
            roc_auc_score(gt_values, pred_values),
            places=15,
        )

    def test_pooled_and_macro_differ(self):
        # Image 1: four GT pixels predicted perfectly.
        gt1 = np.zeros((8, 8), dtype=bool)
        gt1[1:3, 1:3] = True
        pred1 = gt1.astype(float)
        # Image 2: four GT pixels, empty prediction.
        gt2 = np.zeros((8, 8), dtype=bool)
        gt2[5:7, 5:7] = True
        pred2 = np.zeros((8, 8), dtype=float)

        confusion1 = (4, 0, 0, 60)
        confusion2 = (0, 0, 4, 60)
        dice_pooled, _ = ps.metrics_from_confusions(
            [confusion1, confusion2], "pooled"
        )
        dice_macro, _ = ps.metrics_from_confusions(
            [confusion1, confusion2], "per-image-macro"
        )
        self.assertAlmostEqual(dice_pooled, 8.0 / 12.0, places=15)
        self.assertAlmostEqual(dice_macro, 0.5, places=15)
        self.assertGreater(dice_pooled - dice_macro, 0.15)

    def test_threshold_knobs_order_on_asymmetric_fixture(self):
        # Image A: GT at 0.9, 90 false positives at 0.55.
        pred_a = np.concatenate(
            [np.full(10, 0.9), np.full(90, 0.55)]
        )
        gt_a = np.concatenate([np.ones(10), np.zeros(90)]).astype(bool)
        # Image B: GT at 0.4, no false positives.
        pred_b = np.concatenate(
            [np.full(10, 0.4), np.zeros(10)]
        )
        gt_b = np.concatenate([np.ones(10), np.zeros(10)]).astype(bool)

        stats_a = ps.ImageStats.from_arrays(pred_a, gt_a)
        stats_b = ps.ImageStats.from_arrays(pred_b, gt_b)
        plan = ps.build_fov_plan("masked", [stats_a, stats_b])

        source_threshold = 0.95
        source_confusions = ps._confusions_for_knob(
            plan, "source", source_threshold
        )
        dataset_confusions = ps._confusions_for_knob(
            plan, "dataset-opt", source_threshold
        )
        image_confusions = ps._confusions_for_knob(
            plan, "image-opt", source_threshold
        )

        dice_source, _ = ps.metrics_from_confusions(
            source_confusions, "pooled"
        )
        dice_dataset, _ = ps.metrics_from_confusions(
            dataset_confusions, "pooled"
        )
        dice_image, _ = ps.metrics_from_confusions(
            image_confusions, "pooled"
        )

        self.assertAlmostEqual(dice_source, 0.0, places=15)
        self.assertAlmostEqual(dice_dataset, 2.0 * 10 / 30.0, places=15)
        self.assertAlmostEqual(dice_image, 1.0, places=15)
        self.assertGreater(dice_image, dice_dataset)
        self.assertGreater(dice_dataset, dice_source)
        self.assertGreaterEqual(plan.dataset_opt, 0.55 - 1e-12)
        self.assertLessEqual(plan.dataset_opt, 0.9)

    def test_macro_auc_and_mcc_reference(self):
        from sklearn.metrics import matthews_corrcoef, roc_auc_score

        pred = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.4])
        gt = np.array([0, 0, 1, 1, 0, 1]).astype(bool)
        stats = ps.ImageStats.from_arrays(pred, gt)
        pooled_auc = ps.aggregate_auc([stats], "pooled")
        self.assertAlmostEqual(
            pooled_auc, roc_auc_score(gt, pred), places=15
        )
        macro_auc = ps.aggregate_auc([stats], "per-image-macro")
        self.assertAlmostEqual(macro_auc, roc_auc_score(gt, pred), places=15)

        confusion = stats.confusion(0.5)
        self.assertAlmostEqual(
            ps.mcc_from_confusion(*confusion),
            matthews_corrcoef(gt.astype(int), (pred > 0.5).astype(int)),
            places=15,
        )


class TestThinVesselMetrics(unittest.TestCase):
    def test_thin_line_recall_sensitive_to_breakage(self):
        gt = np.zeros((16, 16), dtype=bool)
        gt[8, 2:14] = True  # 12-px 1-px-wide line
        pred = np.zeros((16, 16), dtype=bool)
        pred[8, 2:8] = True  # 6 px
        pred[8, 9:14] = True  # 5 px (one-pixel gap)
        mask = np.ones((16, 16), dtype=bool)

        metrics = tv.image_metrics(pred.astype(float), gt, mask, 0.5, 2.0)
        self.assertEqual(metrics["n_thin_pixels"], 12)
        self.assertAlmostEqual(metrics["thin_recall"], 11.0 / 12.0, places=15)
        # Ticket 53 fix 2 (canonical per-branch): the 1-px gap splits the
        # corridor branch into two predicted fragments -> (2 - 1) = 1
        # failure; the legacy raw fragment count stays byte-unchanged at 2.
        self.assertEqual(metrics["connectivity_failures"], 1.0)
        self.assertEqual(metrics["connectivity_components"], 2.0)

    def test_thick_blob_interior_excluded_from_thin_band(self):
        gt = np.zeros((16, 16), dtype=bool)
        gt[3:12, 3:12] = True  # 9x9 thick blob
        mask = np.ones((16, 16), dtype=bool)
        distance = distance_transform_edt(gt)
        self.assertGreater(distance[7, 7], 2.0)
        thin = np.logical_and(gt, distance <= 2.0)
        self.assertFalse(thin[7, 7])  # deep interior excluded
        self.assertTrue(thin[3, 3])  # boundary band retained

        metrics = tv.image_metrics(gt.astype(float), gt, mask, 0.5, 2.0)
        self.assertAlmostEqual(metrics["thin_recall"], 1.0, places=15)

    def test_skeleton_coverage_on_cross(self):
        gt = np.zeros((17, 17), dtype=bool)
        gt[8, 2:15] = True
        gt[2:15, 8] = True  # cross, 25 pixels
        pred = np.zeros((17, 17), dtype=bool)
        pred[2:15, 8] = True  # vertical arm only
        mask = np.ones((17, 17), dtype=bool)

        metrics = tv.image_metrics(pred.astype(float), gt, mask, 0.5, 2.0)
        # 15 of 25 skeleton pixels lie within one dilation of the vertical arm.
        self.assertAlmostEqual(
            metrics["skeleton_coverage"], 15.0 / 25.0, places=15
        )

    def test_connectivity_counts_failures_in_gt_corridor(self):
        gt = np.zeros((16, 16), dtype=bool)
        gt[8, 2:14] = True
        pred = np.zeros((16, 16), dtype=bool)
        pred[8, 2:4] = True
        pred[8, 9:11] = True
        mask = np.ones((16, 16), dtype=bool)

        metrics = tv.image_metrics(pred.astype(float), gt, mask, 0.5, 2.0)
        # Ticket 53 fix 2 (canonical per-branch): the two stubs are two
        # fragments of one corridor branch -> (2 - 1) = 1 failure; the legacy
        # raw fragment count stays byte-unchanged at 2.
        self.assertEqual(metrics["connectivity_failures"], 1.0)
        self.assertEqual(metrics["connectivity_components"], 2.0)

    def test_mask_is_honoured(self):
        gt = np.zeros((16, 16), dtype=bool)
        gt[8, 2:14] = True
        pred = gt.astype(float)
        mask = np.ones((16, 16), dtype=bool)
        mask[8, 8] = False  # one GT pixel out of FOV

        metrics = tv.image_metrics(pred, gt, mask, 0.5, 2.0)
        self.assertEqual(metrics["n_gt_pixels"], 11)
        self.assertAlmostEqual(metrics["thin_recall"], 1.0, places=15)


def _write_uint8(path, array):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8) * 255, mode="L").save(path)


def _write_probability_png(path, probability):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    array = np.rint(np.asarray(probability, dtype=float) * 255.0).astype(
        np.uint8
    )
    Image.fromarray(array, mode="L").save(path)


class TestCliSmoke(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="lwnet_eval_tools_")
        self.data_root = osp.join(self.tmp, "data")
        self.results_root = osp.join(self.tmp, "results")
        self.out_dir = osp.join(self.tmp, "out")

        dataset = "DS"
        gt1 = np.zeros((8, 8), dtype=bool)
        gt1[1:3, 1:3] = True
        gt2 = np.zeros((8, 8), dtype=bool)
        gt2[5:7, 5:7] = True
        mask = np.ones((8, 8), dtype=bool)

        rows = []
        for index, gt in enumerate((gt1, gt2), start=1):
            name = "im{}".format(index)
            _write_uint8(
                osp.join(self.data_root, dataset, "gt", name + ".png"), gt
            )
            _write_uint8(
                osp.join(self.data_root, dataset, "mask", name + ".png"), mask
            )
            rows.append(
                {
                    "im_paths": "data/{}/images\\{}.png".format(dataset, name),
                    "gt_paths": "data/{}/gt\\{}.png".format(dataset, name),
                    "mask_paths": "data/{}/mask\\{}.png".format(dataset, name),
                }
            )
        csv_path = osp.join(self.data_root, dataset, "test_all.csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        for run, predictions in (
            ("runA", (gt1, np.zeros_like(gt2))),
            ("runB", (np.zeros_like(gt1), np.zeros_like(gt2))),
        ):
            for index, gt in enumerate(predictions, start=1):
                _write_probability_png(
                    osp.join(
                        self.results_root,
                        dataset,
                        "experiments",
                        run,
                        "im{}.png".format(index),
                    ),
                    gt.astype(float),
                )
            perf_dir = osp.join(
                self.results_root,
                "DRIVE",
                "experiments",
                run,
                "perf",
            )
            os.makedirs(perf_dir, exist_ok=True)
            pd.DataFrame(
                {
                    "auc": [0.9],
                    "acc": [0.9],
                    "dice/F1": [0.8],
                    "MCC": [0.8],
                    "spec": [0.9],
                    "sens": [0.9],
                    "opt_t": [0.5],
                }
            ).to_csv(
                osp.join(perf_dir, "training_performance.csv"), index=False
            )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_tool(self, script, extra):
        command = [
            sys.executable,
            osp.join(TOOLS_DIR, script),
            "--results-root",
            self.results_root,
            "--data-root",
            self.data_root,
            "--run",
            "runA",
            "--datasets",
            "DS",
            "--out",
            self.out_dir,
        ] + extra
        return subprocess.run(
            command, capture_output=True, text=True, cwd=REPO_ROOT
        )

    def test_protocol_slack_cli(self):
        result = self._run_tool(
            "protocol_slack.py", ["--ref-run", "runB"]
        )
        self.assertEqual(
            result.returncode, 0, msg=result.stdout + result.stderr
        )
        run_csv = osp.join(self.out_dir, "protocol_slack_runA.csv")
        ref_csv = osp.join(self.out_dir, "protocol_slack_runB.csv")
        budget_csv = osp.join(
            self.out_dir, "slack_budget_runA_vs_runB.csv"
        )
        for path in (run_csv, ref_csv, budget_csv):
            self.assertTrue(osp.isfile(path), msg=path)

        frame = pd.read_csv(run_csv)
        self.assertEqual(len(frame), len(ps.THR_KNOBS) * len(ps.FOV_KNOBS)
                         * len(ps.AGG_KNOBS) * len(ps.PP_KNOBS))
        default = frame[
            (frame["thr_knob"] == "source")
            & (frame["fov"] == "masked")
            & (frame["agg"] == "pooled")
            & (frame["pp"] == "none")
        ].iloc[0]
        self.assertAlmostEqual(default["dice"], 2.0 / 3.0, places=15)
        self.assertAlmostEqual(default["thr_value"], 0.5, places=15)

        budget = pd.read_csv(budget_csv)
        row = budget[
            (budget["knob"] == "default")
            & (budget["value"] == "source/masked/pooled/none")
        ].iloc[0]
        self.assertAlmostEqual(row["gap_default"], 2.0 / 3.0, places=15)

    def test_thin_vessel_cli(self):
        result = self._run_tool("thin_vessel_metrics.py", [])
        self.assertEqual(
            result.returncode, 0, msg=result.stdout + result.stderr
        )
        per_image_csv = osp.join(self.out_dir, "thin_metrics_runA.csv")
        means_csv = osp.join(self.out_dir, "thin_metrics_runA_means.csv")
        self.assertTrue(osp.isfile(per_image_csv))
        self.assertTrue(osp.isfile(means_csv))

        frame = pd.read_csv(per_image_csv)
        self.assertEqual(len(frame), 2)
        means = pd.read_csv(means_csv)
        row = means.iloc[0]
        self.assertAlmostEqual(row["thin_recall_mean"], 0.5, places=15)
        self.assertAlmostEqual(
            row["skeleton_coverage_mean"], 0.5, places=15
        )
        # Ticket 53 fix 2 (canonical per-branch): image 1 is a perfect
        # 1-branch prediction (0 failures); image 2 is empty on a 1-branch
        # GT (1 missed branch) -> mean 0.5.  The legacy raw fragment count
        # is restored byte-unchanged (1 and 0 -> mean 0.5) as a labeled
        # non-ranking diagnostic.
        self.assertAlmostEqual(
            row["connectivity_failures_mean"], 0.5, places=15
        )
        self.assertAlmostEqual(
            row["connectivity_components_mean"], 0.5, places=15
        )


class TestRealResultsOptional(unittest.TestCase):
    """Opt-in check against the archived results root.

    Set ``LWNET_REAL_RESULTS`` to the root that contains
    ``DRIVE/experiments/...`` and ``data/`` (the manager runs this).  Output is
    written to a temporary directory so the archived tree stays read-only.
    """

    @unittest.skipUnless(
        os.environ.get("LWNET_REAL_RESULTS"),
        "set LWNET_REAL_RESULTS to run the real-data consistency check",
    )
    def test_baseline_defaults_on_real_results(self):
        results_root = os.environ["LWNET_REAL_RESULTS"]
        run = "final_t4_src_baseline_bce_c20x50_ck20_seed0"
        with tempfile.TemporaryDirectory(prefix="lwnet_real_check_") as out_dir:
            command = [
                sys.executable,
                osp.join(TOOLS_DIR, "protocol_slack.py"),
                "--results-root",
                results_root,
                "--run",
                run,
                "--out",
                out_dir,
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            print(result.stdout)
            if result.returncode != 0:
                print(result.stderr)
            self.assertEqual(result.returncode, 0)
            frame = pd.read_csv(
                osp.join(out_dir, "protocol_slack_{}.csv".format(run))
            )
            defaults = frame[
                (frame["thr_knob"] == "source")
                & (frame["fov"] == "masked")
                & (frame["agg"] == "pooled")
                & (frame["pp"] == "none")
            ][["dataset", "thr_value", "dice", "mcc", "auc"]]
            print(defaults.to_string(index=False))

            # The masked default must not match the legacy unmasked CHASE/STARE
            # stored rows, but should match stored masked rows where available.
            drive = defaults[defaults["dataset"] == "DRIVE"].iloc[0]
            stored = pd.read_csv(
                osp.join(
                    results_root,
                    "DRIVE",
                    "experiments",
                    run,
                    "perf",
                    "test_performance.csv",
                )
            )["dice/F1"].iloc[0]
            self.assertAlmostEqual(drive["dice"], stored, places=9)


if __name__ == "__main__":
    unittest.main()
