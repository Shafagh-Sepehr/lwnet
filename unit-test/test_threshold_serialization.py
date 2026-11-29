"""Exact-threshold serialization (ticket 53 fix 4).

The defect: analyze_results writes opt_t to training_performance.csv and the
auxiliary readers round-trip it through pandas' default float parser, which
alters values at bin boundaries (measured: 0.42745098039215684 ->
0.4274509803921568).  Because the 256-point grid lands exactly on k/255 and
predictions are uint8 PNG values v/255, a 1-ULP threshold drop flips the
strict-``>`` decision for the entire v == k intensity bin.

Fix: the ONE canonical serialization is float.hex() (columns opt_t_hex /
threshold_hex); reconstruction goes through eval_common.threshold_from_hex
only.  Pre-fix CSVs without a hex cell are read from the raw opt_t text with
Python's correctly-rounded float().

Tests push a threshold tie through both reporting paths (the evaluator's own
per-image report and the analysis/summary means output) and prove exact
value preservation.

Run:
    python -m pytest unit-test/test_threshold_serialization.py -q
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = osp.join(REPO_ROOT, "tools")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, TOOLS_DIR)

import eval_common as ec

# The knife-edge value: np.linspace(0, 1, 256)[109] == 109/255 exactly.
KNIFE = float(np.linspace(0.0, 1.0, 256)[109])
KNIFE_HEX = KNIFE.hex()


class TestHexSerialization(unittest.TestCase):
    def test_hex_round_trip_is_exact(self):
        self.assertEqual(ec.threshold_from_hex(ec.threshold_to_hex(KNIFE)), KNIFE)
        self.assertEqual(ec.threshold_from_hex(KNIFE_HEX).hex(), KNIFE_HEX)

    def test_pandas_default_parser_alters_the_value(self):
        # Documents the measured defect; this behavior of pandas is why the
        # hex serialization exists.
        with tempfile.TemporaryDirectory(prefix="lwnet_thr_") as tmp:
            path = osp.join(tmp, "t.csv")
            pd.DataFrame({"opt_t": [KNIFE]}).to_csv(path, index=False)
            parsed = float(pd.read_csv(path)["opt_t"].iloc[0])
        self.assertNotEqual(parsed, KNIFE)
        self.assertNotEqual(parsed.hex(), KNIFE_HEX)


class TestReadSourceThreshold(unittest.TestCase):
    def _write_perf(self, tmp, columns):
        perf = osp.join(tmp, "DRIVE", "experiments", "runA", "perf")
        os.makedirs(perf, exist_ok=True)
        pd.DataFrame(columns, index=[0]).to_csv(
            osp.join(perf, "training_performance.csv"), index=False
        )

    def test_hex_column_reconstructs_exact_value(self):
        with tempfile.TemporaryDirectory(prefix="lwnet_thr_") as tmp:
            self._write_perf(
                tmp,
                {"auc": [0.9], "opt_t": [KNIFE], "opt_t_hex": [KNIFE_HEX]},
            )
            value = ec.read_source_threshold(tmp, "runA", "DRIVE")
        self.assertEqual(value, KNIFE)
        self.assertEqual(value.hex(), KNIFE_HEX)

    def test_legacy_csv_without_hex_still_exact(self):
        # Archived runs predate opt_t_hex; the raw-text fallback must return
        # the exact double, not the pandas-parsed neighbour.
        with tempfile.TemporaryDirectory(prefix="lwnet_thr_") as tmp:
            self._write_perf(tmp, {"auc": [0.9], "opt_t": [KNIFE]})
            value = ec.read_source_threshold(tmp, "runA", "DRIVE")
        self.assertEqual(value, KNIFE)
        self.assertEqual(value.hex(), KNIFE_HEX)


def _write_probability_png(path, probability):
    os.makedirs(osp.dirname(path), exist_ok=True)
    array = np.rint(np.asarray(probability, dtype=float) * 255.0).astype(
        np.uint8
    )
    Image.fromarray(array, mode="L").save(path)


def _write_uint8(path, array):
    os.makedirs(osp.dirname(path), exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8) * 255, mode="L").save(path)


class TestTieThroughReportingPaths(unittest.TestCase):
    """One uint8 pixel sitting exactly on the threshold (v=109 -> 109/255)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="lwnet_thr_paths_")
        self.data_root = osp.join(self.tmp, "data")
        self.results_root = osp.join(self.tmp, "results")
        self.out_dir = osp.join(self.tmp, "out")

        gt = np.zeros((8, 8), dtype=bool)
        gt[4, 4] = True
        mask = np.ones((8, 8), dtype=bool)
        _write_uint8(osp.join(self.data_root, "DS", "gt", "im1.png"), gt)
        _write_uint8(osp.join(self.data_root, "DS", "mask", "im1.png"), mask)
        pd.DataFrame(
            [
                {
                    "im_paths": "data/DS/images\\im1.png",
                    "gt_paths": "data/DS/gt\\im1.png",
                    "mask_paths": "data/DS/mask\\im1.png",
                }
            ]
        ).to_csv(
            osp.join(self.data_root, "DS", "test_all.csv"), index=False
        )

        # Prediction: the GT pixel holds exactly the tie value 109/255.
        pred = np.zeros((8, 8), dtype=float)
        pred[4, 4] = 109.0 / 255.0
        _write_probability_png(
            osp.join(self.results_root, "DS", "experiments", "runA", "im1.png"),
            pred,
        )
        perf = osp.join(
            self.results_root, "DRIVE", "experiments", "runA", "perf"
        )
        os.makedirs(perf, exist_ok=True)
        pd.DataFrame(
            {
                "auc": [0.9],
                "opt_t": [KNIFE],
                "opt_t_hex": [KNIFE_HEX],
            }
        ).to_csv(osp.join(perf, "training_performance.csv"), index=False)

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

    def test_tie_preserved_through_evaluator_report_and_summary(self):
        result = self._run_tool("thin_vessel_metrics.py", [])
        self.assertEqual(
            result.returncode, 0, msg=result.stdout + result.stderr
        )

        # Reporting path 1: the evaluator's own per-image report.
        frame = pd.read_csv(osp.join(self.out_dir, "thin_metrics_runA.csv"))
        row = frame.iloc[0]
        exact = ec.threshold_from_hex(str(row["threshold_hex"]))
        self.assertEqual(exact, KNIFE)
        self.assertEqual(exact.hex(), KNIFE_HEX)
        # The tie pixel must be excluded (strict >, analyze_results rule):
        # an off-by-one-ULP threshold would flip this to 1.
        self.assertEqual(int(row["n_pred_pixels"]), 0)
        self.assertAlmostEqual(float(row["thin_recall"]), 0.0, places=15)

        # Reporting path 2: the analysis/summary output.
        means = pd.read_csv(
            osp.join(self.out_dir, "thin_metrics_runA_means.csv")
        )
        mean_exact = ec.threshold_from_hex(str(means.iloc[0]["threshold_hex"]))
        self.assertEqual(mean_exact, KNIFE)
        self.assertEqual(mean_exact.hex(), KNIFE_HEX)

    def test_tie_preserved_through_protocol_slack_rows(self):
        result = self._run_tool("protocol_slack.py", [])
        self.assertEqual(
            result.returncode, 0, msg=result.stdout + result.stderr
        )
        frame = pd.read_csv(osp.join(self.out_dir, "protocol_slack_runA.csv"))
        source_rows = frame[frame["thr_knob"] == "source"]
        self.assertGreater(len(source_rows), 0)
        for _, row in source_rows.iterrows():
            self.assertEqual(
                ec.threshold_from_hex(str(row["source_thr_hex"])), KNIFE
            )
            self.assertEqual(
                ec.threshold_from_hex(str(row["thr_value_hex"])), KNIFE
            )
        default = source_rows[
            (source_rows["fov"] == "masked")
            & (source_rows["agg"] == "pooled")
            & (source_rows["pp"] == "none")
        ].iloc[0]
        # Tie excluded: the single GT pixel is never predicted.
        self.assertEqual(int(default["n_pred_positive"]), 0)


class TestAnalyzeResultsWriter(unittest.TestCase):
    def test_writer_emits_exact_opt_t_hex(self):
        tmp = tempfile.mkdtemp(prefix="lwnet_thr_writer_")
        try:
            for name in ("train", "val", "test"):
                rows = []
                for index in (1, 2):
                    gt = np.zeros((8, 8), dtype=bool)
                    gt[2:4, 2:4] = True if index == 1 else False
                    gt[6:8, 6:8] = True
                    mask = np.ones((8, 8), dtype=bool)
                    _write_uint8(
                        osp.join(tmp, "data", "DRIVE", "gt",
                                 "im{}_{}.png".format(name, index)),
                        gt,
                    )
                    _write_uint8(
                        osp.join(tmp, "data", "DRIVE", "mask",
                                 "im{}_{}.png".format(name, index)),
                        mask,
                    )
                    pred = gt.astype(float)
                    _write_probability_png(
                        osp.join(tmp, "preds",
                                 "im{}_{}.png".format(name, index)),
                        pred,
                    )
                    rows.append(
                        {
                            "im_paths": "data/DRIVE/images\\im{}_{}.png".format(
                                name, index
                            ),
                            "gt_paths": "data/DRIVE/gt\\im{}_{}.png".format(
                                name, index
                            ),
                            "mask_paths": "data/DRIVE/mask\\im{}_{}.png".format(
                                name, index
                            ),
                        }
                    )
                pd.DataFrame(rows).to_csv(
                    osp.join(tmp, "data", "DRIVE", name + ".csv"), index=False
                )
            command = [
                sys.executable,
                osp.join(REPO_ROOT, "analyze_results.py"),
                "--path_train_preds",
                osp.join(tmp, "preds"),
                "--path_test_preds",
                osp.join(tmp, "preds"),
                "--train_dataset",
                "DRIVE",
                "--test_dataset",
                "DRIVE",
            ]
            result = subprocess.run(
                command, capture_output=True, text=True, cwd=tmp
            )
            self.assertEqual(
                result.returncode, 0, msg=result.stdout + result.stderr
            )
            perf_csv = osp.join(
                tmp, "preds", "perf", "training_performance.csv"
            )
            frame = pd.read_csv(perf_csv, dtype=str)
            self.assertIn("opt_t_hex", frame.columns)
            cell = frame["opt_t"].iloc[0]
            exact = ec.threshold_from_hex(frame["opt_t_hex"].iloc[0])
            self.assertEqual(exact, float(cell))
            self.assertEqual(exact.hex(), float(cell).hex())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
