"""Ticket 53 fix 4: exact-threshold serialization and reconstruction.

The evaluator (``analyze_results.compute_performance``) selects ``opt_t`` on
the 256-point grid and writes it to ``perf/training_performance.csv``.  The
default pandas float parser corrupts many of those doubles at bin boundaries
(Reviewer B: the uint8 knife-edge; measured in this environment: 92 of 256
grid values do not survive a default ``read_csv`` round trip).

Canonical scheme (alignment pass, post-review adjudication): the ONE
canonical serialization is ``float.hex()`` in hex companion columns
(``opt_t_hex`` / ``threshold_hex`` / ``thr_value_hex`` / ``source_thr_hex``);
reconstruction goes through ``eval_common.threshold_from_hex`` only
(hex-first via ``read_source_threshold``, raw-text Python ``float()`` fallback
for legacy cells -- never the pandas default float parser).  The decimal
columns are kept alongside, written with the exact ``repr()`` float format
(``eval_common.exact_float_format``).  A threshold tie (prediction values
equal to the threshold, where strict ``>`` decisions flip on a 1-ULP change)
is pushed through BOTH reporting paths: the evaluator's own report
(``training_performance.csv`` / per-image CSV) and the analysis/summary
output (``thin_vessel_metrics`` means CSV), plus ``protocol_slack`` rows,
and the exact value is preserved in all of them (``float.hex()`` equality).

Run: python -m pytest unit-test/test_ticket53_opt_t.py -q
"""

import io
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

import eval_common as ec  # noqa: E402
import thin_vessel_metrics as tv  # noqa: E402
from analyze_results import compute_performance, write_training_performance_csv  # noqa: E402


def _corruptible_grid_point():
    """A 256-grid threshold whose repr survives repr() but not the default
    pandas parser, with the corrupted parse strictly below the true value so
    an exact-threshold tie flips its strict-'>' decision."""
    grid = np.linspace(0.0, 1.0, 256)
    for k in range(1, 256):
        t = float(grid[k])
        probe = pd.read_csv(io.StringIO("opt_t\n{}\n".format(repr(t))))
        parsed = float(probe["opt_t"].iloc[0])
        if parsed != t and parsed < t:
            return k, t, parsed
    raise AssertionError("no corruptible 256-grid point in this environment")


def _tie_arrays(t):
    """Predictions whose tie pixels equal ``t`` exactly.

    ``cutoff_dice``/``compute_performance`` with cut_off='dice' selects
    ``t`` uniquely as the first grid threshold whose Dice is maximal: below
    ``t`` the tie pixels (GT-negative) are false positives; at and above
    ``t`` strict '>' excludes them and Dice reaches its maximum.
    """
    pred = np.concatenate([
        np.full(6, t),    # tie-valued false positives (GT-negative)
        np.full(4, 1.0),  # true positives
        np.full(6, 0.0),  # true negatives
    ]).astype(np.float64)
    gts = np.concatenate([
        np.zeros(6, dtype=bool),
        np.ones(4, dtype=bool),
        np.zeros(6, dtype=bool),
    ])
    return pred, gts


class ExactThresholdSerializationTests(unittest.TestCase):
    def test_evaluator_selects_the_tie_threshold(self):
        _, t, _ = _corruptible_grid_point()
        pred, gts = _tie_arrays(t)
        *_, opt_t = compute_performance(pred, gts, opt_threshold=None,
                                        cut_off="dice", mode="train")
        self.assertEqual(float.hex(float(opt_t)), float.hex(t))

    def test_round_trip_preserves_the_value_in_the_evaluator_report(self):
        # Path 1: the evaluator's own report (training_performance.csv).
        _, t, corrupted = _corruptible_grid_point()
        pred, gts = _tie_arrays(t)
        *_, opt_t = compute_performance(pred, gts, opt_threshold=None,
                                        cut_off="dice", mode="train")
        tmp = tempfile.mkdtemp(prefix="lwnet_opt_t_")
        try:
            perf_dir = osp.join(tmp, "perf")
            os.makedirs(perf_dir)
            perf_csv = osp.join(perf_dir, "training_performance.csv")
            write_training_performance_csv(
                pd.DataFrame({"auc": [0.9], "acc": [0.9], "dice/F1": [0.8],
                              "MCC": [0.8], "spec": [0.9], "sens": [0.9],
                              "opt_t": [float(opt_t)]}),
                perf_csv)
            with open(perf_csv) as handle:
                lines = handle.read().strip().splitlines()
            header = lines[0].split(",")
            cells = lines[1].split(",")
            opt_t_cell = cells[header.index("opt_t")]
            opt_t_hex_cell = cells[header.index("opt_t_hex")]
            self.assertEqual(opt_t_cell, repr(float(t)))
            self.assertEqual(opt_t_hex_cell, float(t).hex())

            results_root = osp.join(tmp, "results")
            run_dir = osp.join(results_root, "DRIVE", "experiments", "runX",
                               "perf")
            os.makedirs(run_dir)
            shutil.copy(perf_csv, osp.join(run_dir, "training_performance.csv"))
            read_back = ec.read_source_threshold(results_root, "runX", "DRIVE")
            self.assertEqual(float.hex(read_back), float.hex(float(t)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_default_parser_flips_the_tie_but_the_fixed_path_does_not(self):
        _, t, corrupted = _corruptible_grid_point()
        pred, gts = _tie_arrays(t)
        exact_decisions = pred > t
        corrupted_decisions = pred > corrupted
        self.assertTrue(bool((exact_decisions != corrupted_decisions).any()),
                        "the fixture tie does not flip on the corrupted parse")
        *_, opt_t = compute_performance(pred, gts, opt_threshold=None,
                                        cut_off="dice", mode="train")
        self.assertTrue(bool(((pred > float(opt_t)) == exact_decisions).all()))

    def test_analysis_summary_output_preserves_the_value(self):
        # Path 2: the analysis/summary output (thin_vessel_metrics means CSV).
        _, t, _ = _corruptible_grid_point()
        pred, gts = _tie_arrays(t)
        *_, opt_t = compute_performance(pred, gts, opt_threshold=None,
                                        cut_off="dice", mode="train")
        tmp = tempfile.mkdtemp(prefix="lwnet_opt_t_sum_")
        try:
            data_root = osp.join(tmp, "data")
            results_root = osp.join(tmp, "results")
            out_dir = osp.join(tmp, "out")
            dataset = "DS"
            gt_img = np.zeros((8, 8), dtype=bool)
            gt_img[2:5, 2:5] = True
            mask = np.ones((8, 8), dtype=bool)
            os.makedirs(osp.join(data_root, dataset, "gt"))
            os.makedirs(osp.join(data_root, dataset, "mask"))
            Image.fromarray((gt_img * 255).astype(np.uint8), mode="L").save(
                osp.join(data_root, dataset, "gt", "im1.png"))
            Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(
                osp.join(data_root, dataset, "mask", "im1.png"))
            pd.DataFrame([{
                "im_paths": "data/{}/images\\im1.png".format(dataset),
                "gt_paths": "data/{}/gt\\im1.png".format(dataset),
                "mask_paths": "data/{}/mask\\im1.png".format(dataset),
            }]).to_csv(osp.join(data_root, dataset, "test_all.csv"), index=False)
            pred_dir = osp.join(results_root, dataset, "experiments", "runX")
            os.makedirs(pred_dir)
            Image.fromarray((gt_img * 255).astype(np.uint8), mode="L").save(
                osp.join(pred_dir, "im1.png"))
            run_dir = osp.join(results_root, "DRIVE", "experiments", "runX",
                               "perf")
            os.makedirs(run_dir)
            write_training_performance_csv(
                pd.DataFrame({"auc": [0.9], "acc": [0.9], "dice/F1": [0.8],
                              "MCC": [0.8], "spec": [0.9], "sens": [0.9],
                              "opt_t": [float(opt_t)]}),
                osp.join(run_dir, "training_performance.csv"))

            rc = tv.main(["--results-root", results_root, "--data-root",
                          data_root, "--run", "runX", "--datasets", dataset,
                          "--out", out_dir])
            self.assertEqual(rc, 0)
            means_csv = osp.join(out_dir, "thin_metrics_runX_means.csv")
            with open(means_csv) as handle:
                header, row = handle.read().strip().splitlines()[:2]
            threshold_cell = row.split(",")[header.split(",").index("threshold")]
            self.assertEqual(threshold_cell, repr(float(t)))
            self.assertEqual(float.hex(float(threshold_cell)),
                             float.hex(float(t)))
            frame = pd.read_csv(means_csv, float_precision="round_trip")
            self.assertEqual(float.hex(float(frame["threshold"].iloc[0])),
                             float.hex(float(t)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Hex-scheme tests (alignment pass): ported/adapted from Worker A's
# unit-test/test_threshold_serialization.py on research/fdpr-dbnet.
# ---------------------------------------------------------------------------

# The knife-edge value: np.linspace(0, 1, 256)[109] == 109/255 exactly.
KNIFE = float(np.linspace(0.0, 1.0, 256)[109])
KNIFE_HEX = KNIFE.hex()


def _write_probability_png(path, probability):
    os.makedirs(osp.dirname(path), exist_ok=True)
    array = np.rint(np.asarray(probability, dtype=float) * 255.0).astype(
        np.uint8
    )
    Image.fromarray(array, mode="L").save(path)


def _write_uint8(path, array):
    os.makedirs(osp.dirname(path), exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8) * 255, mode="L").save(path)


class TestHexSerialization(unittest.TestCase):
    def test_hex_round_trip_is_exact(self):
        self.assertEqual(ec.threshold_from_hex(ec.threshold_to_hex(KNIFE)), KNIFE)
        self.assertEqual(ec.threshold_from_hex(KNIFE_HEX).hex(), KNIFE_HEX)

    def test_pandas_default_parser_alters_the_value(self):
        # Documents the measured defect; this behavior of pandas is why the
        # hex serialization is canonical.
        with tempfile.TemporaryDirectory(prefix="lwnet_thr_") as tmp:
            path = osp.join(tmp, "t.csv")
            pd.DataFrame({"opt_t": [KNIFE]}).to_csv(path, index=False)
            parsed = float(pd.read_csv(path)["opt_t"].iloc[0])
        self.assertNotEqual(parsed, KNIFE)
        self.assertNotEqual(parsed.hex(), KNIFE_HEX)


class TestReadSourceThresholdHex(unittest.TestCase):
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


class TestTieThroughReportingPathsHex(unittest.TestCase):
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


class TestAnalyzeResultsWriterHex(unittest.TestCase):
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
