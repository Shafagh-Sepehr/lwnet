"""Ticket 53 fix 2: thin-vessel connectivity proxy semantics.

The historical ``connectivity_components`` count scored an empty prediction
as 0 components, and the tool's "lower is better" wording made that look
optimal.  Chosen fix policy (ticket 53 item 2): **count missing branches as
failures**.  The primary connectivity score is ``connectivity_failures``:

    per GT corridor branch (connected component of dilate2(GT)):
        fragments_b = predicted fragments overlapping that branch
        failures   += 0                      if fragments_b == 1
                    + (fragments_b - 1)      if fragments_b > 1   (breaks)
                    + 1                      if fragments_b == 0   (missed)

so an absent prediction costs one failure per branch and can never score as
best.  The legacy raw fragment count is kept as a labeled diagnostic and is
not a ranking score.

Fixtures (Reviewer A's design): empty prediction, thick-blob false positive,
broken branch, matched-Dice synthetic cases.

Run: python -m pytest unit-test/test_ticket53_thin_metrics.py -q
"""

import os
import os.path as osp
import sys
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = osp.join(REPO_ROOT, "tools")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, TOOLS_DIR)

import eval_common as ec  # noqa: E402
import thin_vessel_metrics as tv  # noqa: E402


def _two_branches():
    """Two separated 1-px horizontal branches (two GT corridor branches)."""
    gt = np.zeros((16, 16), dtype=bool)
    gt[4, 2:12] = True
    gt[11, 2:12] = True
    mask = np.ones((16, 16), dtype=bool)
    return gt, mask


class EmptyPredictionTests(unittest.TestCase):
    def test_empty_prediction_is_not_best(self):
        gt, mask = _two_branches()
        empty = np.zeros_like(gt, dtype=float)
        perfect = gt.astype(float)

        empty_metrics = tv.image_metrics(empty, gt, mask, 0.5, 2.0)
        perfect_metrics = tv.image_metrics(perfect, gt, mask, 0.5, 2.0)

        # The chosen policy: missing branches count as failures, so the
        # absent prediction pays one failure per GT branch.
        self.assertEqual(empty_metrics["n_gt_branches"], 2)
        self.assertEqual(empty_metrics["n_missed_branches"], 2)
        self.assertEqual(empty_metrics["connectivity_failures"], 2.0)
        self.assertEqual(empty_metrics["connectivity_coverage"], 0.0)
        self.assertEqual(perfect_metrics["connectivity_failures"], 0.0)
        self.assertEqual(perfect_metrics["connectivity_coverage"], 1.0)
        self.assertGreater(empty_metrics["connectivity_failures"],
                           perfect_metrics["connectivity_failures"])

    def test_empty_prediction_loses_to_partial_coverage(self):
        gt, mask = _two_branches()
        one_branch = np.zeros_like(gt, dtype=float)
        one_branch[4, 2:12] = 1.0

        empty_metrics = tv.image_metrics(np.zeros_like(gt), gt, mask, 0.5, 2.0)
        partial_metrics = tv.image_metrics(one_branch, gt, mask, 0.5, 2.0)
        self.assertEqual(partial_metrics["n_missed_branches"], 1)
        self.assertGreater(empty_metrics["connectivity_failures"],
                           partial_metrics["connectivity_failures"])

    def test_empty_prediction_shows_zero_coverage_in_means(self):
        gt, mask = _two_branches()
        frame_rows = []
        for name, pred in (("im_empty", np.zeros_like(gt)),
                           ("im_perfect", gt.astype(float))):
            metrics = tv.image_metrics(pred, gt, mask, 0.5, 2.0)
            frame_rows.append({"run": "r", "dataset": "DS", "image": name,
                               "threshold": 0.5,
                               "threshold_hex": ec.threshold_to_hex(0.5),
                               "thin_radius": 2.0,
                               "fov": "masked", **metrics})
        import pandas as pd
        means = tv.dataset_means(pd.DataFrame(frame_rows))
        row = means.iloc[0]
        self.assertEqual(row["connectivity_failures_mean"], 1.0)
        self.assertEqual(row["connectivity_coverage_mean"], 0.5)
        self.assertEqual(row["n_failures_defined"], 2)


class ThickBlobFixtureTests(unittest.TestCase):
    def test_thick_blob_rim_contributes_but_center_does_not(self):
        # Reviewer A's synthetic thick rectangle: the EDT <= r thin band
        # includes the perimeter of a thick blob but excludes its interior.
        gt = np.zeros((16, 16), dtype=bool)
        gt[3:12, 3:12] = True  # 9x9 thick blob
        mask = np.ones((16, 16), dtype=bool)

        rim_only = np.zeros_like(gt, dtype=float)
        rim_only[3:12, 3:12] = 1.0
        rim_only[5:10, 5:10] = 0.0  # keep only a border band
        center_only = np.zeros_like(gt, dtype=float)
        center_only[6:9, 6:9] = 1.0

        rim_metrics = tv.image_metrics(rim_only, gt, mask, 0.5, 2.0)
        center_metrics = tv.image_metrics(center_only, gt, mask, 0.5, 2.0)
        self.assertLess(rim_metrics["n_thin_pixels"], rim_metrics["n_gt_pixels"])
        self.assertAlmostEqual(rim_metrics["thin_recall"], 1.0, places=15)
        self.assertEqual(center_metrics["thin_recall"], 0.0)
        # The failure score gives the rim-only "false positive" full marks on
        # this single-blob GT; the exposure is documented in the module.
        self.assertEqual(rim_metrics["connectivity_failures"], 0.0)

    def test_module_documents_the_proxy(self):
        doc = tv.__doc__ or ""
        self.assertIn("diagnostic", doc.lower())
        self.assertIn("missing branches", doc.lower())
        self.assertIn("failures", doc.lower())
        self.assertIn("thick", doc.lower())


class BrokenBranchTests(unittest.TestCase):
    def test_broken_branch_scores_worse_than_connected(self):
        gt, mask = _two_branches()
        intact = gt.astype(float)
        broken = gt.astype(float)
        broken[4, 7] = 0.0  # cut the upper branch into two fragments

        intact_metrics = tv.image_metrics(intact, gt, mask, 0.5, 2.0)
        broken_metrics = tv.image_metrics(broken, gt, mask, 0.5, 2.0)
        self.assertEqual(intact_metrics["connectivity_failures"], 0.0)
        self.assertEqual(broken_metrics["connectivity_failures"], 1.0)
        self.assertGreater(broken_metrics["connectivity_failures"],
                           intact_metrics["connectivity_failures"])


class MatchedDiceTests(unittest.TestCase):
    def test_matched_dice_cases_are_separated_by_failures(self):
        # Deleted branch vs thickening at exactly matched Dice: both score
        # Dice = 2*10/30 = 2*20/60 = 0.6667 against the 20-px GT, but the
        # failure score must rank the deleted branch (a missed branch) worse
        # than the thickened prediction (all branches detected).
        gt, mask = _two_branches()

        deleted = np.zeros_like(gt, dtype=float)
        deleted[4, 2:12] = 1.0  # only the upper branch (10 GT px missed)

        thickened = gt.astype(float)
        thickened[5, 2:12] = 1.0   # thickening spur merged into branch 1
        thickened[10, 2:12] = 1.0  # thickening spur merged into branch 2

        dice_deleted = ec.dice_score(gt, deleted > 0.5)
        dice_thickened = ec.dice_score(gt, thickened > 0.5)
        self.assertLess(abs(dice_deleted - dice_thickened), 0.03,
                        (dice_deleted, dice_thickened))

        deleted_metrics = tv.image_metrics(deleted, gt, mask, 0.5, 2.0)
        thickened_metrics = tv.image_metrics(thickened, gt, mask, 0.5, 2.0)
        self.assertEqual(deleted_metrics["n_missed_branches"], 1)
        self.assertEqual(thickened_metrics["n_missed_branches"], 0)
        self.assertGreater(deleted_metrics["connectivity_failures"],
                           thickened_metrics["connectivity_failures"])


if __name__ == "__main__":
    unittest.main()
