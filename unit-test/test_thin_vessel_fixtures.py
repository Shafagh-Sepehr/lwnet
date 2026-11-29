"""Connectivity-failure fixtures for thin_vessel_metrics (ticket 53 fix 2).

Canonical per-branch semantics (alignment pass; lower is better, 0 = perfect):

    connectivity_failures: per GT corridor branch (8-connected component of
    dilate2(GT)), predicted fragments overlapping that branch contribute
    max(0, k - 1) failures for k > 1 (breaks) and +1 for k = 0 (a missed
    branch).  Per-defect scale is unit and every defect counts once: a 3-px
    break costs 1, not 2.  Missing branches count as failures, so an empty
    prediction pays one failure per branch and never scores as best.

Scope note (review findings F-1 + adjudication): spurious bridges between
branches and detached false-positive islands are unpenalized by this proxy
(pair with Dice/precision).  The legacy ``connectivity_components`` raw
fragment count is restored byte-unchanged as a labeled non-ranking
diagnostic (review finding O-5).

Reviewer A's fixture design: empty prediction, thick-blob false positive,
broken branch, deleted branch, spurious bridge, matched-Dice synthetic cases.

Run:
    python -m pytest unit-test/test_thin_vessel_fixtures.py -q
"""

import os
import sys
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, TOOLS_DIR)

import thin_vessel_metrics as tv


SIZE = 32
THRESHOLD = 0.5


def base_gt():
    """Two separated 1-px vessel trees (rows 10 and 22, cols 4..27)."""
    gt = np.zeros((SIZE, SIZE), dtype=bool)
    gt[10, 4:28] = True
    gt[22, 4:28] = True
    return gt


def metrics(pred_bool, gt):
    mask = np.ones((SIZE, SIZE), dtype=bool)
    return tv.image_metrics(
        pred_bool.astype(float), gt, mask, THRESHOLD, 2.0
    )


def dice(pred_bool, gt):
    im_sum = gt.sum() + pred_bool.sum()
    if im_sum == 0:
        return 1.0
    inter = np.logical_and(gt, pred_bool).sum()
    return 2.0 * inter / im_sum


class TestEmptyPrediction(unittest.TestCase):
    def test_empty_prediction_is_not_best(self):
        gt = base_gt()
        perfect = metrics(gt.copy(), gt)
        empty = metrics(np.zeros_like(gt), gt)
        self.assertEqual(perfect["connectivity_failures"], 0.0)
        self.assertEqual(perfect["connectivity_coverage"], 1.0)
        self.assertEqual(empty["n_gt_branches"], 2)
        self.assertEqual(empty["n_missed_branches"], 2)
        self.assertEqual(empty["connectivity_failures"], 2.0)
        self.assertEqual(empty["connectivity_coverage"], 0.0)
        self.assertGreater(
            empty["connectivity_failures"], perfect["connectivity_failures"]
        )

    def test_absent_in_corridor_counts_missing_branches_as_failures(self):
        gt = base_gt()
        blob = np.zeros((SIZE, SIZE), dtype=bool)
        blob[2:8, 2:8] = True  # FP mass entirely off the GT corridor
        m = metrics(blob, gt)
        # No fragment touches either branch: both missed -> 2 failures.
        self.assertEqual(m["n_missed_branches"], 2)
        self.assertEqual(m["connectivity_failures"], 2.0)
        self.assertGreater(m["connectivity_failures"], 0.0)

    def test_legacy_components_still_scores_empty_as_zero(self):
        # Labeled non-ranking diagnostic, byte-unchanged (review finding O-5):
        # the empty prediction still yields 0 raw fragments -- which is
        # exactly why runs must never be ranked on this column.
        gt = base_gt()
        empty = metrics(np.zeros_like(gt), gt)
        self.assertEqual(empty["connectivity_components"], 0.0)


class TestBrokenBranch(unittest.TestCase):
    def test_gap_costs_one_failure_per_break(self):
        gt = base_gt()
        pred = gt.copy()
        pred[10, 14:17] = False  # 3-px gap in tree A
        m = metrics(pred, gt)
        # Canonical per-defect scale: one break = (2 - 1) = 1 failure.
        self.assertEqual(m["n_gt_branches"], 2)
        self.assertEqual(m["n_missed_branches"], 0)
        self.assertEqual(m["connectivity_failures"], 1.0)
        self.assertEqual(m["connectivity_coverage"], 1.0)
        self.assertEqual(m["connectivity_components"], 3.0)


class TestDeletedBranch(unittest.TestCase):
    def test_missing_tree_is_one_failure(self):
        gt = base_gt()
        pred = np.zeros((SIZE, SIZE), dtype=bool)
        pred[10, 4:28] = True  # tree A only, tree B deleted
        m = metrics(pred, gt)
        self.assertEqual(m["n_missed_branches"], 1)
        self.assertEqual(m["connectivity_failures"], 1.0)
        self.assertEqual(m["connectivity_coverage"], 0.5)


class TestThickBlobFalsePositive(unittest.TestCase):
    def test_blob_where_vessels_should_be_is_not_best(self):
        gt = base_gt()
        blob = np.zeros((SIZE, SIZE), dtype=bool)
        blob[6:14, 12:20] = True  # thick blob over tree A's middle
        m = metrics(blob, gt)
        # Branch A has one blob fragment (0 failures); branch B is missed (1).
        self.assertEqual(m["n_missed_branches"], 1)
        self.assertEqual(m["connectivity_failures"], 1.0)
        self.assertGreater(m["connectivity_failures"], 0.0)


class TestSpuriousBridge(unittest.TestCase):
    def test_bridge_is_unpenalized_scope_note(self):
        # Scope note (F-1 adjudication): a spurious bridge joining two
        # branches leaves each branch with one predicted fragment, so this
        # proxy does not penalize it -- pair with Dice/precision.
        gt = base_gt()
        pred = gt.copy()
        pred[11:22, 15] = True  # vertical connector joining A and B
        m = metrics(pred, gt)
        self.assertEqual(m["connectivity_failures"], 0.0)
        self.assertEqual(m["connectivity_coverage"], 1.0)


class TestMatchedDice(unittest.TestCase):
    def test_matched_dice_distinguishes_one_break_from_two(self):
        gt = base_gt()
        one_gap = gt.copy()
        one_gap[10, 10:16] = False  # one 6-px gap
        two_gaps = gt.copy()
        two_gaps[10, 10:13] = False  # one 3-px gap
        two_gaps[10, 20:23] = False  # a second 3-px gap
        self.assertAlmostEqual(
            dice(one_gap, gt), dice(two_gaps, gt), places=15
        )
        m_one = metrics(one_gap, gt)
        m_two = metrics(two_gaps, gt)
        self.assertEqual(m_one["connectivity_failures"], 1.0)
        self.assertEqual(m_two["connectivity_failures"], 2.0)
        self.assertGreater(
            m_two["connectivity_failures"], m_one["connectivity_failures"]
        )

    def test_matched_dice_thickening_vs_breakage_documents_scope(self):
        # At matched Dice (0.5) the proxy punishes the broken prediction and
        # does NOT punish attached overprediction (thickening): documented
        # scope limit -- continuity/completeness only, pair with precision.
        gt = base_gt()
        thick = np.zeros((SIZE, SIZE), dtype=bool)
        thick[9:12, 4:28] = True  # tree A thickened to 3 px
        thick[21:24, 4:28] = True  # tree B thickened to 3 px
        broken = np.zeros((SIZE, SIZE), dtype=bool)
        broken[10, 4:8] = True
        broken[10, 24:28] = True
        broken[22, 4:8] = True
        broken[22, 24:28] = True
        self.assertAlmostEqual(dice(thick, gt), 0.5, places=15)
        self.assertAlmostEqual(dice(broken, gt), 0.5, places=15)
        m_thick = metrics(thick, gt)
        m_broken = metrics(broken, gt)
        self.assertEqual(m_thick["connectivity_failures"], 0.0)
        self.assertEqual(m_broken["connectivity_failures"], 2.0)


if __name__ == "__main__":
    unittest.main()
