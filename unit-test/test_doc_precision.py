"""Documentation-precision checks (ticket 53 fixes 6 and 7).

Fix 6 (documentation only, no behavior change): the validation-checkpointing
code must record that validation selection uses unmasked validation metrics
while final scoring uses the masked protocol, that the asymmetry is intended
and frozen (decision D033), and that a masked-validation variant may only
enter as a separately labeled protocol experiment.

Fix 7 (documentation only): every control implementation must state the
precise contrast it supports instead of a loose "matched control" claim.
Parameter deltas quoted in those docstrings are verified from the
constructors by the model unit tests.

Run:
    python -m pytest unit-test/test_doc_precision.py -q
"""

import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_repo_file(rel):
    with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as handle:
        return handle.read()


class TestFix6SelectionPolicyDocumentation(unittest.TestCase):
    def test_train_cyclical_documents_masked_unmasked_asymmetry(self):
        text = read_repo_file("train_cyclical.py")
        self.assertIn("D033", text)
        self.assertIn("unmasked", text)
        self.assertIn("masked protocol", text)
        self.assertIn("intended and frozen", text)
        self.assertIn("separately labeled protocol experiment", text)


class TestFix7ControlContrastDocumentation(unittest.TestCase):
    def test_cross_gate_plain_isolates_cross_gating_only(self):
        text = read_repo_file("models/cross_gate_fusion.py")
        self.assertIn("cross-gating algebra only", text)
        self.assertIn("320 parameters", text)
        self.assertIn("4,625", text)
        self.assertIn("4,945", text)
        self.assertNotIn("matched-budget", text)

    def test_dwt_control_shares_haar_split(self):
        text = read_repo_file("models/dwt_fusion.py")
        self.assertIn("shares the Haar split", text)
        self.assertIn("6,881", text)
        self.assertIn("isolates the cross-gated sigmoid fusion", text)
        self.assertNotIn("matched-parameter", text)

    def test_sarf_plain_is_purely_linear(self):
        text = read_repo_file("models/sarf_fusion.py")
        self.assertIn("purely linear", text)
        self.assertIn("10,337", text)
        self.assertIn("conflates gating with nonlinearity", text)
        self.assertNotIn("matched-budget", text)

    def test_proto_gate_controls_state_their_isolation(self):
        text = read_repo_file("models/proto_gate.py")
        self.assertIn("availability of suppression", text)
        self.assertIn("extra trainable scalar", text)
        self.assertIn("multiplicative global gate", text)
        self.assertIn("additive local projection", text)
        self.assertNotIn("Matched-budget", text)

    def test_loose_matched_control_wording_is_gone(self):
        for rel in (
            "models/cross_gate_fusion.py",
            "models/dwt_fusion.py",
            "models/sarf_fusion.py",
            "models/proto_gate.py",
        ):
            text = read_repo_file(rel)
            self.assertNotIn("matched-budget", text, msg=rel)
            self.assertNotIn("Matched-budget", text, msg=rel)
            self.assertNotIn("matched-parameter", text, msg=rel)


class TestQuotedParameterDeltas(unittest.TestCase):
    """Pin the parameter counts the docstrings quote (read from constructors)."""

    @staticmethod
    def n(model):
        return sum(p.numel() for p in model.parameters())

    def test_cross_gate_plain_is_320_lighter_at_c16(self):
        from models.cross_gate_fusion import CrossGatedFusion, PlainConcatFusion

        corrected = self.n(CrossGatedFusion(16))
        plain = self.n(PlainConcatFusion(16))
        self.assertEqual(corrected, 4945)
        self.assertEqual(plain, 4625)
        self.assertEqual(corrected - plain, 320)

    def test_dwt_control_is_parameter_identical_at_c32(self):
        from models.dwt_fusion import HaarDWTFusion, HaarPlainControl

        self.assertEqual(self.n(HaarDWTFusion(32)), 6881)
        self.assertEqual(self.n(HaarPlainControl(32)), 6881)

    def test_sarf_plain_is_parameter_identical_at_c16(self):
        from models.sarf_fusion import SarfFusion, SarfPlainControl

        self.assertEqual(self.n(SarfFusion(16)), 10337)
        self.assertEqual(self.n(SarfPlainControl(16)), 10337)

    def test_proto_gate_counts(self):
        from models.proto_gate import (
            CorrectedProtoGate,
            PlainProtoControl,
            SEProtoGate,
        )

        corrected = self.n(CorrectedProtoGate(16))
        self.assertEqual(self.n(SEProtoGate(16)) - corrected, 1)
        self.assertEqual(self.n(PlainProtoControl(16)), corrected)


if __name__ == "__main__":
    unittest.main()
