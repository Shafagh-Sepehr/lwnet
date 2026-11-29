"""Documentation-precision checks (ticket 53 fixes 3, 6 and 7).

Fix 3 (documentation only): the dseaplain docstring must not claim "no
learned gating" -- the plain variant retains the spectral branch including
its sigmoid gate and removes only the cross gates.

Fix 6 (documentation only, no behavior change): the validation-checkpointing
code must record that validation selection uses unmasked validation metrics
while final scoring uses the masked protocol, that the asymmetry is intended
and frozen (decision D033), and that a masked-validation variant may only
enter as a separately labeled protocol experiment.

Fix 7 (documentation only): every control implementation must state the
precise contrast it supports instead of a loose "matched control" claim.

Run:
    python -m pytest unit-test/test_doc_precision.py -q
"""

import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_repo_file(rel):
    with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as handle:
        return handle.read()


class TestFix3DseaPlainDocstring(unittest.TestCase):
    def test_plain_variant_states_the_actual_contrast(self):
        text = read_repo_file("models/dsea_fusion.py")
        self.assertIn("no learned cross gating", text)
        self.assertIn("retains the spectral branch", text)
        self.assertIn("sigmoid gate", text)

    def test_false_no_learned_gating_claim_is_gone(self):
        text = read_repo_file("models/dsea_fusion.py")
        self.assertNotIn("no learned gating", text)


class TestFix6SelectionPolicyDocumentation(unittest.TestCase):
    def test_train_cyclical_documents_masked_unmasked_asymmetry(self):
        text = read_repo_file("train_cyclical.py")
        self.assertIn("D033", text)
        self.assertIn("unmasked", text)
        self.assertIn("masked protocol", text)
        self.assertIn("intended and frozen", text)
        self.assertIn("separately labeled protocol experiment", text)


class TestFix7ControlContrastDocumentation(unittest.TestCase):
    def test_spectral_gap_isolates_fourier_readout(self):
        text = read_repo_file("models/spectral_gate.py")
        self.assertIn("isolates the Fourier readout", text)
        self.assertIn("Confound", text)
        self.assertNotIn("parameter-matched control", text)

    def test_msfpm_plain_isolates_fft_magnitude(self):
        text = read_repo_file("models/msfpm_lite.py")
        self.assertIn("isolates the FFT/magnitude", text)


class TestQuotedParameterDeltas(unittest.TestCase):
    """Pin the parameter claims the docstrings quote (read from constructors)."""

    @staticmethod
    def n(model):
        return sum(p.numel() for p in model.parameters())

    def test_dsea_plain_is_parameter_identical(self):
        from models.dsea_fusion import DSEAFusion

        self.assertEqual(
            self.n(DSEAFusion(16, "corrected")), self.n(DSEAFusion(16, "plain"))
        )

    def test_spectral_gate_variants_share_parameter_count(self):
        from models.spectral_gate import SpectralGate

        fft = self.n(SpectralGate(32, "fft"))
        self.assertEqual(self.n(SpectralGate(32, "gap")), fft)
        self.assertEqual(self.n(SpectralGate(32, "phase")), fft)

    def test_msfpm_lite_variants_share_parameter_count(self):
        from models.msfpm_lite import MSFPMLite

        fft = self.n(MSFPMLite(32, "fft"))
        self.assertEqual(fft, 21105)
        self.assertEqual(self.n(MSFPMLite(32, "plain")), fft)


if __name__ == "__main__":
    unittest.main()
