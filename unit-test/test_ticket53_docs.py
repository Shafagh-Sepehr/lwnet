"""Ticket 53 fixes 3, 6, 7: documentation corrections (no behavior change).

Fix 3: the ``dseaplain`` docstring claim "contains no learned gating" is
false -- the plain variant keeps the spectral branch including its sigmoid
gate and removes only the cross gates.

Fix 6: the validation-checkpointing code must document that validation
selection uses unmasked validation metrics while final scoring uses the
masked protocol, that the asymmetry is intended and frozen for comparability
with all recorded runs (decision D033), and that a masked-validation variant
may only enter as a separately labeled protocol experiment.

Fix 7: "matched control" wording in the control implementations is replaced
by the precise contrast each control actually supports.

Run: python -m pytest unit-test/test_ticket53_docs.py -q
"""

import inspect
import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import models.cross_gate_fusion as cross_gate_fusion  # noqa: E402
import models.dsea_fusion as dsea_fusion  # noqa: E402
import models.dwt_fusion as dwt_fusion  # noqa: E402
import models.proto_gate as proto_gate  # noqa: E402
import models.sarf_fusion as sarf_fusion  # noqa: E402
import models.spectral_gate as spectral_gate  # noqa: E402
import train_cyclical  # noqa: E402


def _source(module):
    return inspect.getsource(module)


class DseaPlainDocstringTests(unittest.TestCase):
    def test_plain_variant_contrast_is_stated_correctly(self):
        src = _source(dsea_fusion)
        self.assertNotIn('containing no learned gating', src)
        self.assertIn('no learned cross gating', src)
        self.assertIn('retains the spectral branch', src)
        self.assertIn('sigmoid gate', src)


class CrossGateControlDocstringTests(unittest.TestCase):
    def test_plain_control_states_the_real_contrast(self):
        src = _source(cross_gate_fusion)
        self.assertNotIn('Matched-budget plain control', src)
        self.assertNotIn('capacity-matched', src)
        self.assertIn('isolates', src)
        self.assertIn('320', src)
        self.assertIn('cross-gating', src)


class SarfControlDocstringTests(unittest.TestCase):
    def test_plain_control_states_the_real_contrast(self):
        src = _source(sarf_fusion)
        self.assertNotIn('Matched-budget plain control', src)
        self.assertIn('purely linear', src)
        self.assertIn('edge path', src)
        self.assertIn('10,337', src)


class DwtControlDocstringTests(unittest.TestCase):
    def test_haarctrl_states_the_real_contrast(self):
        src = _source(dwt_fusion)
        self.assertIn('shares the Haar split', src)
        self.assertIn('isolates', src)
        self.assertIn('not the Haar decomposition', src)


class ProtoGateControlDocstringTests(unittest.TestCase):
    def test_se_and_plain_state_the_real_contrasts(self):
        src = _source(proto_gate)
        self.assertIn('amplification-only', src.lower())
        self.assertIn('[1, 2)', src)
        self.assertIn('multiplicative', src)
        self.assertIn('additive', src)
        self.assertIn('receptive field', src)


class SpectralGapControlDocstringTests(unittest.TestCase):
    def test_gap_states_the_real_contrast(self):
        src = _source(spectral_gate)
        self.assertIn('does not isolate the Fourier transform alone', src)
        self.assertIn('BatchNorm', src)
        self.assertIn('granularity', src)


class ValidationSelectionPolicyTests(unittest.TestCase):
    def test_frozen_masked_unmasked_asymmetry_is_documented(self):
        src = inspect.getsource(train_cyclical.train_model)
        self.assertIn('D033', src)
        self.assertIn('unmasked', src)
        self.assertIn('masked protocol', src)
        self.assertIn('separately labeled protocol experiment', src)


if __name__ == '__main__':
    unittest.main()
