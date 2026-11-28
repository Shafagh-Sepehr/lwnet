"""Cross-branch combined-stack plumbing tests (ticket 34).

The combined model must keep all five opt-in modules composable:

    FDPR: cross_gate_fusion, proto_gate, dwt_fusion
    FSE:  spectral_gate, dsea_fusion

Every flag is default-off.  With everything off the state dict and forward
outputs must be identical to the compound reference.  The D024 budget
validator is exercised through the real construction path.
"""

import os
import sys
import unittest
from unittest import mock

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.get_model import (
    MAX_TOTAL_PARAMS,
    REFERENCE_COMPOUND_PARAMS,
    format_param_budget,
    get_arch,
    get_arch_from_config,
    get_arch_options,
    set_eval_mode,
    validate_param_budget,
)


ALL_ON = {
    'cross_gate_fusion': 'corrected',
    'proto_gate': 'corrected',
    'dwt_fusion': 'dwt',
    'spectral_gate': 'fft',
    'dsea_fusion': 'corrected',
}

ALL_OFF = {
    'cross_gate_fusion': 'none',
    'proto_gate': 'none',
    'dwt_fusion': 'none',
    'spectral_gate': 'none',
    'dsea_fusion': 'none',
}

COMPOUND = {'cross_stage_bridge': 'scalar', 'structural_saliency': True}


def _num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _make_input(size=64, batch=2):
    return torch.randn(batch, 3, size, size)


class AllOffParityTests(unittest.TestCase):
    def test_state_dict_is_identical_to_reference(self):
        torch.manual_seed(0)
        reference = get_arch('wnet', **COMPOUND)
        torch.manual_seed(0)
        combined_off = get_arch('wnet', **COMPOUND, **ALL_OFF)

        expected = reference.state_dict()
        actual = combined_off.state_dict()
        self.assertEqual(list(expected.keys()), list(actual.keys()))
        for key in expected:
            self.assertTrue(torch.equal(expected[key], actual[key]), key)
        self.assertFalse(any('fusion' in key or 'spectral_gate' in key
                             for key in expected))

    def test_eval_and_train_forward_are_identical_to_reference(self):
        torch.manual_seed(0)
        reference = get_arch('wnet', **COMPOUND)
        torch.manual_seed(0)
        combined_off = get_arch('wnet', **COMPOUND, **ALL_OFF)
        x = _make_input()

        set_eval_mode(reference).eval()
        set_eval_mode(combined_off).eval()
        with torch.no_grad():
            ref_out = reference(x)
            off_out = combined_off(x)
        self.assertTrue(torch.equal(ref_out, off_out))

        reference.mode = 'train'
        combined_off.mode = 'train'
        reference.train()
        combined_off.train()
        ref_x1, ref_x2, ref_sal = reference(x)
        off_x1, off_x2, off_sal = combined_off(x)
        self.assertTrue(torch.equal(ref_x1, off_x1))
        self.assertTrue(torch.equal(ref_x2, off_x2))
        self.assertTrue(torch.equal(ref_sal, off_sal))

    def test_explicit_off_matches_default_construction(self):
        torch.manual_seed(0)
        default = get_arch('wnet', **COMPOUND)
        torch.manual_seed(0)
        explicit_off = get_arch('wnet', **COMPOUND, **ALL_OFF)
        x = _make_input()
        self.assertTrue(torch.equal(_make_output(default, x),
                                    _make_output(explicit_off, x)))


def _make_output(model, x):
    model = set_eval_mode(model).eval()
    with torch.no_grad():
        return model(x)


class AllOnForwardTests(unittest.TestCase):
    def test_all_flags_on_forward_is_finite_and_correctly_shaped(self):
        torch.manual_seed(0)
        model = get_arch('wnet', **COMPOUND, **ALL_ON)
        output = _make_output(model, _make_input())
        self.assertEqual(tuple(output.shape), (2, 1, 64, 64))
        self.assertTrue(torch.isfinite(output).all())

        model.mode = 'train'
        model.train()
        x1, x2, saliency = model(_make_input())
        self.assertEqual(tuple(x1.shape), (2, 1, 64, 64))
        self.assertEqual(tuple(x2.shape), (2, 1, 64, 64))
        self.assertEqual(tuple(saliency.shape), (2, 3, 64, 64))
        self.assertTrue(torch.isfinite(x1).all())
        self.assertTrue(torch.isfinite(x2).all())
        self.assertTrue(torch.isfinite(saliency).all())

    def test_all_flags_on_initializes_as_identity(self):
        torch.manual_seed(0)
        reference = get_arch('wnet', **COMPOUND).eval()
        torch.manual_seed(0)
        combined = get_arch('wnet', **COMPOUND, **ALL_ON).eval()
        combined.load_state_dict(reference.state_dict(), strict=False)
        x = _make_input()

        with torch.no_grad():
            ref_x1, ref_x2 = reference(x)
            on_x1, on_x2 = combined(x)
        self.assertTrue(torch.equal(ref_x1, on_x1))
        self.assertTrue(torch.equal(ref_x2, on_x2))

        reference.train()
        combined.train()
        ref_x1, ref_x2, ref_sal = reference(x)
        on_x1, on_x2, on_sal = combined(x)
        self.assertTrue(torch.equal(ref_x1, on_x1))
        self.assertTrue(torch.equal(ref_x2, on_x2))
        self.assertTrue(torch.equal(ref_sal, on_sal))

    def test_one_step_cpu_smoke_with_finite_gradients(self):
        torch.manual_seed(0)
        model = get_arch('wnet', **COMPOUND, **ALL_ON)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        x1, x2, saliency = model(_make_input())
        loss = x1.pow(2).mean() + x2.pow(2).mean() + saliency.pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(x1).all())
        for name, param in model.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), name)

        for module in (model.dwt_fusion_module, model.spectral_gate,
                       model.fusion_modules['half'], model.dsea_fusion):
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0
                    for p in module.parameters()),
                type(module).__name__)
        for module in model.proto_gate_modules.items():
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0
                    for p in module[1].parameters()),
                module[0])


class ConfigRoundTripTests(unittest.TestCase):
    def test_mixed_flags_round_trip(self):
        cfg = {
            'model_name': 'wnet',
            'u2_arch': 'unet',
            'cross_stage_bridge': 'scalar',
            'cross_stage_bridge_scales': ['half', 'full'],
            'cross_stage_bridge_init': 0.0,
            'structural_saliency': True,
            'cross_gate_fusion': 'plain',
            'proto_gate': 'se',
            'dwt_fusion': 'plain',
            'spectral_gate': 'gap',
            'dsea_fusion': 'plain',
        }
        options = get_arch_options(cfg)
        for key in ('cross_gate_fusion', 'proto_gate', 'dwt_fusion',
                    'spectral_gate', 'dsea_fusion'):
            self.assertEqual(options[key], cfg[key])

        model = get_arch_from_config(cfg, in_c=3, n_classes=1, device='cpu')
        self.assertEqual(tuple(model(_make_input()).shape), (2, 1, 64, 64))

        fresh = get_arch_from_config(cfg, in_c=3, n_classes=1, device='cpu')
        fresh.load_state_dict(model.state_dict(), strict=True)
        fresh.eval()
        with torch.no_grad():
            self.assertTrue(torch.isfinite(
                fresh(_make_input())).all())

    def test_defaults_stay_off(self):
        options = get_arch_options({})
        for key in ('cross_gate_fusion', 'proto_gate', 'dwt_fusion',
                    'spectral_gate', 'dsea_fusion'):
            self.assertEqual(options[key], 'none', key)


class BudgetValidatorTests(unittest.TestCase):
    def test_reference_and_all_on_budget(self):
        reference = get_arch('wnet', **COMPOUND)
        self.assertEqual(_num_params(reference), REFERENCE_COMPOUND_PARAMS)

        combined = get_arch('wnet', **COMPOUND, **ALL_ON)
        report = combined.parameter_budget()
        self.assertEqual(report['reference'], REFERENCE_COMPOUND_PARAMS)
        self.assertEqual(report['total'], _num_params(combined))
        self.assertLessEqual(report['total'], MAX_TOTAL_PARAMS)
        self.assertEqual(report['total'], 117975)

        line = format_param_budget(report)
        self.assertIn('total=117975', line)
        self.assertIn('max_total=150000', line)
        self.assertIn('dsea_fusion=21985', line)

    def test_validator_accepts_the_maximal_real_stack(self):
        combined = get_arch('wnet', **COMPOUND, **ALL_ON)
        report = validate_param_budget(combined)
        self.assertEqual(report['total'], 117975)

    def test_validator_rejects_an_over_budget_combination(self):
        # No shipped combination of the five real modules exceeds the cap
        # (the maximal real stack is 117,975).  This probe replaces the DWT
        # builder with an oversized but shape-preserving module so the
        # validator is exercised through the real get_arch construction path
        # with a total strictly above 150,000.
        def oversized_builder(variant, channels):
            return _OversizedDWTProbe(channels)

        with mock.patch('models.get_model.build_dwt_fusion',
                        new=oversized_builder):
            with self.assertRaisesRegex(
                    ValueError, 'D024 parameter budget exceeded'):
                get_arch('wnet', **COMPOUND, **ALL_ON)

    def test_planned_stack_param_report(self):
        rows = [
            ('dwt+spectral(phase)', {'dwt_fusion': 'dwt',
                                     'spectral_gate': 'phase'}),
            ('dwt+spectral(fft)', {'dwt_fusion': 'dwt',
                                   'spectral_gate': 'fft'}),
            ('dwt+dsea', {'dwt_fusion': 'dwt',
                          'dsea_fusion': 'corrected'}),
            ('dwt+spectral(fft)+dsea', {'dwt_fusion': 'dwt',
                                        'spectral_gate': 'fft',
                                        'dsea_fusion': 'corrected'}),
        ]
        seen = {}
        print('\ncombined-stack parameter report (reference=83519, cap=150000)')
        for name, options in rows:
            model = get_arch('wnet', **COMPOUND, **options)
            total = _num_params(model)
            seen[name] = total
            print('  {:<24} total={:<7} delta={:<6} headroom={}'.format(
                name, total, total - REFERENCE_COMPOUND_PARAMS,
                MAX_TOTAL_PARAMS - total))
            self.assertLessEqual(total, MAX_TOTAL_PARAMS, name)

        self.assertEqual(seen['dwt+spectral(phase)'], 90701)
        self.assertEqual(seen['dwt+spectral(fft)'], 90701)
        self.assertEqual(seen['dwt+dsea'], 112385)
        self.assertEqual(seen['dwt+spectral(fft)+dsea'], 112686)


class _OversizedDWTProbe(nn.Module):
    """Shape-preserving stand-in far above the real DWT module's 6,881 params."""

    def __init__(self, channels):
        super(_OversizedDWTProbe, self).__init__()
        self.expand = nn.Conv2d(channels, 128, kernel_size=3, padding=1)
        self.reduce = nn.Conv2d(128, channels, kernel_size=3, padding=1)

    def forward(self, x):
        return self.reduce(self.expand(x))


if __name__ == '__main__':
    unittest.main()
