"""Cross-branch combined-stack plumbing tests (ticket 34).

The combined model keeps all seven opt-in modules composable:

    FDPR: cross_gate_fusion, sarf_fusion, proto_gate, dwt_fusion
    FSE:  spectral_gate, msfpm_lite, dsea_fusion

Two pairs are mutually exclusive because they claim the same seam:

    cross_gate_fusion <-> sarf_fusion   (U1->U2 half-scale bridge)
    spectral_gate     <-> msfpm_lite    (U2 encoder bottleneck)

Every flag is default-off.  With everything off the state dict and forward
outputs must be identical to the compound reference.  The D024 budget
validator is exercised through the real construction path, both for the
largest constructible five-module stack and for the seven-module arithmetic
union (a non-constructible worst case kept as a budget guardrail).
"""

import json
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
    validate_msfpm_lite,
    validate_param_budget,
    validate_sarf_fusion,
    validate_spectral_gate,
    validate_cross_gate_fusion,
    wnet,
)

REFERENCE_CHECKPOINT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'lwnet', 'experiments',
    'final_t4_src_ss_raffeSmooth_scalar_sal_bce_d025_bnd001_c20x50_ck20_seed0',
    'model_checkpoint.pth')

# All seven flags at once.  This is a configuration-serialization worst case,
# not a constructible model: each seam pair below is mutually exclusive.
ALL_SEVEN_FLAGS = {
    'cross_gate_fusion': 'corrected',
    'sarf_fusion': 'corrected',
    'proto_gate': 'corrected',
    'dwt_fusion': 'dwt',
    'spectral_gate': 'fft',
    'msfpm_lite': 'fft',
    'dsea_fusion': 'corrected',
}

# Largest constructible stack: msfpm_lite supersedes the 301-parameter
# spectral gate at the bottleneck and sarf_fusion supersedes the
# 4,945-parameter cross-gate at the half-scale bridge, so the maximal
# five-module stack enables sarf + proto + dwt + msfpm + dsea.
ALL_ON = {
    'sarf_fusion': 'corrected',
    'proto_gate': 'corrected',
    'dwt_fusion': 'dwt',
    'msfpm_lite': 'fft',
    'dsea_fusion': 'corrected',
}

FIVE_MODULE_STACK = {
    'cross_gate_fusion': 'corrected',
    'proto_gate': 'corrected',
    'dwt_fusion': 'dwt',
    'spectral_gate': 'fft',
    'dsea_fusion': 'corrected',
}

ALL_OFF = {
    'cross_gate_fusion': 'none',
    'sarf_fusion': 'none',
    'proto_gate': 'none',
    'dwt_fusion': 'none',
    'spectral_gate': 'none',
    'msfpm_lite': 'none',
    'dsea_fusion': 'none',
}

COMPOUND = {'cross_stage_bridge': 'scalar', 'structural_saliency': True}

MSFPM_LITE_PARAMS = 21105
SARF_FUSION_PARAMS = 10337
MAXIMAL_STACK_TOTAL = 144171
SEVEN_MODULE_UNION_TOTAL = 149417


def _num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _make_input(size=64, batch=2):
    return torch.randn(batch, 3, size, size)


def _make_output(model, x):
    model = set_eval_mode(model).eval()
    with torch.no_grad():
        return model(x)


class AllOffParityTests(unittest.TestCase):
    @unittest.skipUnless(os.path.isfile(REFERENCE_CHECKPOINT),
                         'reference checkpoint not present on this machine')
    def test_frozen_reference_checkpoint_strict_load_and_forward(self):
        checkpoint = torch.load(REFERENCE_CHECKPOINT, map_location='cpu',
                                weights_only=True)['model_state_dict']
        self.assertEqual(len(checkpoint), 302)
        outputs = []
        torch.manual_seed(142)
        x = _make_input(size=32, batch=1)
        for seed in (0, 1):
            torch.manual_seed(seed)
            model = get_arch('wnet', **COMPOUND, **ALL_OFF)
            model.load_state_dict(checkpoint, strict=True)
            self.assertEqual(_num_params(model), 83519)
            self.assertEqual(list(model.state_dict()), list(checkpoint))
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, checkpoint[key]), key)
            outputs.append(_make_output(model, x))
        self.assertEqual(tuple(outputs[0].shape), (1, 1, 32, 32))
        self.assertTrue(torch.isfinite(outputs[0]).all())
        self.assertTrue(torch.equal(outputs[0], outputs[1]))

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
                             or 'msfpm' in key or 'sarf' in key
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


class AllOnForwardTests(unittest.TestCase):
    def test_premerge_five_module_stack_forward(self):
        torch.manual_seed(0)
        model = get_arch('wnet', **COMPOUND, **FIVE_MODULE_STACK)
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

    def test_premerge_five_module_stack_identity_and_optimizer(self):
        torch.manual_seed(0)
        reference = get_arch('wnet', **COMPOUND)
        torch.manual_seed(0)
        combined = get_arch('wnet', **COMPOUND, **FIVE_MODULE_STACK)
        combined.load_state_dict(reference.state_dict(), strict=False)
        x = _make_input()

        reference.eval()
        combined.eval()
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

        optimizer = torch.optim.Adam(combined.parameters(), lr=0.01)
        loss = on_x1.pow(2).mean() + on_x2.pow(2).mean() + on_sal.pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(on_x1).all())
        for name, param in combined.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), name)
        for module in (combined.dwt_fusion_module, combined.spectral_gate,
                       combined.fusion_modules['half'], combined.dsea_fusion):
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0
                    for p in module.parameters()), type(module).__name__)
        for name, module in combined.proto_gate_modules.items():
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0
                    for p in module.parameters()), name)

    def test_maximal_stack_forward_is_finite_and_correctly_shaped(self):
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

    def test_maximal_stack_initializes_as_identity(self):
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

        for module in (model.dwt_fusion_module, model.msfpm_lite,
                       model.sarf_fusion_modules['half'], model.dsea_fusion):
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
    def test_premerge_mixed_control_stack_round_trip(self):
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
        for key in FIVE_MODULE_STACK:
            self.assertEqual(options[key], cfg[key])
        restored_cfg = json.loads(json.dumps(cfg))
        model = get_arch_from_config(restored_cfg, in_c=3, n_classes=1, device='cpu')
        fresh = get_arch_from_config(restored_cfg, in_c=3, n_classes=1, device='cpu')
        fresh.load_state_dict(model.state_dict(), strict=True)
        x = _make_input()
        output = _make_output(model, x)
        self.assertEqual(tuple(output.shape), (2, 1, 64, 64))
        self.assertTrue(torch.isfinite(output).all())
        fresh_output = _make_output(fresh, x)
        self.assertTrue(torch.isfinite(fresh_output).all())
        self.assertTrue(torch.equal(output, fresh_output))

    def test_all_seven_flags_round_trip_through_options(self):
        cfg = {
            'model_name': 'wnet',
            'u2_arch': 'unet',
            'cross_stage_bridge': 'scalar',
            'cross_stage_bridge_scales': ['half', 'full'],
            'cross_stage_bridge_init': 0.0,
            'structural_saliency': True,
        }
        cfg.update(ALL_SEVEN_FLAGS)

        options = get_arch_options(cfg)
        for key, value in ALL_SEVEN_FLAGS.items():
            self.assertEqual(options[key], value, key)

        restored = json.loads(json.dumps(cfg))
        self.assertEqual(get_arch_options(restored), options)

        # The union is not constructible: the two seam pairs are exclusive.
        with self.assertRaises(ValueError):
            get_arch_from_config(cfg, in_c=3, n_classes=1, device='cpu')

    def test_each_seam_choice_round_trips_end_to_end(self):
        configs = [
            {'cross_gate_fusion': 'corrected', 'spectral_gate': 'fft'},
            {'sarf_fusion': 'corrected', 'msfpm_lite': 'fft'},
        ]
        for seam_options in configs:
            cfg = {
                'model_name': 'wnet',
                'u2_arch': 'unet',
                'cross_stage_bridge': 'scalar',
                'cross_stage_bridge_scales': ['half', 'full'],
                'cross_stage_bridge_init': 0.0,
                'structural_saliency': True,
            }
            cfg.update(seam_options)
            options = get_arch_options(cfg)
            for key, value in seam_options.items():
                self.assertEqual(options[key], value, key)

            model = get_arch_from_config(cfg, in_c=3, n_classes=1, device='cpu')
            self.assertEqual(tuple(model(_make_input()).shape), (2, 1, 64, 64))

            fresh = get_arch_from_config(cfg, in_c=3, n_classes=1, device='cpu')
            fresh.load_state_dict(model.state_dict(), strict=True)
            fresh.eval()
            with torch.no_grad():
                self.assertTrue(torch.isfinite(fresh(_make_input())).all())

    def test_defaults_stay_off(self):
        options = get_arch_options({})
        for key in ALL_OFF:
            self.assertEqual(options[key], 'none', key)


class ExclusionTests(unittest.TestCase):
    def test_direct_wnet_rejects_unsupported_msfpm(self):
        with self.assertRaisesRegex(ValueError, 'full-resolution'):
            wnet(fr_lite=True, msfpm_lite='fft')
        with self.assertRaisesRegex(ValueError, 'full-resolution'):
            wnet(u2_arch='fr_multi', msfpm_lite='fft')
        with self.assertRaisesRegex(ValueError, '32-channel'):
            wnet(layers=(8, 16, 32, 64), msfpm_lite='fft')
        with self.assertRaisesRegex(ValueError, 'both target the U2 bottleneck'):
            wnet(spectral_gate='fft', msfpm_lite='fft')
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            wnet(cross_gate_fusion='corrected', sarf_fusion='corrected')

    def test_msfpm_lite_and_spectral_gate_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, 'both target the U2 bottleneck'):
            get_arch('wnet', spectral_gate='fft', msfpm_lite='fft')
        with self.assertRaisesRegex(ValueError, 'both target the U2 bottleneck'):
            get_arch('wnet', spectral_gate='gap', msfpm_lite='plain')
        with self.assertRaisesRegex(ValueError, 'both target the U2 bottleneck'):
            validate_msfpm_lite('fft', 'wnet', spectral_gate='fft')
        self.assertEqual(
            validate_spectral_gate('fft', 'wnet', u2_arch='unet'), 'fft')
        self.assertEqual(validate_msfpm_lite('fft', 'wnet'), 'fft')

    def test_sarf_fusion_and_cross_gate_fusion_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            get_arch('wnet', cross_gate_fusion='corrected',
                     sarf_fusion='corrected')
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            get_arch('wnet', cross_gate_fusion='plain', sarf_fusion='plain')
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            validate_sarf_fusion('corrected', 'corrected', 'wnet', 'unet')
        self.assertEqual(
            validate_cross_gate_fusion('corrected', 'wnet', 'unet'),
            'corrected')
        self.assertEqual(
            validate_sarf_fusion('corrected', 'none', 'wnet', 'unet'),
            'corrected')


class BudgetValidatorTests(unittest.TestCase):
    def test_actual_counts_and_scope(self):
        plain = get_arch('wnet')
        self.assertEqual(plain.parameter_budget()['total'], 68482)
        self.assertEqual(plain.parameter_budget()['total'], _num_params(plain))
        self.assertEqual(validate_param_budget(plain, max_total=68482)['total'], 68482)
        with self.assertRaisesRegex(ValueError, '68482 > 68481'):
            validate_param_budget(plain, max_total=68481)

        for name, options, exclusion in (
                ('wnet', {'u2_arch': 'fr_multi'}, 'FR-U2'),
                ('big_wnet', {}, 'big_wnet')):
            with self.subTest(name=name, options=options):
                model = get_arch(name, **options)
                report = validate_param_budget(model)
                self.assertEqual(report['total'], _num_params(model))
                self.assertGreater(report['total'], MAX_TOTAL_PARAMS)
                if exclusion == 'FR-U2':
                    self.assertEqual(report['total'], 312354)
                line = format_param_budget(report)
                self.assertIn('excluded', line)
                self.assertIn(exclusion, line)
                self.assertIn('total={}'.format(_num_params(model)), line)

    def test_actual_unreported_backbone_parameters_enforce_cap(self):
        with self.assertRaisesRegex(ValueError, 'D024 parameter budget exceeded'):
            get_arch('wnet', in_c=1024)

    def test_reference_and_maximal_stack_budget(self):
        reference = get_arch('wnet', **COMPOUND)
        self.assertEqual(_num_params(reference), REFERENCE_COMPOUND_PARAMS)

        combined = get_arch('wnet', **COMPOUND, **ALL_ON)
        report = combined.parameter_budget()
        self.assertEqual(report['reference'], REFERENCE_COMPOUND_PARAMS)
        self.assertEqual(report['total'], _num_params(combined))
        self.assertEqual(report['total'], MAXIMAL_STACK_TOTAL)
        self.assertLessEqual(report['total'], MAX_TOTAL_PARAMS)
        self.assertEqual(report['deltas']['msfpm_lite'], MSFPM_LITE_PARAMS)
        self.assertEqual(report['deltas']['sarf_fusion'], SARF_FUSION_PARAMS)

        line = format_param_budget(report)
        self.assertIn('total={}'.format(MAXIMAL_STACK_TOTAL), line)
        self.assertIn('max_total=150000', line)
        self.assertIn('msfpm_lite=21105', line)
        self.assertIn('sarf_fusion=10337', line)

    def test_premerge_five_module_budget(self):
        model = get_arch('wnet', **COMPOUND, **FIVE_MODULE_STACK)
        report = validate_param_budget(model)
        self.assertEqual(report['reference'], REFERENCE_COMPOUND_PARAMS)
        self.assertEqual(report['total'], _num_params(model))
        self.assertEqual(report['total'], 117975)
        self.assertLessEqual(report['total'], MAX_TOTAL_PARAMS)
        line = format_param_budget(report)
        self.assertIn('total=117975', line)
        self.assertIn('max_total=150000', line)
        self.assertIn('dsea_fusion=21985', line)

    def test_validator_accepts_the_maximal_real_stack(self):
        combined = get_arch('wnet', **COMPOUND, **ALL_ON)
        report = validate_param_budget(combined)
        self.assertEqual(report['total'], MAXIMAL_STACK_TOTAL)

    def test_seven_module_union_budget_line(self):
        # Deltas are measured from real constructions; the union line is the
        # D024 arithmetic worst case even though the two seam pairs cannot be
        # enabled together.
        five = get_arch('wnet', **COMPOUND,
                        cross_gate_fusion='corrected',
                        proto_gate='corrected',
                        dwt_fusion='dwt',
                        spectral_gate='fft',
                        dsea_fusion='corrected')
        deltas = dict(five.opt_in_param_deltas())
        deltas['msfpm_lite'] = get_arch(
            'wnet', **COMPOUND,
            msfpm_lite='fft').opt_in_param_deltas()['msfpm_lite']
        deltas['sarf_fusion'] = get_arch(
            'wnet', **COMPOUND,
            sarf_fusion='corrected').opt_in_param_deltas()['sarf_fusion']

        delta_total = sum(deltas.values())
        report = {
            'reference': REFERENCE_COMPOUND_PARAMS,
            'deltas': deltas,
            'delta_total': delta_total,
            'total': REFERENCE_COMPOUND_PARAMS + delta_total,
            'max_total': MAX_TOTAL_PARAMS,
            'trainable': REFERENCE_COMPOUND_PARAMS + delta_total,
        }
        line = format_param_budget(report)
        print('\nmaximal seven-module stack (arithmetic union, not '
              'constructible due to seam exclusions):')
        print('  ' + line)
        self.assertEqual(report['total'], SEVEN_MODULE_UNION_TOTAL)
        self.assertLessEqual(report['total'], MAX_TOTAL_PARAMS)
        self.assertIn('total=149417', line)
        self.assertIn('max_total=150000', line)

    def test_validator_rejects_an_over_budget_combination(self):
        # No shipped constructible combination exceeds the cap (the maximal
        # five-module stack is 144,171).  This probe replaces the DWT builder
        # with an oversized but shape-preserving module so the validator is
        # exercised through the real get_arch construction path with a total
        # strictly above 150,000.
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
            ('all-five (pre-merge)', {'cross_gate_fusion': 'corrected',
                                      'proto_gate': 'corrected',
                                      'dwt_fusion': 'dwt',
                                      'spectral_gate': 'fft',
                                      'dsea_fusion': 'corrected'}),
            ('maximal five-module', dict(ALL_ON)),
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
        self.assertEqual(seen['all-five (pre-merge)'], 117975)
        self.assertEqual(seen['maximal five-module'], MAXIMAL_STACK_TOTAL)


class _OversizedDWTProbe(nn.Module):
    """Shape-preserving stand-in far above the real DWT module's 6,881 params."""

    def __init__(self, channels):
        super(_OversizedDWTProbe, self).__init__()
        self.expand = nn.Conv2d(channels, 128, kernel_size=3, padding=1)
        self.reduce = nn.Conv2d(128, channels, kernel_size=3, padding=1)

    def forward(self, x):
        return self.reduce(self.expand(x))


class CompatibilityRegressionTests(unittest.TestCase):
    def test_previous_positional_factory_and_constructor_calls(self):
        options = {
            'cross_stage_bridge': 'scalar', 'structural_saliency': True,
            'cross_gate_fusion': 'corrected', 'proto_gate': 'se',
            'dwt_fusion': 'plain', 'spectral_gate': 'gap', 'dsea_fusion': 'plain',
        }
        torch.manual_seed(17)
        positional = get_arch('wnet', 3, 1, 'scalar', 'all', 0.0, True,
                              'unet', 8, (1, 2, 4, 2, 1), False,
                              'corrected', 'se', 'plain', 'gap', 'plain')
        torch.manual_seed(17)
        keyword = get_arch('wnet', **options)
        self.assertEqual(list(positional.state_dict()), list(keyword.state_dict()))
        for key, value in keyword.state_dict().items():
            self.assertTrue(torch.equal(positional.state_dict()[key], value), key)

        torch.manual_seed(17)
        positional = wnet(1, 3, (8, 16, 32), True, True, 'train',
                          'scalar', 'all', 0.0, True, 'unet', 8,
                          (1, 2, 4, 2, 1), False, 'corrected', 'se',
                          'plain', 'gap', 'plain')
        torch.manual_seed(17)
        keyword = wnet(**options)
        self.assertEqual(list(positional.state_dict()), list(keyword.state_dict()))
        for key, value in keyword.state_dict().items():
            self.assertTrue(torch.equal(positional.state_dict()[key], value), key)

    def test_optional_modules_do_not_change_each_others_initial_state(self):
        pairs = (
            ({'dwt_fusion': 'dwt'}, {'dwt_fusion': 'dwt', 'sarf_fusion': 'corrected'}),
            ({'dwt_fusion': 'dwt'}, {'dwt_fusion': 'dwt', 'proto_gate': 'corrected'}),
            ({'sarf_fusion': 'corrected'},
             {'sarf_fusion': 'corrected', 'proto_gate': 'corrected'}),
            ({'cross_gate_fusion': 'corrected', 'proto_gate': 'corrected'},
             dict(FIVE_MODULE_STACK)),
            ({'dwt_fusion': 'dwt', 'msfpm_lite': 'fft'}, dict(ALL_ON)),
        )
        for before, after in pairs:
            with self.subTest(before=before, after=after):
                torch.manual_seed(23)
                original = get_arch('wnet', **COMPOUND, **before)
                original_rng = torch.rand(16)
                torch.manual_seed(23)
                expanded = get_arch('wnet', **COMPOUND, **after)
                expanded_rng = torch.rand(16)
                actual = expanded.state_dict()
                for key, value in original.state_dict().items():
                    self.assertTrue(torch.equal(value, actual[key]), key)
                self.assertTrue(torch.equal(original_rng, expanded_rng))


if __name__ == '__main__':
    unittest.main()
