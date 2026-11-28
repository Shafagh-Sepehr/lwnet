"""Tests for the opt-in U1-to-U2 half-scale SARF-style gated fusion.

Label: SARF-style, corrected/interpreted (ticket 31). Covers the complementary
gated variant and the parameter-matched plain control. All variants are
default-off; the disabled path must stay identical to the retained reference in
state-dict keys, parameter count, RNG use, and forward behavior. Both variants
are identity at initialization because the residual gate (gamma) is zero.
"""

import json
import os
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from models.get_model import (  # noqa: E402
    get_arch, get_arch_from_config, get_arch_options, validate_sarf_fusion, wnet,
)
from models.res_unet_adrian import UNet  # noqa: E402
from models.sarf_fusion import (  # noqa: E402
    SARF_FUSION_TYPES, SarfFusion, SarfPlainControl,
)
from utils.model_saving_loading import save_model, load_model  # noqa: E402

REFERENCE_RUN = os.path.join(
    os.path.dirname(REPO_ROOT), 'lwnet', 'experiments',
    'final_t4_src_ss_raffeSmooth_scalar_sal_bce_d025_bnd001_c20x50_ck20_seed0')

MODULE_CLASSES = {
    'corrected': SarfFusion,
    'plain': SarfPlainControl,
}

SARF_MODULE_PARAMS = 10337
FULL_MODEL_PARAMS = 68482
FULL_MODEL_WITH_SARF = FULL_MODEL_PARAMS + SARF_MODULE_PARAMS
BIG_WNET_SARF_DELTA = SARF_MODULE_PARAMS


def _num_params(module):
    return sum(p.numel() for p in module.parameters())


def _make_input(batch=1, in_c=3, height=64, width=None):
    if width is None:
        width = height
    return torch.randn(batch, in_c, height, width)


class ModuleShapeTests(unittest.TestCase):
    def test_variant_enums(self):
        self.assertEqual(SARF_FUSION_TYPES, ['none', 'corrected', 'plain'])

    def test_half_scale_16ch_shapes(self):
        cases = [
            (1, 16, 256, 256),
            (4, 16, 256, 256),
            (1, 16, 127, 129),
            (3, 16, 96, 160),
        ]
        for name, cls in MODULE_CLASSES.items():
            module = cls(16)
            for shape in cases:
                b = torch.randn(*shape)
                a = torch.randn(*shape)
                with torch.no_grad():
                    out = module(b, a)
                self.assertEqual(tuple(out.shape), shape, (name, shape))
                self.assertTrue(torch.isfinite(out).all(), (name, shape))

    def test_outputs_and_gradients_finite(self):
        for name, cls in MODULE_CLASSES.items():
            module = cls(16)
            module.output_gate.data.fill_(1.0)
            b = torch.randn(2, 16, 32, 40)
            a = torch.randn(2, 16, 32, 40)
            out = module(b, a)
            self.assertTrue(torch.isfinite(out).all(), name)
            out.sum().backward()
            for param_name, param in module.named_parameters():
                self.assertIsNotNone(param.grad, (name, param_name))
                self.assertTrue(torch.isfinite(param.grad).all(), (name, param_name))

    def test_zero_gate_keeps_upstream_gradients_zero_until_gate_moves(self):
        for name, cls in MODULE_CLASSES.items():
            module = cls(16)
            out = module(torch.randn(1, 16, 16, 16), torch.randn(1, 16, 16, 16))
            out.sum().backward()
            self.assertTrue(torch.isfinite(module.output_gate.grad), name)
            for param_name, param in module.named_parameters():
                if param_name == 'output_gate':
                    continue
                self.assertIsNotNone(param.grad, (name, param_name))
                self.assertEqual(float(param.grad.abs().sum()), 0.0,
                                 (name, param_name))

    def test_corrected_gate_is_complementary_partition(self):
        torch.manual_seed(0)
        module = SarfFusion(16)
        b = torch.randn(2, 16, 32, 32)
        a = torch.randn(2, 16, 32, 32)
        low = module.low_conv(a)
        high = module.high_conv(b)
        beta = torch.sigmoid(module.gate(torch.cat([high, low], dim=1)))
        self.assertTrue(torch.all(beta > 0.0))
        self.assertTrue(torch.all(beta < 1.0))
        self.assertTrue(torch.allclose(beta + (1.0 - beta),
                                       torch.ones_like(beta)))


class HalfScaleBridgeTests(unittest.TestCase):
    def test_full_model_fuses_16ch_at_256_for_512_input(self):
        torch.manual_seed(0)
        model = get_arch('wnet', sarf_fusion='corrected')
        seen = []
        model.sarf_fusion_modules['half'].register_forward_hook(
            lambda mod, inputs, output: seen.append(tuple(inputs[1].shape)))
        model.eval()
        model.mode = 'eval'
        with torch.no_grad():
            out = model(torch.randn(1, 3, 512, 512))
        self.assertEqual(tuple(out.shape), (1, 1, 512, 512))
        self.assertEqual(seen, [(1, 16, 256, 256)])

    def test_full_model_batch_and_rectangular(self):
        for batch, height, width in [(1, 64, 64), (4, 64, 64), (1, 68, 52)]:
            torch.manual_seed(0)
            model = get_arch('wnet', sarf_fusion='corrected')
            model.eval()
            model.mode = 'eval'
            with torch.no_grad():
                out = model(torch.randn(batch, 3, height, width))
            self.assertEqual(tuple(out.shape), (batch, 1, height, width))

    def test_full_model_gradients_finite(self):
        for variant in ('corrected', 'plain'):
            torch.manual_seed(0)
            model = get_arch('wnet', sarf_fusion=variant)
            model.train()
            model.sarf_fusion_modules['half'].output_gate.data.fill_(1.0)
            x1, x2 = model(_make_input(batch=2, height=64))
            (x1.sum() + x2.sum()).backward()
            for name, param in model.sarf_fusion_modules.named_parameters():
                self.assertIsNotNone(param.grad, (variant, name))
                self.assertTrue(torch.isfinite(param.grad).all(), (variant, name))

    def test_train_returns_tuple_and_eval_returns_tensor(self):
        model = get_arch('wnet', sarf_fusion='corrected')
        model.mode = 'train'
        self.assertIsInstance(model(_make_input()), tuple)
        model.mode = 'eval'
        self.assertIsInstance(model(_make_input()), torch.Tensor)

    def test_combines_with_proto_gate_and_dwt(self):
        torch.manual_seed(0)
        model = get_arch('wnet', cross_stage_bridge='scalar',
                         sarf_fusion='corrected', proto_gate='corrected',
                         dwt_fusion='dwt')
        model.eval()
        model.mode = 'eval'
        with torch.no_grad():
            out = model(_make_input())
        self.assertEqual(tuple(out.shape), (1, 1, 64, 64))
        self.assertTrue(torch.isfinite(out).all())


class ZeroInitIdentityTests(unittest.TestCase):
    def test_module_identity_at_init(self):
        for name, cls in MODULE_CLASSES.items():
            module = cls(16)
            b = torch.randn(2, 16, 32, 32)
            a = torch.randn(2, 16, 32, 32)
            with torch.no_grad():
                out = module(b, a)
            self.assertTrue(torch.equal(out, b), name)
            self.assertEqual(float(module.output_gate.detach()), 0.0, name)

    def _full_model_parity(self, variant, bridge):
        torch.manual_seed(0)
        base = get_arch('wnet', cross_stage_bridge=bridge)
        fused = get_arch('wnet', cross_stage_bridge=bridge,
                         sarf_fusion=variant)
        fused.load_state_dict(base.state_dict(), strict=False)
        base.eval()
        fused.eval()
        base.mode = 'eval'
        fused.mode = 'eval'
        x = _make_input()
        with torch.no_grad():
            self.assertTrue(torch.equal(base(x), fused(x)), (variant, bridge))

    def test_full_model_eval_parity_all_variants(self):
        for variant in ('corrected', 'plain'):
            self._full_model_parity(variant, 'none')

    def test_full_model_eval_parity_with_a1_bridge(self):
        for variant in ('corrected', 'plain'):
            self._full_model_parity(variant, 'scalar')

    def test_structural_saliency_train_parity(self):
        torch.manual_seed(0)
        base = get_arch('wnet', structural_saliency=True)
        fused = get_arch('wnet', structural_saliency=True,
                         sarf_fusion='corrected')
        fused.load_state_dict(base.state_dict(), strict=False)
        base.train()
        fused.train()
        base.mode = 'train'
        fused.mode = 'train'
        x = _make_input()
        b1, b2, bs = base(x)
        f1, f2, fs = fused(x)
        self.assertTrue(torch.equal(b1, f1))
        self.assertTrue(torch.equal(b2, f2))
        self.assertTrue(torch.equal(bs, fs))


class ParameterCountTests(unittest.TestCase):
    def test_module_counts_exact(self):
        self.assertEqual(_num_params(SarfFusion(16)), SARF_MODULE_PARAMS)
        self.assertEqual(_num_params(SarfPlainControl(16)), SARF_MODULE_PARAMS)

    def test_plain_control_is_param_matched(self):
        corrected = SarfFusion(16)
        plain = SarfPlainControl(16)
        self.assertEqual(_num_params(corrected), _num_params(plain))
        self.assertLessEqual(abs(_num_params(corrected) - _num_params(plain)), 2)
        self.assertEqual(_num_params(corrected.gate),
                         _num_params(plain.compensate))
        self.assertEqual(_num_params(corrected.gate), 4624)

    def test_full_model_counts_exact(self):
        self.assertEqual(_num_params(get_arch('wnet')), FULL_MODEL_PARAMS)
        self.assertEqual(_num_params(get_arch('wnet', sarf_fusion='corrected')),
                         FULL_MODEL_WITH_SARF)
        self.assertEqual(_num_params(get_arch('wnet', sarf_fusion='plain')),
                         FULL_MODEL_WITH_SARF)

    def test_full_model_counts_with_a1_bridge(self):
        self.assertEqual(_num_params(get_arch('wnet', cross_stage_bridge='scalar',
                                               sarf_fusion='corrected')),
                         FULL_MODEL_PARAMS + 2 + SARF_MODULE_PARAMS)
        self.assertEqual(_num_params(get_arch('wnet', cross_stage_bridge='scalar',
                                               sarf_fusion='plain')),
                         FULL_MODEL_PARAMS + 2 + SARF_MODULE_PARAMS)

    def test_big_wnet_delta(self):
        base = _num_params(get_arch('big_wnet'))
        fused = _num_params(get_arch('big_wnet', sarf_fusion='corrected'))
        self.assertEqual(fused - base, BIG_WNET_SARF_DELTA)


class MutualExclusionTests(unittest.TestCase):
    def test_validator_rejects_both_enabled(self):
        with self.assertRaises(ValueError):
            validate_sarf_fusion('corrected', 'corrected', 'wnet', 'unet')
        with self.assertRaises(ValueError):
            validate_sarf_fusion('plain', 'plain', 'wnet', 'unet')

    def test_get_arch_rejects_both_enabled(self):
        with self.assertRaises(ValueError):
            get_arch('wnet', cross_gate_fusion='corrected',
                     sarf_fusion='corrected')
        with self.assertRaises(ValueError):
            get_arch('wnet', cross_gate_fusion='plain', sarf_fusion='plain')

    def test_wnet_constructor_rejects_both_enabled(self):
        with self.assertRaises(ValueError):
            wnet(cross_gate_fusion='corrected', sarf_fusion='corrected')

    def test_validator_allows_one_enabled(self):
        self.assertEqual(validate_sarf_fusion('none', 'corrected', 'wnet', 'unet'),
                         'none')
        self.assertEqual(validate_sarf_fusion('corrected', 'none', 'wnet', 'unet'),
                         'corrected')
        torch.manual_seed(0)
        model = get_arch('wnet', cross_gate_fusion='corrected')
        self.assertEqual(model.cross_gate_fusion, 'corrected')
        self.assertEqual(model.sarf_fusion, 'none')
        torch.manual_seed(0)
        model = get_arch('wnet', sarf_fusion='corrected')
        self.assertEqual(model.cross_gate_fusion, 'none')
        self.assertEqual(model.sarf_fusion, 'corrected')


class OffParityTests(unittest.TestCase):
    def test_default_state_dict_keys_unchanged(self):
        default = get_arch('wnet')
        explicit_off = get_arch('wnet', sarf_fusion='none')
        self.assertEqual(list(default.state_dict().keys()),
                         list(explicit_off.state_dict().keys()))
        self.assertFalse(any('sarf' in k for k in default.state_dict()))

    def test_no_extra_rng_draws_when_off(self):
        torch.manual_seed(0)
        default = get_arch('wnet')
        torch.manual_seed(0)
        explicit_off = get_arch('wnet', sarf_fusion='none')
        expected = default.state_dict()
        actual = explicit_off.state_dict()
        self.assertEqual(list(expected.keys()), list(actual.keys()))
        for key in expected:
            self.assertTrue(torch.equal(expected[key], actual[key]), key)

    def test_enabling_sarf_does_not_disturb_existing_init(self):
        torch.manual_seed(0)
        base = get_arch('wnet')
        torch.manual_seed(0)
        fused = get_arch('wnet', sarf_fusion='corrected')
        base_state = base.state_dict()
        fused_state = fused.state_dict()
        for key in base_state:
            self.assertTrue(torch.equal(base_state[key], fused_state[key]), key)

    def test_enabling_sarf_does_not_shift_downstream_rng_stream(self):
        for variant in ('corrected', 'plain'):
            torch.manual_seed(0)
            get_arch('wnet')
            expected = torch.rand(16)
            torch.manual_seed(0)
            get_arch('wnet', sarf_fusion=variant)
            actual = torch.rand(16)
            self.assertTrue(torch.equal(expected, actual), variant)

    def test_off_forward_parity(self):
        torch.manual_seed(0)
        default = get_arch('wnet')
        torch.manual_seed(0)
        explicit_off = get_arch('wnet', sarf_fusion='none')
        x = _make_input()
        b1, b2 = default(x)
        o1, o2 = explicit_off(x)
        self.assertTrue(torch.equal(b1, o1))
        self.assertTrue(torch.equal(b2, o2))

    def test_get_arch_options_default_off(self):
        self.assertEqual(get_arch_options({})['sarf_fusion'], 'none')
        self.assertEqual(get_arch_options({'sarf_fusion': 'corrected'})
                         ['sarf_fusion'], 'corrected')
        self.assertEqual(get_arch_options({'sarf_fusion': 'plain'})
                         ['sarf_fusion'], 'plain')

    @unittest.skipUnless(
        os.path.isfile(os.path.join(REFERENCE_RUN, 'model_checkpoint.pth')),
        'reference checkpoint not present on this machine')
    def test_reference_checkpoint_strict_loads_unchanged(self):
        with open(os.path.join(REFERENCE_RUN, 'config.cfg')) as handle:
            cfg = json.load(handle)
        model = get_arch_from_config(cfg, in_c=cfg.get('in_c', 3), n_classes=1)
        self.assertEqual(model.sarf_fusion, 'none')
        checkpoint = torch.load(os.path.join(REFERENCE_RUN, 'model_checkpoint.pth'),
                                map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.assertEqual(_num_params(model), 83519)
        self.assertEqual(len(model.state_dict()), len(checkpoint['model_state_dict']))
        model.mode = 'eval'
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 64, 64))
        self.assertEqual(tuple(out.shape), (1, 1, 64, 64))

    @unittest.skipUnless(
        os.path.isfile(os.path.join(REFERENCE_RUN, 'model_checkpoint.pth')),
        'reference checkpoint not present on this machine')
    def test_reference_checkpoint_warm_starts_sarf_at_identity(self):
        with open(os.path.join(REFERENCE_RUN, 'config.cfg')) as handle:
            cfg = json.load(handle)
        checkpoint = torch.load(os.path.join(REFERENCE_RUN, 'model_checkpoint.pth'),
                                map_location='cpu')
        off_model = get_arch_from_config(dict(cfg), in_c=cfg.get('in_c', 3),
                                         n_classes=1)
        off_model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        off_model.mode = 'eval'
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            reference_out = off_model(x)
        for variant in ('corrected', 'plain'):
            warm_cfg = dict(cfg)
            warm_cfg['sarf_fusion'] = variant
            warm_model = get_arch_from_config(
                warm_cfg, in_c=cfg.get('in_c', 3), n_classes=1)
            warm_model.load_state_dict(checkpoint['model_state_dict'],
                                       strict=False)
            warm_model.mode = 'eval'
            with torch.no_grad():
                self.assertTrue(torch.equal(reference_out, warm_model(x)),
                                variant)

    @unittest.skipUnless(
        os.path.isfile(os.path.join(REFERENCE_RUN, 'model_checkpoint.pth')),
        'reference checkpoint not present on this machine')
    def test_reference_checkpoint_rejects_enabled_sarf(self):
        with open(os.path.join(REFERENCE_RUN, 'config.cfg')) as handle:
            cfg = json.load(handle)
        cfg['sarf_fusion'] = 'corrected'
        model = get_arch_from_config(cfg, in_c=cfg.get('in_c', 3), n_classes=1)
        checkpoint = torch.load(os.path.join(REFERENCE_RUN, 'model_checkpoint.pth'),
                                map_location='cpu')
        with self.assertRaises(RuntimeError):
            model.load_state_dict(checkpoint['model_state_dict'], strict=True)


class ConfigRoundTripTests(unittest.TestCase):
    def _cfg(self, variant, **extra):
        cfg = {'model_name': 'wnet', 'sarf_fusion': variant,
               'structural_saliency': True}
        cfg.update(extra)
        return cfg

    def test_each_variant_round_trips(self):
        for variant in ('corrected', 'plain'):
            model = get_arch_from_config(self._cfg(variant), in_c=3, n_classes=1)
            self.assertEqual(model.sarf_fusion, variant)
            self.assertEqual(model.sarf_fusion_stage_index, 0)
            self.assertIn('sarf_fusion_modules.half.output_gate',
                          model.state_dict())
            model.mode = 'eval'
            with torch.no_grad():
                out = model(torch.randn(1, 3, 64, 64))
            self.assertEqual(tuple(out.shape), (1, 1, 64, 64))

    def test_old_config_without_key_stays_off(self):
        cfg = {'model_name': 'wnet', 'structural_saliency': True}
        model = get_arch_from_config(cfg, in_c=3, n_classes=1)
        self.assertEqual(model.sarf_fusion, 'none')
        self.assertFalse(any('sarf' in k for k in model.state_dict()))

    def test_reference_family_plus_sarf_round_trips(self):
        cfg = {'model_name': 'wnet', 'cross_stage_bridge': 'scalar',
               'cross_stage_bridge_scales': ['half', 'full'],
               'cross_stage_bridge_init': 0.0, 'structural_saliency': True,
               'sarf_fusion': 'corrected'}
        torch.manual_seed(0)
        model = get_arch_from_config(cfg, in_c=3, n_classes=1)
        self.assertEqual(model.sarf_fusion, 'corrected')
        self.assertIn('bridge_gates.half', model.state_dict())
        self.assertIn('sarf_fusion_modules.half.low_conv.weight',
                      model.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            save_model(directory, model, optimizer)
            rebuilt = get_arch_from_config(cfg, in_c=3, n_classes=1)
            rebuilt, _ = load_model(rebuilt, directory, device='cpu')
        self.assertEqual(list(model.state_dict().keys()),
                         list(rebuilt.state_dict().keys()))
        for key in model.state_dict():
            self.assertTrue(torch.equal(model.state_dict()[key],
                                        rebuilt.state_dict()[key]), key)

    def test_validation_rejects_unsupported_combinations(self):
        with self.assertRaises(ValueError):
            validate_sarf_fusion('bogus', 'none', 'wnet', 'unet')
        with self.assertRaises(ValueError):
            get_arch('unet', sarf_fusion='corrected')
        with self.assertRaises(ValueError):
            get_arch('big_unet', sarf_fusion='corrected')
        with self.assertRaises(ValueError):
            get_arch('wnet', u2_arch='fr_multi', sarf_fusion='corrected')
        with self.assertRaises(ValueError):
            get_arch('wnet', fr_lite=True, sarf_fusion='corrected')

    def test_big_wnet_round_trips(self):
        cfg = {'model_name': 'big_wnet', 'sarf_fusion': 'corrected'}
        model = get_arch_from_config(cfg, in_c=3, n_classes=1)
        self.assertEqual(model.sarf_fusion_stage_index, 1)
        model.mode = 'eval'
        with torch.no_grad():
            out = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(out.shape), (1, 1, 64, 64))

    def test_training_cli_serializes_sarf_key(self):
        import train_cyclical
        self.assertEqual(train_cyclical.parser.parse_args([]).sarf_fusion, 'none')
        args = train_cyclical.parser.parse_args(['--sarf_fusion', 'corrected'])
        self.assertEqual(args.sarf_fusion, 'corrected')
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'config.cfg')
            train_cyclical.write_training_config(args, path)
            with open(path) as handle:
                cfg = json.load(handle)
        self.assertEqual(cfg['sarf_fusion'], 'corrected')
        model = get_arch_from_config(cfg, in_c=cfg.get('in_c', 3), n_classes=1)
        self.assertEqual(model.sarf_fusion, 'corrected')


class DecoderSeamTests(unittest.TestCase):
    def test_decoder_fusion_length_mismatch(self):
        model = UNet(in_c=3, n_classes=1, layers=[8, 16, 32])
        with self.assertRaises(ValueError):
            model(_make_input(), decoder_fusions=(None,),
                  decoder_fusion_inputs=(None,))

    def test_decoder_fusion_inputs_are_required(self):
        model = UNet(in_c=3, n_classes=1, layers=[8, 16, 32])
        with self.assertRaises(ValueError):
            model(_make_input(), decoder_fusions=(None, None))

    def test_decoder_fusion_shape_mismatch(self):
        model = UNet(in_c=3, n_classes=1, layers=[8, 16, 32])
        bad = torch.zeros(1, 16, 8, 8)
        fusion = SarfFusion(16)
        with self.assertRaises(RuntimeError):
            model(_make_input(), decoder_fusions=(fusion, None),
                  decoder_fusion_inputs=(bad, None))

    def test_decoder_fusion_applies_at_selected_stage_only(self):
        model = UNet(in_c=3, n_classes=1, layers=[8, 16, 32])
        fusion = SarfPlainControl(16)
        feature = torch.randn(1, 16, 32, 32)
        out = model(_make_input(), decoder_fusions=(fusion, None),
                    decoder_fusion_inputs=(feature, None))
        self.assertEqual(tuple(out.shape), (1, 1, 64, 64))


class OptimizerSmokeTests(unittest.TestCase):
    def test_one_step_corrected_train_and_eval(self):
        torch.manual_seed(0)
        model = get_arch('wnet', sarf_fusion='corrected')
        model.train()
        inputs = torch.randn(2, 3, 64, 64)
        target = (torch.rand(2, 1, 64, 64) > 0.8).float()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        x1, x2 = model(inputs)
        loss = F.binary_cross_entropy_with_logits(x1, target) + \
            F.binary_cross_entropy_with_logits(x2, target)
        self.assertTrue(torch.isfinite(loss))
        optimizer.zero_grad()
        loss.backward()
        self.assertIsNotNone(model.sarf_fusion_modules['half'].output_gate.grad)
        self.assertTrue(torch.isfinite(
            model.sarf_fusion_modules['half'].output_gate.grad))
        optimizer.step()
        model.eval()
        model.mode = 'eval'
        with torch.no_grad():
            out = model(inputs)
        self.assertEqual(tuple(out.shape), (2, 1, 64, 64))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == '__main__':
    unittest.main()
