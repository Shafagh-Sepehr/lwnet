import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.dsea_fusion import DSEAFusion, DSEA_FUSION_TYPES
from models.get_model import (
    get_arch,
    get_arch_from_config,
    get_arch_options,
    set_eval_mode,
    validate_dsea_fusion,
)
from models.res_unet_adrian import UNet


VARIANTS = ('corrected', 'plain')
MODULE_PARAMS_16CH = 21985


def _num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _make_input(in_c=3, size=64, batch=1):
    return torch.randn(batch, in_c, size, size)


class DSEAFusionModuleTests(unittest.TestCase):
    def test_forward_shapes_at_half_scale_and_batches(self):
        for variant in VARIANTS:
            for batch, size in ((1, 256), (4, 64)):
                torch.manual_seed(0)
                model = DSEAFusion(16, variant).eval()
                u2 = torch.randn(batch, 16, size, size)
                u1 = torch.randn(batch, 16, size, size)
                with torch.no_grad():
                    out = model(u2, u1)
                self.assertEqual(tuple(out.shape), (batch, 16, size, size), (variant, batch, size))
                self.assertTrue(torch.isfinite(out).all(), (variant, batch, size))

    def test_odd_and_rectangular_shapes(self):
        for variant in VARIANTS:
            for shape in ((1, 16, 33, 45), (4, 16, 31, 29), (1, 16, 17, 64)):
                torch.manual_seed(0)
                model = DSEAFusion(16, variant).eval()
                u2 = torch.randn(*shape)
                u1 = torch.randn(*shape)
                with torch.no_grad():
                    out = model(u2, u1)
                self.assertEqual(tuple(out.shape), shape, (variant, shape))
                self.assertTrue(torch.isfinite(out).all(), (variant, shape))

    def test_identity_at_initialization(self):
        for variant in VARIANTS:
            torch.manual_seed(0)
            model = DSEAFusion(16, variant)
            self.assertEqual(float(model.gamma.detach()), 0.0, variant)
            u2 = torch.randn(2, 16, 32, 32)
            u1 = torch.randn(2, 16, 32, 32)
            for training in (False, True):
                model.train(training)
                with torch.no_grad():
                    out = model(u2, u1)
                self.assertTrue(torch.equal(out, u2), (variant, training))

    def test_finite_outputs_and_gradients(self):
        for variant in VARIANTS:
            torch.manual_seed(0)
            model = DSEAFusion(16, variant)
            model.train()
            u2 = torch.randn(2, 16, 24, 20, requires_grad=True)
            u1 = torch.randn(2, 16, 24, 20, requires_grad=True)
            out = model(u2, u1)
            self.assertTrue(torch.isfinite(out).all(), variant)
            out.pow(2).mean().backward()
            for tensor in (u2, u1):
                self.assertIsNotNone(tensor.grad, variant)
                self.assertTrue(torch.isfinite(tensor.grad).all(), variant)
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, (variant, name))
                self.assertTrue(torch.isfinite(param.grad).all(), (variant, name))

    def test_parameter_match_corrected_plain(self):
        corrected = _num_params(DSEAFusion(16, 'corrected'))
        plain = _num_params(DSEAFusion(16, 'plain'))
        self.assertEqual(corrected, MODULE_PARAMS_16CH)
        self.assertLessEqual(abs(corrected - plain), 2)
        self.assertEqual(corrected, plain)

    def test_corrected_and_plain_forwards_differ(self):
        torch.manual_seed(0)
        corrected = DSEAFusion(16, 'corrected').eval()
        plain = DSEAFusion(16, 'plain').eval()
        plain.load_state_dict(corrected.state_dict(), strict=True)
        with torch.no_grad():
            corrected.gamma.fill_(1.0)
            plain.gamma.fill_(1.0)
        u2 = torch.randn(2, 16, 16, 16)
        u1 = torch.randn(2, 16, 16, 16)
        with torch.no_grad():
            out_corrected = corrected(u2, u1)
            out_plain = plain(u2, u1)
        self.assertFalse(torch.equal(out_corrected, out_plain))
        self.assertGreater(float((out_corrected - out_plain).abs().max()), 1e-4)

    def test_invalid_variant_rejected(self):
        with self.assertRaises(ValueError):
            DSEAFusion(16, 'bogus')

    def test_mismatched_inputs_rejected(self):
        model = DSEAFusion(16, 'corrected')
        with self.assertRaises(ValueError):
            model(torch.randn(1, 16, 8, 8), torch.randn(1, 8, 16, 16))
        with self.assertRaises(ValueError):
            model(torch.randn(1, 8, 8, 8), torch.randn(1, 8, 8, 8))


class SequentialUpdateAlgebraTests(unittest.TestCase):
    def test_cross_update_hand_computed(self):
        l_in = torch.tensor([[[[1.0]]]], dtype=torch.float64)
        h_in = torch.tensor([[[[2.0]]]], dtype=torch.float64)
        h_branch = torch.tensor([[[[3.0]]]], dtype=torch.float64)
        g_l = torch.tensor([[[[0.25]]]], dtype=torch.float64)
        g_h = torch.tensor([[[[0.5]]]], dtype=torch.float64)

        l_new, h_new = DSEAFusion.cross_update(l_in, h_in, h_branch, g_l, g_h)

        expected_l = 1.0 + 1.0 * 0.25 + (1.0 - 0.25) * 0.5 * 3.0
        expected_h = 2.0 + 2.0 * 0.5 + (1.0 - 0.5) * 0.25 * expected_l
        self.assertAlmostEqual(float(l_new), expected_l, places=12)
        self.assertAlmostEqual(float(h_new), expected_h, places=12)

    def test_cross_update_uses_updated_low_feature(self):
        l_in = torch.tensor([[[[1.0]]]], dtype=torch.float64)
        h_in = torch.tensor([[[[1.0]]]], dtype=torch.float64)
        h_branch = torch.tensor([[[[0.0]]]], dtype=torch.float64)
        g_l = torch.tensor([[[[1.0]]]], dtype=torch.float64)
        g_h = torch.tensor([[[[0.5]]]], dtype=torch.float64)

        l_new, h_new = DSEAFusion.cross_update(l_in, h_in, h_branch, g_l, g_h)

        self.assertAlmostEqual(float(l_new), 2.0, places=12)
        self.assertAlmostEqual(float(h_new), 2.5, places=12)


class ModelWiringTests(unittest.TestCase):
    def test_variant_vocabulary_and_default(self):
        self.assertEqual(DSEA_FUSION_TYPES, ('none', 'corrected', 'plain'))
        self.assertEqual(get_arch_options({})['dsea_fusion'], 'none')
        self.assertEqual(get_arch_options({'dsea_fusion': 'plain'})['dsea_fusion'], 'plain')

    def test_default_model_has_no_fusion(self):
        model = get_arch('wnet')
        self.assertIsNone(model.dsea_fusion)
        self.assertIsNone(model.dsea_fusion_stage_index)
        self.assertFalse(any('dsea_fusion' in k for k in model.state_dict()))
        self.assertEqual(_num_params(model), 68482)

    def test_off_path_state_dict_and_forward_parity(self):
        torch.manual_seed(0)
        base = get_arch('wnet')
        torch.manual_seed(0)
        off = get_arch('wnet', dsea_fusion='none')
        self.assertEqual(list(base.state_dict().keys()), list(off.state_dict().keys()))
        for key in base.state_dict():
            self.assertTrue(torch.equal(base.state_dict()[key], off.state_dict()[key]), key)

        base.eval()
        off.eval()
        x = _make_input(size=64)
        with torch.no_grad():
            b1, b2 = base(x)
            o1, o2 = off(x)
        self.assertTrue(torch.equal(b1, o1))
        self.assertTrue(torch.equal(b2, o2))

        old_config = get_arch_from_config({'model_name': 'wnet'}, device='cpu')
        old_config.load_state_dict(base.state_dict(), strict=True)
        self.assertIsNone(old_config.dsea_fusion)

    def test_off_path_does_not_shift_rng_stream(self):
        for variant in VARIANTS:
            torch.manual_seed(1234)
            get_arch('wnet')
            off_draw = torch.rand(8)
            torch.manual_seed(1234)
            get_arch('wnet', dsea_fusion=variant)
            on_draw = torch.rand(8)
            self.assertTrue(torch.equal(off_draw, on_draw), variant)

    def test_fusion_adds_exact_parameter_budget(self):
        base = _num_params(get_arch('wnet'))
        for variant in VARIANTS:
            total = _num_params(get_arch('wnet', dsea_fusion=variant))
            self.assertEqual(total - base, MODULE_PARAMS_16CH, variant)
        compound = _num_params(get_arch(
            'wnet', cross_stage_bridge='scalar', structural_saliency=True))
        stacked = _num_params(get_arch(
            'wnet', cross_stage_bridge='scalar', structural_saliency=True,
            dsea_fusion='corrected'))
        self.assertEqual(compound, 83519)
        self.assertEqual(stacked - compound, MODULE_PARAMS_16CH)

    def test_full_model_initializes_as_identity(self):
        for variant in VARIANTS:
            torch.manual_seed(0)
            base = get_arch('wnet').eval()
            torch.manual_seed(0)
            fused = get_arch('wnet', dsea_fusion=variant).eval()
            fused.load_state_dict(base.state_dict(), strict=False)
            x = _make_input(size=64)
            with torch.no_grad():
                b1, b2 = base(x)
                f1, f2 = fused(x)
            self.assertTrue(torch.equal(b1, f1), variant)
            self.assertTrue(torch.equal(b2, f2), variant)

    def test_full_model_initializes_as_identity_with_a1(self):
        for variant in VARIANTS:
            torch.manual_seed(0)
            base = get_arch('wnet', cross_stage_bridge='scalar').eval()
            torch.manual_seed(0)
            fused = get_arch(
                'wnet', cross_stage_bridge='scalar', dsea_fusion=variant).eval()
            fused.load_state_dict(base.state_dict(), strict=False)
            x = _make_input(size=64)
            with torch.no_grad():
                b1, b2 = base(x)
                f1, f2 = fused(x)
            self.assertTrue(torch.equal(b1, f1), variant)
            self.assertTrue(torch.equal(b2, f2), variant)

    def test_fusion_placed_at_half_scale_stage(self):
        model = set_eval_mode(get_arch('wnet', dsea_fusion='corrected')).eval()
        seen = []
        handle = model.dsea_fusion.register_forward_hook(
            lambda module, inputs, output: seen.append(
                (tuple(inputs[0].shape), tuple(inputs[1].shape))))
        try:
            with torch.no_grad():
                out = model(torch.randn(1, 3, 128, 128))
        finally:
            handle.remove()
        self.assertEqual(seen, [((1, 16, 64, 64), (1, 16, 64, 64))])
        self.assertEqual(tuple(out.shape), (1, 1, 128, 128))

    def test_fusion_at_512_input_uses_256_half_scale_features(self):
        model = set_eval_mode(get_arch('wnet', dsea_fusion='corrected')).eval()
        seen = []
        handle = model.dsea_fusion.register_forward_hook(
            lambda module, inputs, output: seen.append(
                (tuple(inputs[0].shape), tuple(inputs[1].shape))))
        try:
            with torch.no_grad():
                out = model(torch.randn(1, 3, 512, 512))
        finally:
            handle.remove()
        self.assertEqual(seen, [((1, 16, 256, 256), (1, 16, 256, 256))])
        self.assertEqual(tuple(out.shape), (1, 1, 512, 512))

    def test_big_wnet_fusion_uses_half_scale_stage(self):
        model = set_eval_mode(get_arch('big_wnet', dsea_fusion='corrected')).eval()
        self.assertEqual(model.dsea_fusion_stage_index, 1)
        seen = []
        handle = model.dsea_fusion.register_forward_hook(
            lambda module, inputs, output: seen.append(tuple(inputs[0].shape)))
        try:
            with torch.no_grad():
                out = model(torch.randn(1, 3, 64, 64))
        finally:
            handle.remove()
        self.assertEqual(seen, [(1, 16, 32, 32)])
        self.assertEqual(tuple(out.shape), (1, 1, 64, 64))

    def test_stage_fusion_runs_after_decoder_addition(self):
        torch.manual_seed(0)
        model = UNet(in_c=3, n_classes=1, layers=[8, 16, 32],
                     conv_bridge=True, shortcut=True).eval()
        x = _make_input(size=64)
        with torch.no_grad():
            _, base_features = model(x, return_decoder_features=True)

        addition = torch.ones_like(base_features[0])
        seen = []

        def stage_fusion(feature, fusion_input):
            seen.append((feature.detach().clone(), fusion_input))
            return feature

        with torch.no_grad():
            model(
                x,
                decoder_additions=(addition, None),
                stage_fusion=stage_fusion,
                stage_fusion_index=0,
                stage_fusion_input=torch.zeros_like(base_features[0]),
            )
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.equal(seen[0][0], base_features[0] + addition))

    def test_stage_fusion_without_input_rejected(self):
        model = UNet(in_c=3, n_classes=1, layers=[8, 16, 32],
                     conv_bridge=True, shortcut=True)
        with self.assertRaises(ValueError):
            model(_make_input(), stage_fusion=lambda a, b: a, stage_fusion_index=0)

    def test_stage_fusion_spatial_mismatch_rejected(self):
        model = UNet(in_c=3, n_classes=1, layers=[8, 16, 32],
                     conv_bridge=True, shortcut=True)
        with self.assertRaises(RuntimeError):
            model(
                _make_input(),
                stage_fusion=lambda a, b: a,
                stage_fusion_index=0,
                stage_fusion_input=torch.zeros(1, 16, 8, 8),
            )

    def test_structural_saliency_path_untouched_at_gamma_zero(self):
        torch.manual_seed(0)
        base = get_arch('wnet', structural_saliency=True)
        torch.manual_seed(0)
        fused = get_arch('wnet', structural_saliency=True, dsea_fusion='corrected')
        fused.load_state_dict(base.state_dict(), strict=False)
        base.train()
        fused.train()
        x = _make_input(size=64)
        b1, b2, saliency_base = base(x)
        f1, f2, saliency_fused = fused(x)
        self.assertTrue(torch.equal(b1, f1))
        self.assertTrue(torch.equal(saliency_base, saliency_fused))
        self.assertTrue(torch.equal(b2, f2))

    def test_config_round_trip_all_variants(self):
        for variant in VARIANTS:
            cfg = {
                'model_name': 'wnet',
                'u2_arch': 'unet',
                'cross_stage_bridge': 'scalar',
                'cross_stage_bridge_scales': ['half', 'full'],
                'cross_stage_bridge_init': 0.0,
                'structural_saliency': False,
                'spectral_gate': 'none',
                'dsea_fusion': variant,
            }
            options = get_arch_options(cfg)
            self.assertEqual(options['dsea_fusion'], variant)
            model = get_arch_from_config(cfg, in_c=3, n_classes=1, device='cpu')
            self.assertIsInstance(model.dsea_fusion, DSEAFusion)
            self.assertEqual(model.dsea_fusion.variant, variant)
            out = model(_make_input(size=64))
            self.assertIsInstance(out, torch.Tensor)
            self.assertTrue(torch.isfinite(out).all())

            fresh = get_arch_from_config(cfg, in_c=3, n_classes=1, device='cpu')
            fresh.load_state_dict(model.state_dict(), strict=True)
            self.assertEqual(model.dsea_fusion.gamma.detach().item(),
                             fresh.dsea_fusion.gamma.detach().item())

    def test_invalid_and_unsupported_settings_rejected(self):
        with self.assertRaises(ValueError):
            get_arch('wnet', dsea_fusion='bogus')
        with self.assertRaises(ValueError):
            validate_dsea_fusion('bogus', 'wnet')
        with self.assertRaises(ValueError):
            get_arch('unet', dsea_fusion='corrected')
        with self.assertRaises(ValueError):
            get_arch('big_unet', dsea_fusion='corrected')
        with self.assertRaises(ValueError):
            get_arch('wnet', u2_arch='fr_multi', dsea_fusion='corrected')
        with self.assertRaises(ValueError):
            get_arch('wnet', fr_lite=True, dsea_fusion='corrected')

    def test_one_step_cpu_optimizer_smoke(self):
        torch.manual_seed(0)
        model = get_arch('wnet', dsea_fusion='corrected')
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        x = torch.randn(2, 3, 64, 64)
        x1, x2 = model(x)
        loss = x1.pow(2).mean() + x2.pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        self.assertTrue(torch.isfinite(loss.detach()))
        self.assertNotEqual(float(model.dsea_fusion.gamma.detach()), 0.0)
        for name, param in model.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), name)


if __name__ == '__main__':
    unittest.main()
