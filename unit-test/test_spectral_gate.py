import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.get_model import (
    SPECTRAL_GATE_TYPES,
    get_arch,
    get_arch_from_config,
    get_arch_options,
    set_eval_mode,
    validate_spectral_gate,
)
from models.res_unet_adrian import UNet
from models.spectral_gate import SpectralGate


VARIANTS = ('fft', 'gap', 'phase')


def _num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _make_input(in_c=3, size=64, batch=1):
    return torch.randn(batch, in_c, size, size)


class SpectralGateModuleTests(unittest.TestCase):
    def test_forward_shapes_32ch_128_batches(self):
        for variant in VARIANTS:
            for batch in (1, 4):
                torch.manual_seed(0)
                model = SpectralGate(32, variant).eval()
                x = torch.randn(batch, 32, 128, 128)
                with torch.no_grad():
                    out = model(x)
                self.assertEqual(tuple(out.shape), (batch, 32, 128, 128), variant)
                self.assertTrue(torch.isfinite(out).all(), variant)

    def test_odd_and_rectangular_shapes(self):
        for variant in VARIANTS:
            for shape in ((1, 32, 33, 45), (4, 32, 31, 29), (1, 32, 17, 64)):
                torch.manual_seed(0)
                model = SpectralGate(32, variant).eval()
                x = torch.randn(*shape)
                with torch.no_grad():
                    out = model(x)
                self.assertEqual(tuple(out.shape), shape, variant)
                self.assertTrue(torch.isfinite(out).all(), variant)

    def test_identity_at_initialization(self):
        for variant in VARIANTS:
            torch.manual_seed(0)
            model = SpectralGate(32, variant)
            self.assertEqual(float(model.gamma.detach()), 0.0, variant)
            x = torch.randn(2, 32, 32, 32)
            for training in (False, True):
                model.train(training)
                with torch.no_grad():
                    out = model(x)
                self.assertTrue(torch.equal(out, x), (variant, training))

    def test_finite_outputs_and_gradients(self):
        for variant in VARIANTS:
            torch.manual_seed(0)
            model = SpectralGate(16, variant)
            model.train()
            x = torch.randn(2, 16, 24, 20, requires_grad=True)
            out = model(x)
            self.assertTrue(torch.isfinite(out).all(), variant)
            out.pow(2).mean().backward()
            self.assertIsNotNone(x.grad, variant)
            self.assertTrue(torch.isfinite(x.grad).all(), variant)
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, (variant, name))
                self.assertTrue(torch.isfinite(param.grad).all(), (variant, name))

    def test_parameter_counts_fft_gap_phase_identical(self):
        counts = {}
        for variant in VARIANTS:
            counts[variant] = _num_params(SpectralGate(32, variant))
        self.assertEqual(counts['fft'], counts['gap'])
        self.assertEqual(counts['fft'], counts['phase'])
        self.assertLessEqual(abs(counts['fft'] - counts['gap']), 2)
        # conv1x1 32->4 (128 w + 4 b) + BN(4) (8) + conv1x1 4->32 (128 w + 32 b)
        # + gamma (1) = 301
        self.assertEqual(counts['fft'], 301)

    def test_reduction_floor(self):
        self.assertEqual(SpectralGate(4, 'fft').reduction, 4)
        self.assertEqual(SpectralGate(8, 'fft').reduction, 4)
        self.assertEqual(SpectralGate(32, 'fft').reduction, 4)
        self.assertEqual(SpectralGate(256, 'fft').reduction, 16)

    def test_phase_differs_from_fft_on_random_input(self):
        torch.manual_seed(0)
        fft = SpectralGate(32, 'fft').eval()
        phase = SpectralGate(32, 'phase').eval()
        phase.load_state_dict(fft.state_dict(), strict=True)
        with torch.no_grad():
            fft.gamma.fill_(1.0)
            phase.gamma.fill_(1.0)
            x = torch.randn(2, 32, 32, 32)
            out_fft = fft(x)
            out_phase = phase(x)
        self.assertFalse(torch.equal(out_fft, out_phase))
        self.assertGreater(float((out_fft - out_phase).abs().max()), 1e-4)

    def test_half_precision_input_stays_float32_inside(self):
        torch.manual_seed(0)
        model = SpectralGate(8, 'fft').eval()
        x = torch.randn(1, 8, 16, 16).half()
        with torch.no_grad():
            out = model(x)
        self.assertEqual(out.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out).all())

    def test_invalid_variant_rejected(self):
        with self.assertRaises(ValueError):
            SpectralGate(32, 'bogus')


class UNetSeamTests(unittest.TestCase):
    def test_seam_receives_bottleneck_shape_only(self):
        torch.manual_seed(0)
        model = UNet(in_c=3, n_classes=1, layers=[8, 16, 32],
                     conv_bridge=True, shortcut=True).eval()
        seen = []

        def adapter(feature):
            seen.append(tuple(feature.shape))
            return feature

        with torch.no_grad():
            out = model(torch.randn(1, 3, 128, 128), bottleneck_adapter=adapter)
        self.assertEqual(seen, [(1, 32, 32, 32)])
        self.assertEqual(tuple(out.shape), (1, 1, 128, 128))

    def test_default_none_adapter_path_is_unchanged(self):
        torch.manual_seed(0)
        model = UNet(in_c=3, n_classes=1, layers=[8, 16, 32],
                     conv_bridge=True, shortcut=True).eval()
        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            plain = model(x)
            explicit_none = model(x, bottleneck_adapter=None)
            encoded, skips = model.encode(x, bottleneck_adapter=None)
            decoded = model.decode(encoded, skips)
        self.assertTrue(torch.equal(plain, explicit_none))
        self.assertTrue(torch.equal(plain, decoded))


class ModelWiringTests(unittest.TestCase):
    def test_variant_vocabulary_and_default(self):
        self.assertEqual(SPECTRAL_GATE_TYPES, ('none', 'fft', 'gap', 'phase'))
        self.assertEqual(get_arch_options({})['spectral_gate'], 'none')
        self.assertEqual(get_arch_options({'spectral_gate': 'gap'})['spectral_gate'], 'gap')

    def test_default_model_has_no_adapter(self):
        model = get_arch('wnet')
        self.assertIsNone(model.spectral_gate)
        self.assertFalse(any('spectral_gate' in k for k in model.state_dict()))
        self.assertEqual(_num_params(model), 68482)

    def test_off_path_state_dict_and_forward_parity(self):
        torch.manual_seed(0)
        base = get_arch('wnet')
        torch.manual_seed(0)
        off = get_arch('wnet', spectral_gate='none')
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
        self.assertIsNone(old_config.spectral_gate)

    def test_off_path_does_not_shift_rng_stream(self):
        for variant in VARIANTS:
            torch.manual_seed(1234)
            get_arch('wnet')
            off_draw = torch.rand(8)
            torch.manual_seed(1234)
            get_arch('wnet', spectral_gate=variant)
            on_draw = torch.rand(8)
            self.assertTrue(torch.equal(off_draw, on_draw), variant)

    def test_adapter_adds_matched_parameter_budget(self):
        base = _num_params(get_arch('wnet'))
        totals = {}
        for variant in VARIANTS:
            totals[variant] = _num_params(get_arch('wnet', spectral_gate=variant))
            self.assertEqual(totals[variant] - base, 301, variant)
        self.assertEqual(totals['fft'], totals['gap'])
        self.assertEqual(totals['fft'], totals['phase'])

    def test_full_model_initializes_as_identity(self):
        for variant in VARIANTS:
            torch.manual_seed(0)
            base = get_arch('wnet').eval()
            gated = get_arch('wnet', spectral_gate=variant).eval()
            gated.load_state_dict(base.state_dict(), strict=False)
            x = _make_input(size=64)
            with torch.no_grad():
                b1, b2 = base(x)
                g1, g2 = gated(x)
            self.assertTrue(torch.equal(b1, g1), variant)
            self.assertTrue(torch.equal(b2, g2), variant)

    def test_adapter_is_placed_at_u2_bottleneck(self):
        model = set_eval_mode(get_arch('wnet', spectral_gate='fft')).eval()
        seen = []
        handle = model.spectral_gate.register_forward_hook(
            lambda module, inputs, output: seen.append(tuple(inputs[0].shape)))
        try:
            with torch.no_grad():
                model(torch.randn(1, 3, 128, 128))
        finally:
            handle.remove()
        self.assertEqual(seen, [(1, 32, 32, 32)])

    def test_adapter_bottleneck_at_512_input(self):
        model = set_eval_mode(get_arch('wnet', spectral_gate='fft')).eval()
        seen = []
        handle = model.spectral_gate.register_forward_hook(
            lambda module, inputs, output: seen.append(tuple(inputs[0].shape)))
        try:
            with torch.no_grad():
                out = model(torch.randn(1, 3, 512, 512))
        finally:
            handle.remove()
        self.assertEqual(seen, [(1, 32, 128, 128)])
        self.assertEqual(tuple(out.shape), (1, 1, 512, 512))

    def test_structural_saliency_path_untouched(self):
        torch.manual_seed(0)
        base = get_arch('wnet', structural_saliency=True)
        torch.manual_seed(0)
        gated = get_arch('wnet', structural_saliency=True, spectral_gate='fft')
        gated.load_state_dict(base.state_dict(), strict=False)
        base.train()
        gated.train()
        x = _make_input(size=64)
        b1, b2, saliency_base = base(x)
        g1, g2, saliency_gated = gated(x)
        self.assertTrue(torch.equal(b1, g1))
        self.assertTrue(torch.equal(saliency_base, saliency_gated))
        self.assertTrue(torch.equal(b2, g2))

    def test_config_round_trip_all_variants(self):
        for variant in VARIANTS:
            cfg = {
                'model_name': 'wnet',
                'u2_arch': 'unet',
                'cross_stage_bridge': 'scalar',
                'cross_stage_bridge_scales': ['half', 'full'],
                'cross_stage_bridge_init': 0.0,
                'structural_saliency': False,
                'spectral_gate': variant,
            }
            options = get_arch_options(cfg)
            self.assertEqual(options['spectral_gate'], variant)
            model = get_arch_from_config(cfg, in_c=3, n_classes=1, device='cpu')
            self.assertIsInstance(model.spectral_gate, SpectralGate)
            self.assertEqual(model.spectral_gate.variant, variant)
            out = model(_make_input(size=64))
            self.assertIsInstance(out, torch.Tensor)
            self.assertTrue(torch.isfinite(out).all())

            fresh = get_arch_from_config(cfg, in_c=3, n_classes=1, device='cpu')
            fresh.load_state_dict(model.state_dict(), strict=True)
            self.assertEqual(model.spectral_gate.gamma.detach().item(),
                             fresh.spectral_gate.gamma.detach().item())

    def test_invalid_and_unsupported_settings_rejected(self):
        with self.assertRaises(ValueError):
            get_arch('wnet', spectral_gate='bogus')
        with self.assertRaises(ValueError):
            validate_spectral_gate('bogus', 'wnet')
        with self.assertRaises(ValueError):
            get_arch('unet', spectral_gate='fft')
        with self.assertRaises(ValueError):
            get_arch('big_unet', spectral_gate='fft')
        with self.assertRaises(ValueError):
            get_arch('wnet', u2_arch='fr_multi', spectral_gate='fft')
        with self.assertRaises(ValueError):
            get_arch('wnet', fr_lite=True, spectral_gate='fft')

    def test_one_step_cpu_optimizer_smoke(self):
        torch.manual_seed(0)
        model = get_arch('wnet', spectral_gate='fft')
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        x = torch.randn(2, 3, 64, 64)
        x1, x2 = model(x)
        loss = x1.pow(2).mean() + x2.pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        self.assertTrue(torch.isfinite(loss))
        self.assertNotEqual(float(model.spectral_gate.gamma.detach()), 0.0)
        for name, param in model.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), name)


if __name__ == '__main__':
    unittest.main()
