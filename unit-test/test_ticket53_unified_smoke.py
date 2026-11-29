"""Ticket 53 fix 5: unified per-family train->save->reload->generate->score smoke.

Every admitted mechanism family and its required control gets one compact
synthetic (CPU) smoke through the unified pipeline:

    resolve config -> construct -> budget check -> module-activity check ->
    one train step -> save -> reload (strict) -> generate -> score

Families/controls: adaptive clDice (fixed + adaptive), cross-gate fusion
(corrected / plain / literal), SARF fusion (corrected / plain), prototype
gate (corrected / se / plain), Haar-DWT fusion (haarfuse / haarctrl), spectral
gate (fft / gap / phase), DSEA fusion (corrected / plain), MSFPM-lite
(fft / plain), plus the plain base model.

Also covers fix 5(c): the D024 <= 150,000 total-trainable-parameter budget is
enforced for admitted config families at the factory AND at direct
construction, while the legacy excluded architectures (big W-Net, FR-U2)
remain constructible so old configs and checkpoints keep loading.

Run: python -m pytest unit-test/test_ticket53_unified_smoke.py -q
"""

import os
import os.path as osp
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = osp.join(REPO_ROOT, "tools")
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, TOOLS_DIR)

import eval_common as ec  # noqa: E402
import thin_vessel_metrics as tv  # noqa: E402
from generate_results import create_pred, save_pred  # noqa: E402
from models.get_model import (  # noqa: E402
    MAX_TOTAL_PARAMS, format_param_budget, get_arch, get_arch_from_config,
    get_arch_options, validate_param_budget, wnet,
)
from segmentation_losses import SegmentationLoss  # noqa: E402
from utils.model_saving_loading import load_model, save_model  # noqa: E402
from train_cyclical import run_one_epoch  # noqa: E402

LOSS_PLAIN = {'bce_weight': 1.0, 'dice_weight': 0.25}
LOSS_CLDICE = {'bce_weight': 1.0, 'dice_weight': 0.25, 'cldice_weight': 0.2,
               'cldice_iters': 5}
LOSS_ADAPTIVE = dict(LOSS_CLDICE, cldice_mode='adaptive', cldice_kappa=1.0)

FAMILIES = [
    ('plain_base', {}, set(), LOSS_PLAIN),
    ('adaptive_cldice_fixed', {}, set(), LOSS_CLDICE),
    ('adaptive_cldice_adaptive', {}, set(), LOSS_ADAPTIVE),
    ('xgate_corrected', {'cross_gate_fusion': 'corrected'},
     {'cross_gate_fusion'}, LOSS_PLAIN),
    ('xgate_plain_control', {'cross_gate_fusion': 'plain'},
     {'cross_gate_fusion'}, LOSS_PLAIN),
    ('xgate_literal', {'cross_gate_fusion': 'literal'},
     {'cross_gate_fusion'}, LOSS_PLAIN),
    ('sarf_corrected', {'sarf_fusion': 'corrected'}, {'sarf_fusion'},
     LOSS_PLAIN),
    ('sarf_plain_control', {'sarf_fusion': 'plain'}, {'sarf_fusion'},
     LOSS_PLAIN),
    ('pg_corrected', {'proto_gate': 'corrected'}, {'proto_gate'}, LOSS_PLAIN),
    ('pg_se_control', {'proto_gate': 'se'}, {'proto_gate'}, LOSS_PLAIN),
    ('pg_plain_control', {'proto_gate': 'plain'}, {'proto_gate'}, LOSS_PLAIN),
    ('haarfuse_dwt', {'dwt_fusion': 'dwt'}, {'dwt_fusion'}, LOSS_PLAIN),
    ('haarctrl_plain', {'dwt_fusion': 'plain'}, {'dwt_fusion'}, LOSS_PLAIN),
    ('spectral_fft', {'spectral_gate': 'fft'}, {'spectral_gate'}, LOSS_PLAIN),
    ('spectral_gap_control', {'spectral_gate': 'gap'}, {'spectral_gate'},
     LOSS_PLAIN),
    ('spectral_phase', {'spectral_gate': 'phase'}, {'spectral_gate'},
     LOSS_PLAIN),
    ('dsea_corrected', {'dsea_fusion': 'corrected'}, {'dsea_fusion'},
     LOSS_PLAIN),
    ('dsea_plain_control', {'dsea_fusion': 'plain'}, {'dsea_fusion'},
     LOSS_PLAIN),
    ('msfpm_fft', {'msfpm_lite': 'fft'}, {'msfpm_lite'}, LOSS_PLAIN),
    ('msfpm_plain_control', {'msfpm_lite': 'plain'}, {'msfpm_lite'},
     LOSS_PLAIN),
]


def _synthetic_batch(n=2, size=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(n, 3, size, size, generator=generator)
    labels = (torch.rand(n, size, size, generator=generator) > 0.7).float()
    return images, labels


def _module_params(model, enabled):
    modules = []
    for name in enabled:
        if name == 'cross_gate_fusion':
            modules.append(model.fusion_modules)
        elif name == 'sarf_fusion':
            modules.append(model.sarf_fusion_modules)
        elif name == 'proto_gate':
            modules.append(model.proto_gate_modules)
        elif name == 'dwt_fusion':
            modules.append(model.dwt_fusion_module)
        elif name in ('spectral_gate', 'msfpm_lite', 'dsea_fusion'):
            modules.append(getattr(model, name))
    params = []
    for module in modules:
        params.extend(p for p in module.parameters() if p.requires_grad)
    return params


class PerFamilySmokeTests(unittest.TestCase):
    maxDiff = None

    def test_family_train_save_reload_generate_score(self):
        for name, options, enabled, loss_kwargs in FAMILIES:
            with self.subTest(family=name):
                self._smoke(name, options, enabled, loss_kwargs)

    def _smoke(self, name, options, enabled, loss_kwargs):
        cfg = dict(model_name='wnet', **options)

        # (1) resolved config values: the factory options round trip.
        opts = get_arch_options(cfg)
        for key, value in options.items():
            self.assertEqual(opts[key], value, name)
        model = get_arch('wnet', **opts)
        for key, value in options.items():
            if key in ('cross_gate_fusion', 'sarf_fusion', 'proto_gate',
                       'dwt_fusion'):
                self.assertEqual(getattr(model, key), value, name)

        # (2) budget enforced for every admitted family.
        report = validate_param_budget(model)
        self.assertLessEqual(report['total'], MAX_TOTAL_PARAMS, name)
        self.assertLessEqual(
            sum(p.numel() for p in model.parameters() if p.requires_grad),
            MAX_TOTAL_PARAMS, name)
        for module_name in enabled:
            self.assertIn(module_name, report['deltas'], name)

        # (3) module activity: enabled modules are wired into the graph.
        images, labels = _synthetic_batch()
        criterion = SegmentationLoss(**loss_kwargs)
        model.train()
        logits = model(images)
        logits_aux, logits_main = logits
        target = labels.unsqueeze(1).float()
        loss, _ = criterion(logits_aux, target)
        loss_main, comps = criterion(logits_main, target)
        (loss + loss_main).backward()
        for p in _module_params(model, enabled):
            self.assertIsNotNone(p.grad, '{}: module parameter not active'
                                 .format(name))
        if enabled:
            residual_gates = []
            for module_name in enabled:
                module = (
                    model.fusion_modules if module_name == 'cross_gate_fusion'
                    else model.sarf_fusion_modules
                    if module_name == 'sarf_fusion' else
                    model.proto_gate_modules if module_name == 'proto_gate' else
                    model.dwt_fusion_module if module_name == 'dwt_fusion' else
                    getattr(model, module_name))
                for sub in module.modules():
                    if hasattr(sub, 'gamma'):
                        residual_gates.append(sub.gamma)
                    if hasattr(sub, 'output_gate'):
                        residual_gates.append(sub.output_gate)
            for gate in residual_gates:
                self.assertIsNotNone(gate.grad,
                                     '{}: residual gate not active'.format(name))
        if 'cldice_mode' in loss_kwargs:
            self.assertIn('cldice_w_eff', comps, name)
        model.zero_grad(set_to_none=True)

        # (4) train -> save.
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=4)
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        _, _, train_loss, _, train_comps = run_one_epoch(
            loader, model, criterion, optimizer=optimizer, scheduler=scheduler,
            assess=True)
        self.assertTrue(np.isfinite(train_loss), name)
        if loss_kwargs.get('cldice_mode') == 'adaptive':
            self.assertIn('cldice_w_eff', train_comps, name)
            self.assertIsNotNone(criterion._cldice_similarity_ema, name)
        tmp = tempfile.mkdtemp(prefix='lwnet_smoke_')
        try:
            exp_dir = osp.join(tmp, 'exp')
            save_model(exp_dir, model, optimizer, stats={'family': name})

            # (5) reload (strict) into a config-reconstructed model.
            model2 = get_arch_from_config(dict(cfg))
            model2, stats = load_model(model2, exp_dir)
            self.assertEqual(stats['family'], name)
            for (k1, v1), (k2, v2) in zip(model.state_dict().items(),
                                          model2.state_dict().items()):
                self.assertEqual(k1, k2, name)
                self.assertTrue(torch.equal(v1, v2), '{}: {}'.format(name, k1))

            # (6) generate.
            image, label = _synthetic_batch(n=1, seed=1)
            mask = np.ones((64, 64), dtype=bool)
            pred = create_pred(model2, image[0], mask, (0, 0, 64, 64), (64, 64),
                               tta='no', device=torch.device('cpu'))
            self.assertEqual(pred.shape, (64, 64), name)
            results_root = osp.join(tmp, 'results')
            pred_dir = osp.join(results_root, 'DS', 'experiments', name)
            im_name = 'synthetic_img.png'
            save_pred(pred, pred_dir, im_name)

            # (7) score + scored image identity.
            scored_name = ec.image_basename(
                osp.join('data', 'DS', 'images', im_name))
            self.assertEqual(scored_name, im_name)
            saved = ec.load_prediction(osp.join(pred_dir, im_name))
            gt = label[0].numpy().astype(bool)
            dice = ec.dice_score(gt, saved > 0.5)
            self.assertTrue(np.isfinite(dice), name)
            metrics = tv.image_metrics(saved, gt, mask, 0.5, 2.0)
            self.assertTrue(np.isfinite(metrics['thin_recall'])
                            or np.isnan(metrics['thin_recall']), name)
            self.assertIn('connectivity_failures', metrics, name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class BudgetEnforcementTests(unittest.TestCase):
    def test_direct_construction_rejects_over_cap_config(self):
        with self.assertRaisesRegex(ValueError, 'D024 parameter budget exceeded'):
            wnet(in_c=1024)

    def test_factory_rejects_over_cap_admitted_config(self):
        with self.assertRaisesRegex(ValueError, 'D024 parameter budget exceeded'):
            get_arch('wnet', in_c=1024)

    def test_admitted_families_stay_within_cap(self):
        for name, options, enabled, _ in FAMILIES:
            with self.subTest(family=name):
                model = get_arch('wnet', **get_arch_options(
                    dict(model_name='wnet', **options)))
                report = validate_param_budget(model)
                self.assertLessEqual(report['total'], MAX_TOTAL_PARAMS, name)

    def test_legacy_excluded_architectures_remain_constructible(self):
        # Old configs/checkpoints (big W-Net, FR-U2) must keep loading: the
        # budget validator reports their scope instead of rejecting them.
        for name, kwargs, scope in (
                ('big_wnet', {}, 'big_wnet'),
                ('wnet', {'u2_arch': 'fr_multi'}, 'FR-U2')):
            with self.subTest(name=name, kwargs=kwargs):
                model = get_arch(name, **kwargs)
                report = validate_param_budget(model)
                self.assertIn('excluded', report['scope'])
                self.assertIn(scope, report['scope'])
                self.assertIn('excluded', format_param_budget(report))


if __name__ == '__main__':
    unittest.main()
