"""Ticket 33: adaptive clDice weighting (THIRD-PARTY, loss-only).

Plain-Python runnable -- no pytest dependency:

    python unit-test/test_adaptive_cldice.py

CPU-only synthetic tensors; no dataset, training run, or experiment directory
is required.  Exits 0 when every section passes, non-zero on the first
failure.

The adaptive rule is this project's documented reconstruction (DECL's exact
rule is not in hand):

    S_batch = clamp(1 - clDice_batch, 0, 1)          # detached
    S_ema   = 0.9 * S_ema + 0.1 * S_batch            # first call sets S_ema
    w_eff   = clamp(w0 * (1 + kappa * (1 - S_ema)), 0, 2 * w0)

Fixed mode (the default) must remain byte-identical to the historical loss;
adaptive must be deterministic, bounded, and directionally correct.
"""

import json
import math
import os
import sys
import tempfile
import traceback
import types

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from segmentation_losses import (  # noqa: E402
    CLDICE_ADAPTIVE_EMA_ALPHA,
    SegmentationLoss,
    build_segmentation_loss,
    signed_distance_map,
)

CLDICE_WEIGHT = 0.2
TWO_W0 = 2.0 * CLDICE_WEIGHT
FIXED_FORMULA = (
    'total = 1*bce + 0.25*dice + 0.2*cldice(iters=10) + 0.01*boundary  '
    '(eps=1e-06)')


def _criterion(mode='fixed', kappa=1.0, cldice_weight=CLDICE_WEIGHT, **overrides):
    kwargs = dict(bce_weight=1.0, dice_weight=0.25,
                  cldice_weight=cldice_weight, boundary_weight=0.01,
                  cldice_iters=10)
    kwargs.update(overrides)
    kwargs['cldice_weight'] = cldice_weight
    return SegmentationLoss(cldice_mode=mode, cldice_kappa=kappa, **kwargs)


def _synthetic_batch(batch_size, height, width, seed=0):
    """Binary vessel-like targets plus logits; the last sample is empty."""
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(batch_size, 1, height, width, generator=generator) * 2.0
    target = torch.zeros(batch_size, 1, height, width)
    for i in range(batch_size):
        if i == batch_size - 1 and batch_size > 1:
            continue  # all-background sample
        row = 2 + i
        col = 1 + i
        thickness = max(1, height // 8)
        branch_width = max(1, width // 6)
        target[i, 0, row:row + thickness, col:width - col] = 1.0
        target[i, 0, row:height - row, col:col + branch_width] = 1.0
    return logits, target


def _good_logits(target):
    return (target * 2.0 - 1.0) * 8.0


def _bad_logits(target):
    return torch.full_like(target, -8.0)


def _expect_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('expected ValueError: ' + label)


# ---------------------------------------------------------------------------
# 1. Fixed mode is the historical path: values, RNG, gradients, formula
# ---------------------------------------------------------------------------

def test_1_fixed_mode_identity():
    torch.manual_seed(0)
    logits, target = _synthetic_batch(4, 48, 64, seed=0)
    distance_map = signed_distance_map(target)

    default = SegmentationLoss(bce_weight=1.0, dice_weight=0.25,
                               cldice_weight=CLDICE_WEIGHT,
                               boundary_weight=0.01, cldice_iters=10)
    explicit = _criterion('fixed')
    assert default.cldice_mode == 'fixed'
    assert default.cldice_kappa == 1.0
    assert explicit.cldice_kappa == 1.0

    state = torch.get_rng_state().clone()
    first = logits.clone().requires_grad_(True)
    total_first, comps_first = explicit(first, target, distance_map=distance_map)
    assert torch.equal(torch.get_rng_state(), state), \
        'fixed clDice forward consumed torch RNG'

    second = logits.clone().requires_grad_(True)
    total_second, comps_second = default(second, target, distance_map=distance_map)
    assert torch.equal(torch.get_rng_state(), state)

    assert torch.equal(total_first, total_second), (total_first.item(), total_second.item())
    assert list(comps_first) == list(comps_second) == \
        ['bce', 'dice', 'cldice', 'boundary']
    for key in comps_first:
        assert torch.equal(comps_first[key], comps_second[key]), key

    total_first.backward()
    total_second.backward()
    assert torch.equal(first.grad, second.grad)

    assert explicit.formula == FIXED_FORMULA, explicit.formula
    assert 'adaptive' not in repr(explicit)
    assert len(list(explicit.parameters())) == 0
    assert len(explicit.state_dict()) == 0

    # kappa is inert in fixed mode.
    fixed_kappa = _criterion('fixed', kappa=7.5)
    total_kappa, comps_kappa = fixed_kappa(logits, target, distance_map=distance_map)
    assert torch.equal(total_kappa, total_second)
    for key in comps_kappa:
        assert torch.equal(comps_kappa[key], comps_second[key]), key

    # Weight 0 keeps the disabled target-preparation path and output keys.
    zero_default = SegmentationLoss(bce_weight=1.0, dice_weight=0.25,
                                    boundary_weight=0.01)
    zero_explicit = _criterion('fixed', kappa=3.0, cldice_weight=0.0)
    zero_total, zero_comps = zero_explicit(logits, target, distance_map=distance_map)
    ref_total, ref_comps = zero_default(logits, target, distance_map=distance_map)
    assert torch.equal(zero_total, ref_total)
    assert list(zero_comps) == list(ref_comps) == ['bce', 'dice', 'boundary']
    for key in zero_comps:
        assert torch.equal(zero_comps[key], ref_comps[key]), key
    assert zero_explicit.formula == zero_default.formula == \
        'total = 1*bce + 0.25*dice + 0.01*boundary  (eps=1e-06)'
    assert zero_explicit.need_distance_map == zero_default.need_distance_map
    assert zero_explicit._need_probs == zero_default._need_probs


# ---------------------------------------------------------------------------
# 2. Adaptive is deterministic given the same seed and input sequence
# ---------------------------------------------------------------------------

def test_2_adaptive_determinism():
    batches = []
    for seed in (0, 1, 2):
        logits, target = _synthetic_batch(3, 40, 56, seed=seed)
        batches.append((logits, target, signed_distance_map(target)))

    def run():
        torch.manual_seed(0)
        criterion = _criterion('adaptive', kappa=1.5)
        records = []
        for logits, target, distance_map in batches:
            state = torch.get_rng_state().clone()
            total, comps = criterion(logits, target, distance_map=distance_map)
            assert torch.equal(torch.get_rng_state(), state), \
                'adaptive clDice forward consumed torch RNG'
            assert 'cldice_w_eff' in comps
            records.append((total.detach(), comps['cldice'].clone(),
                            comps['cldice_w_eff'].clone()))
        return criterion, records

    criterion_a, records_a = run()
    criterion_b, records_b = run()
    for (total_a, cld_a, w_a), (total_b, cld_b, w_b) in zip(records_a, records_b):
        assert torch.equal(total_a, total_b)
        assert torch.equal(cld_a, cld_b)
        assert torch.equal(w_a, w_b)
    assert torch.equal(criterion_a._cldice_similarity_ema,
                       criterion_b._cldice_similarity_ema)

    # Determinism does not depend on the ambient generator: a different seed
    # before construction yields the same sequence.
    torch.manual_seed(1234)
    criterion_c = _criterion('adaptive', kappa=1.5)
    for logits, target, distance_map in batches:
        total_c, comps_c = criterion_c(logits, target, distance_map=distance_map)
    total_a, _, w_a = records_a[-1]
    assert torch.equal(total_c.detach(), total_a)
    assert torch.equal(comps_c['cldice_w_eff'], w_a)


# ---------------------------------------------------------------------------
# 3. Bounds, poor/good direction, and kappa=0 == fixed
# ---------------------------------------------------------------------------

def test_3_bounds_direction_and_kappa_zero():
    logits, target = _synthetic_batch(3, 48, 64, seed=5)
    distance_map = signed_distance_map(target)
    good = _good_logits(target)
    bad = _bad_logits(target)

    # Extreme kappa must clamp at 2 * w0 even for maximally poor topology.
    clamped = _criterion('adaptive', kappa=10.0)
    bound_weights = []
    for _ in range(3):
        _, comps = clamped(bad, target, distance_map=distance_map)
        bound_weights.append(float(comps['cldice_w_eff']))
    for weight in bound_weights:
        assert 0.0 <= weight <= TWO_W0 + 1e-6, weight
    assert abs(bound_weights[-1] - TWO_W0) < 1e-6, bound_weights

    # EMA/weight direction: poor topology raises the weight, good topology
    # relaxes it (kappa=1 keeps the intermediate values off the clamp).
    criterion = _criterion('adaptive', kappa=1.0)
    sequence = [good, bad, bad, bad, good]
    weights = []
    emas = []
    for logits in sequence:
        _, comps = criterion(logits, target, distance_map=distance_map)
        weights.append(float(comps['cldice_w_eff']))
        emas.append(float(criterion._cldice_similarity_ema))
        assert 0.0 <= weights[-1] <= TWO_W0 + 1e-6, weights[-1]
    assert weights[1] > weights[0], weights
    assert weights[2] > weights[1], weights
    assert weights[3] > weights[2], weights
    assert weights[4] < weights[3], weights
    assert emas[3] < emas[0]
    assert emas[4] > emas[3]
    assert CLDICE_WEIGHT - 1e-6 <= weights[0] <= TWO_W0 + 1e-6

    # kappa=0 makes adaptive numerically identical to fixed (term values).
    fixed = _criterion('fixed')
    adaptive_zero = _criterion('adaptive', kappa=0.0)
    fixed_total, fixed_comps = fixed(logits, target, distance_map=distance_map)
    adaptive_total, adaptive_comps = adaptive_zero(
        logits, target, distance_map=distance_map)
    assert torch.equal(adaptive_total, fixed_total)
    assert torch.equal(adaptive_comps['cldice'], fixed_comps['cldice'])
    assert torch.allclose(adaptive_comps['cldice_w_eff'],
                          torch.tensor(CLDICE_WEIGHT), rtol=0.0, atol=1e-7)
    assert abs(float(adaptive_comps['cldice_w_eff']) - CLDICE_WEIGHT) < 1e-7


# ---------------------------------------------------------------------------
# 4. Validation: mode, kappa, and adaptive/weight interaction
# ---------------------------------------------------------------------------

def test_4_validation():
    for mode in ('cycle', 'ADAPTIVE', '', None):
        _expect_value_error(lambda mode=mode: _criterion(mode), 'mode={!r}'.format(mode))

    for kappa in (float('nan'), float('inf'), float('-inf'), -0.1):
        _expect_value_error(lambda kappa=kappa: _criterion('adaptive', kappa=kappa),
                            'kappa={!r}'.format(kappa))
        _expect_value_error(lambda kappa=kappa: _criterion('fixed', kappa=kappa),
                            'fixed kappa={!r}'.format(kappa))

    _expect_value_error(lambda: _criterion('adaptive', cldice_weight=0.0),
                        'adaptive with zero cldice weight')
    _expect_value_error(lambda: _criterion('adaptive', cldice_weight=-0.1),
                        'adaptive with negative cldice weight')
    _expect_value_error(
        lambda: build_segmentation_loss(types.SimpleNamespace(
            loss_bce_weight=1.0, loss_dice_weight=0.25,
            loss_cldice_weight=0.0, loss_boundary_weight=0.01,
            loss_cldice_iters=10, loss_cldice_mode='adaptive',
            loss_cldice_kappa=1.0)),
        'build_segmentation_loss adaptive without clDice weight')

    # Fixed mode with a disabled clDice term remains legal for old configs.
    zero = _criterion('fixed', cldice_weight=0.0)
    assert zero.cldice_mode == 'fixed'
    assert zero.cldice_kappa == 1.0


# ---------------------------------------------------------------------------
# 5. Config round trip and old-config resolution
# ---------------------------------------------------------------------------

def _adaptive_args():
    import train_cyclical
    return train_cyclical.parser.parse_args([
        '--csv_train', 'data/DRIVE/train.csv',
        '--loss_bce_weight', '1.0',
        '--loss_dice_weight', '0.25',
        '--loss_cldice_weight', '0.2',
        '--loss_boundary_weight', '0.01',
        '--loss_cldice_iters', '10',
        '--loss_cldice_mode', 'adaptive',
        '--loss_cldice_kappa', '2.5',
    ])


def test_5_config_round_trip():
    import train_cyclical

    args = _adaptive_args()
    assert args.loss_cldice_mode == 'adaptive'
    assert args.loss_cldice_kappa == 2.5
    criterion = build_segmentation_loss(args)
    assert criterion.cldice_mode == 'adaptive'
    assert criterion.cldice_kappa == 2.5
    assert 'adaptive kappa=2.5, ema_alpha=0.9' in criterion.formula

    with tempfile.TemporaryDirectory() as tmp:
        config_path = os.path.join(tmp, 'config.cfg')
        train_cyclical.write_training_config(args, config_path)
        with open(config_path) as handle:
            serialized = json.load(handle)
    assert serialized['loss_cldice_mode'] == 'adaptive'
    assert serialized['loss_cldice_kappa'] == 2.5
    restored = build_segmentation_loss(types.SimpleNamespace(**serialized))
    assert restored.cldice_mode == criterion.cldice_mode
    assert restored.cldice_kappa == criterion.cldice_kappa
    assert restored.weights == criterion.weights
    assert restored.formula == criterion.formula

    logits, target = _synthetic_batch(2, 40, 56, seed=9)
    distance_map = signed_distance_map(target)
    total_a, comps_a = criterion(logits, target, distance_map=distance_map)
    total_b, comps_b = restored(logits, target, distance_map=distance_map)
    assert torch.equal(total_a, total_b)
    assert torch.equal(comps_a['cldice_w_eff'], comps_b['cldice_w_eff'])

    # A config that predates the new keys resolves to fixed / kappa 1.0.
    old = build_segmentation_loss(types.SimpleNamespace(
        loss_bce_weight=1.0, loss_dice_weight=0.25,
        loss_cldice_weight=CLDICE_WEIGHT, loss_boundary_weight=0.01,
        loss_cldice_iters=10))
    assert old.cldice_mode == 'fixed'
    assert old.cldice_kappa == 1.0
    assert old.formula == FIXED_FORMULA

    # Loss keys never reach model reconstruction.
    from models.get_model import get_arch_options
    base = {'model_name': 'wnet'}
    with_loss = dict(base, loss_cldice_mode='adaptive', loss_cldice_kappa=2.5,
                     loss_cldice_weight=CLDICE_WEIGHT, loss_bce_weight=1.0,
                     loss_dice_weight=0.25, loss_boundary_weight=0.01)
    assert get_arch_options(base) == get_arch_options(with_loss)


# ---------------------------------------------------------------------------
# 6. Validation does not advance the EMA; one-step CPU synthetic smoke
# ---------------------------------------------------------------------------

def test_6_eval_freeze_and_cpu_smoke():
    from torch.utils.data import DataLoader, TensorDataset
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from models.get_model import get_arch
    import train_cyclical

    torch.manual_seed(0)
    model = get_arch('wnet')
    criterion = _criterion('adaptive', kappa=1.0)
    assert len(list(criterion.parameters())) == 0
    assert len(criterion.state_dict()) == 0

    images = torch.rand(2, 3, 64, 64)
    targets = torch.stack([_synthetic_batch(1, 64, 64, seed=i)[1][0, 0]
                           for i in range(2)])
    distance_maps = signed_distance_map(targets.unsqueeze(1))
    loader = DataLoader(TensorDataset(images, targets, distance_maps),
                        batch_size=2)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=4)
    _, _, train_loss, _, train_comps = train_cyclical.run_one_epoch(
        loader, model, criterion, optimizer=optimizer, scheduler=scheduler,
        assess=True)
    assert math.isfinite(train_loss)
    assert set(train_comps) == {
        'bce', 'dice', 'cldice', 'cldice_w_eff', 'boundary'}
    assert all(math.isfinite(value) for value in train_comps.values())
    # wnet evaluates the criterion per head, so the logged sum is bounded by
    # 2 * 2 * w0 (two heads, each clamped at twice the clDice weight).
    assert 0.0 <= train_comps['cldice_w_eff'] <= 4.0 * CLDICE_WEIGHT + 1e-9
    assert criterion.training is True

    ema_after_train = criterion._cldice_similarity_ema.clone()
    _, _, val_loss, _, val_comps = train_cyclical.run_one_epoch(
        loader, model, criterion, assess=True)
    assert math.isfinite(val_loss)
    assert criterion.training is False
    assert torch.equal(criterion._cldice_similarity_ema, ema_after_train), \
        'validation forward advanced the adaptive EMA'
    assert set(val_comps) == set(train_comps)

    # With frozen EMA both heads use the same weight, so the logged value is
    # exactly twice the clamped effective weight.
    ema_value = float(ema_after_train)
    expected = 2.0 * min(max(CLDICE_WEIGHT * (1.0 + 1.0 * (1.0 - ema_value)),
                             0.0), TWO_W0)
    assert abs(val_comps['cldice_w_eff'] - expected) < 1e-6, \
        (val_comps['cldice_w_eff'], expected)
    assert CLDICE_ADAPTIVE_EMA_ALPHA == 0.9


# ---------------------------------------------------------------------------

SECTIONS = [
    ('1 fixed-mode identity', test_1_fixed_mode_identity),
    ('2 adaptive determinism', test_2_adaptive_determinism),
    ('3 bounds/direction/kappa-zero', test_3_bounds_direction_and_kappa_zero),
    ('4 validation', test_4_validation),
    ('5 config round trip', test_5_config_round_trip),
    ('6 eval freeze + CPU smoke', test_6_eval_freeze_and_cpu_smoke),
]


def main():
    failed = 0
    for name, fn in SECTIONS:
        try:
            fn()
            print('[PASS] {}'.format(name))
        except Exception:
            failed += 1
            print('[FAIL] {}'.format(name))
            traceback.print_exc()
    if failed:
        print('\n{} section(s) failed'.format(failed))
        sys.exit(1)
    print('\nall sections passed')
    sys.exit(0)


if __name__ == '__main__':
    main()
