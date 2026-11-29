"""Ticket 53 fix 1: gradient-accumulation group alignment in ``run_one_epoch``.

Semantics under test (ticket 53 item 1):

* microbatches are accumulated in complete groups of ``grad_acc_steps + 1``;
* exactly one optimizer step per complete group;
* if the epoch ends mid-group, the partial group is flushed with its loss
  scaled by the fraction of a full group (m / (grad_acc_steps + 1));
* no gradients survive the epoch boundary;
* ``grad_acc_steps = 0`` keeps the historical step-every-batch behavior;
* the LR schedule advances once per real optimizer update and
  ``resolve_optimizer_budget`` matches the observed update count.

Review A's fixture: four microbatches with a divisor of two
(``grad_acc_steps=1``) must step on microbatches {1,2} then {3,4}.  The old
loop stepped on microbatch 1 alone, then {2,3}, and left microbatch 4
pending across the epoch boundary.

CPU-only synthetic tensors; no dataset or training run required.
"""

import os
import sys
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train_cyclical import resolve_optimizer_budget, run_one_epoch  # noqa: E402


class TinyModel(torch.nn.Module):
    """One-parameter model with a shared forward counter."""

    n_classes = 1

    def __init__(self, counter):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(0.5))
        self.counter = counter

    def forward(self, x):
        self.counter['forwards'] += 1
        return self.w * x


class ToyCriterion(torch.nn.Module):
    """Deterministic linear loss with the SegmentationLoss call signature.

    ``logits.mean()`` has a parameter-state-independent gradient, so gradient
    ratios across optimizer steps are exactly the loss-scaling ratios.
    """

    need_distance_map = False

    def forward(self, logits, target, distance_map=None):
        loss = logits.mean()
        return loss, {'toy': loss.detach()}


class CountingSGD(torch.optim.SGD):
    """SGD recording (forward_count, grads, param deltas) per step."""

    def __init__(self, params, counter, **kwargs):
        super().__init__(params, **kwargs)
        self.counter = counter
        self.step_boundaries = []
        self.deltas = []
        self.grads_at_step = []

    def step(self, closure=None):
        self.step_boundaries.append(self.counter['forwards'])
        self.grads_at_step.append(
            [None if p.grad is None else p.grad.detach().clone()
             for group in self.param_groups for p in group['params']])
        before = [p.detach().clone() for group in self.param_groups for p in group['params']]
        result = super().step(closure)
        after = [p.detach().clone() for group in self.param_groups for p in group['params']]
        self.deltas.append([float(a - b) for a, b in zip(after, before)])
        return result


class CountingScheduler:
    """Wrapper recording scheduler.step() calls without changing behavior."""

    def __init__(self, inner):
        self.inner = inner
        self.step_calls = 0

    def step(self, *args, **kwargs):
        self.step_calls += 1
        return self.inner.step(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _loader(n_microbatches, identical=False, size=4):
    generator = torch.Generator().manual_seed(0)
    images = torch.rand(n_microbatches, 1, size, size, generator=generator)
    targets = torch.rand(n_microbatches, 1, size, size, generator=generator)
    if identical:
        images = images[:1].repeat(n_microbatches, 1, 1, 1)
        targets = targets[:1].repeat(n_microbatches, 1, 1, 1)
    return DataLoader(TensorDataset(images, targets), batch_size=1)


def _setup(n_microbatches, grad_acc_steps, lr=1.0, identical=False):
    counter = {'forwards': 0}
    model = TinyModel(counter)
    criterion = ToyCriterion()
    optimizer = CountingSGD(model.parameters(), counter, lr=lr)
    scheduler = CountingScheduler(
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10))
    loader = _loader(n_microbatches, identical=identical)
    return model, criterion, optimizer, scheduler, loader


def _grads_are_clear(model):
    for p in model.parameters():
        if p.grad is not None and not bool((p.grad == 0).all()):
            return False
    return True


class GradAccumGroupAlignmentTests(unittest.TestCase):
    def test_group_alignment_four_microbatches_divisor_two(self):
        # Review A's exact fixture: 4 microbatches, grad_acc_steps=1 -> groups
        # of 2: step after microbatches 2 and 4 (1-based), never 1 alone.
        model, criterion, optimizer, scheduler, loader = _setup(4, 1)
        run_one_epoch(loader, model, criterion, optimizer=optimizer,
                      scheduler=scheduler, grad_acc_steps=1)
        self.assertEqual(optimizer.step_boundaries, [2, 4])
        self.assertEqual(len(optimizer.step_boundaries), 2)

    def test_partial_group_flushes_at_epoch_end(self):
        # 5 microbatches, groups of 2: complete groups {1,2}, {3,4} plus a
        # flushed partial group {5}.  Exactly 3 steps, none pending.
        model, criterion, optimizer, scheduler, loader = _setup(5, 1)
        run_one_epoch(loader, model, criterion, optimizer=optimizer,
                      scheduler=scheduler, grad_acc_steps=1)
        self.assertEqual(optimizer.step_boundaries, [2, 4, 5])
        self.assertTrue(_grads_are_clear(model),
                        'gradients survived the epoch boundary')

    def test_zero_pending_gradients_after_epoch_end(self):
        for n_microbatches in (1, 2, 3, 4, 5, 6, 7):
            with self.subTest(n=n_microbatches):
                model, criterion, optimizer, scheduler, loader = _setup(
                    n_microbatches, 2)
                run_one_epoch(loader, model, criterion, optimizer=optimizer,
                              scheduler=scheduler, grad_acc_steps=2)
                self.assertTrue(_grads_are_clear(model),
                                'pending gradients after {} microbatches'
                                .format(n_microbatches))
                expected = resolve_optimizer_budget(n_microbatches, 2, [1], 0)[0]
                self.assertEqual(len(optimizer.step_boundaries), expected)

    def test_partial_group_loss_scaled_by_fraction(self):
        # Identical microbatches, groups of 2: the complete-group step sees
        # (L/2 + L/2) -> gradient g; the flush step sees one microbatch at
        # L/2 -> gradient g/2, i.e. the partial group is scaled by exactly
        # its fraction 1/2 of the full group.  Measured on the gradients at
        # step time so the LR schedule cannot confound the comparison.
        model, criterion, optimizer, scheduler, loader = _setup(
            3, 1, lr=1.0, identical=True)
        run_one_epoch(loader, model, criterion, optimizer=optimizer,
                      scheduler=scheduler, grad_acc_steps=1)
        self.assertEqual(optimizer.step_boundaries, [2, 3])
        full_grad = float(optimizer.grads_at_step[0][0])
        flush_grad = float(optimizer.grads_at_step[1][0])
        self.assertNotEqual(full_grad, 0.0)
        self.assertNotEqual(flush_grad, 0.0)
        self.assertAlmostEqual(flush_grad, full_grad / 2.0, places=6)

    def test_grad_acc_zero_steps_every_batch_unchanged(self):
        # Historical behavior: grad_acc_steps=0 steps (and scheduler-steps)
        # every microbatch with the plain per-batch loss.
        counter = {'forwards': 0}
        model = TinyModel(counter)
        reference = TinyModel({'forwards': 0})
        reference.load_state_dict(model.state_dict())
        criterion = ToyCriterion()
        optimizer = CountingSGD(model.parameters(), counter, lr=0.1)
        scheduler = CountingScheduler(
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10))
        loader = _loader(4)
        run_one_epoch(loader, model, criterion, optimizer=optimizer,
                      scheduler=scheduler, grad_acc_steps=0)
        self.assertEqual(optimizer.step_boundaries, [1, 2, 3, 4])
        self.assertEqual(scheduler.step_calls, 4)

        ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        ref_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            ref_optimizer, T_max=10)
        for images, targets in loader:
            loss, _ = criterion(reference(images), targets.unsqueeze(1).float())
            loss.backward()
            ref_optimizer.step()
            ref_scheduler.step()
            ref_optimizer.zero_grad()
        self.assertTrue(torch.equal(model.w, reference.w),
                        'grad_acc_steps=0 trajectory changed')

    def test_scheduler_steps_match_optimizer_updates(self):
        # The LR schedule advances per real optimizer update (including the
        # epoch-end flush), for both the default cosine and damped cosine.
        for kind in ('cosine', 'damped'):
            for n_microbatches in (3, 4):
                with self.subTest(kind=kind, n=n_microbatches):
                    model, criterion, optimizer, scheduler, loader = _setup(
                        n_microbatches, 1)
                    if kind == 'damped':
                        from utils.schedulers import DampedCosineLRSchedule
                        scheduler = CountingScheduler(DampedCosineLRSchedule(
                            optimizer, total_updates=10, period=4, alpha=0.5,
                            d=1.0, lr_max=0.1, lr_min=0.0))
                        scheduler.kind = 'damped_cosine'
                    run_one_epoch(loader, model, criterion, optimizer=optimizer,
                                  scheduler=scheduler, grad_acc_steps=1)
                    self.assertEqual(scheduler.step_calls,
                                     len(optimizer.step_boundaries))
                    self.assertGreater(len(optimizer.step_boundaries), 0)

    def test_resume_epochs_repeat_alignment_without_leakage(self):
        # Two consecutive epochs (train_one_cycle zeroes only at cycle start):
        # each epoch must align its own groups and flush, and no epoch-1
        # gradients may leak into epoch 2.
        model, criterion, optimizer, scheduler, loader = _setup(4, 1)
        run_one_epoch(loader, model, criterion, optimizer=optimizer,
                      scheduler=scheduler, grad_acc_steps=1)
        self.assertTrue(_grads_are_clear(model))
        run_one_epoch(loader, model, criterion, optimizer=optimizer,
                      scheduler=scheduler, grad_acc_steps=1)
        self.assertTrue(_grads_are_clear(model))
        self.assertEqual(optimizer.step_boundaries, [2, 4, 6, 8])

    def test_resolve_optimizer_budget_matches_observed_updates(self):
        for n_microbatches, grad_acc_steps in (
                (4, 0), (7, 0), (4, 1), (5, 1), (2, 3), (6, 2), (1, 2)):
            with self.subTest(n=n_microbatches, g=grad_acc_steps):
                model, criterion, optimizer, scheduler, loader = _setup(
                    n_microbatches, grad_acc_steps)
                updates_per_epoch, total_updates, _ = resolve_optimizer_budget(
                    n_microbatches, grad_acc_steps, [1, 1], 0)
                self.assertEqual(total_updates, 2 * updates_per_epoch)
                run_one_epoch(loader, model, criterion, optimizer=optimizer,
                              scheduler=scheduler, grad_acc_steps=grad_acc_steps)
                self.assertEqual(len(optimizer.step_boundaries), updates_per_epoch)


if __name__ == '__main__':
    unittest.main()
