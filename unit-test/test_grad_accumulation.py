"""Gradient-accumulation group semantics (ticket 53 fix 1).

Covers:
(a) Review A's four-microbatch / divisor-two alignment (groups [0,1] + [2,3],
    not the historical [0] + [1,2] with batch 3 left pending);
(b) zero pending gradients after every epoch end (all L/G combinations);
(c) grad_acc_steps=0 is bit-for-bit the historical per-batch step;
(d) one optimizer step per complete group plus one flushed partial group,
    matching resolve_optimizer_budget's ceil(L / (grad_acc_steps+1));
(e) the LR schedule advances exactly once per real optimizer update for
    BOTH schedulers (canonical alignment-pass semantics), including the
    epoch-end partial flush;
(f) (covered by (e)) per-real-update cadence at any grad_acc_steps;
(g) an epoch-end partial group is flush-stepped with its loss scaled to its
    fraction of a full group (per-microbatch loss/(grad_acc_steps+1));
(h) save/reload at an epoch boundary whose epochs end in a flushed partial
    group (non-even L=5, G=2) resumes on the identical trajectory (no
    leaked gradients across the boundary).

Run:
    python -m pytest unit-test/test_grad_accumulation.py -q
"""

import os
import sys
import tempfile
import unittest

import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import train_cyclical as tc
from utils.model_saving_loading import load_model, save_model


class RecordingCriterion(nn.Module):
    """MSE criterion that records the batch id embedded in the target."""

    need_distance_map = False

    def __init__(self):
        super().__init__()
        self.batch_ids = []

    def forward(self, logits, tgt, distance_map=None):
        self.batch_ids.append(int(round(float(tgt.flatten()[0]))))
        loss = ((logits - tgt) ** 2).mean()
        return loss, {"mse": loss.detach()}


class StepCountingSGD(torch.optim.SGD):
    """SGD that records which batches contributed to each optimizer step."""

    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.step_calls = 0
        self.step_groups = []
        self.step_grads = []
        self.id_source = None

    def step(self, closure=None):
        self.step_calls += 1
        ids = list(self.id_source.batch_ids) if self.id_source is not None else []
        if self.id_source is not None:
            self.id_source.batch_ids.clear()
        self.step_groups.append(ids)
        self.step_grads.append(
            [
                p.grad.detach().clone() if p.grad is not None else None
                for group in self.param_groups
                for p in group["params"]
            ]
        )
        return super().step(closure)


class CountingScheduler:
    """Minimal scheduler stub; kind selects run_one_epoch's damped branch."""

    def __init__(self, kind="cosine"):
        self.kind = kind
        self.steps = 0

    def step(self):
        self.steps += 1


INIT_WEIGHT = torch.tensor([[0.3, -0.2]])


class TinyModel(nn.Module):
    n_classes = 1

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.fc.weight.copy_(INIT_WEIGHT)

    def forward(self, x):
        return self.fc(x)


def make_batches(n, start=0):
    batches = []
    for i in range(start, start + n):
        x = torch.tensor([[1.0, 0.1 * i]])
        y = torch.tensor([float(i)])
        batches.append((x, y))
    return batches


def make_harness(grad_acc_steps, kind="cosine", lr=0.1):
    model = TinyModel()
    criterion = RecordingCriterion()
    optimizer = StepCountingSGD(model.parameters(), lr=lr)
    optimizer.id_source = criterion
    scheduler = CountingScheduler(kind=kind)
    return model, criterion, optimizer, scheduler


def run_epoch(n_batches, grad_acc_steps, start=0, kind="cosine"):
    model, criterion, optimizer, scheduler = make_harness(grad_acc_steps, kind)
    tc.run_one_epoch(
        make_batches(n_batches, start),
        model,
        criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        grad_acc_steps=grad_acc_steps,
    )
    return model, criterion, optimizer, scheduler


class TestGroupAlignment(unittest.TestCase):
    def test_review_a_four_microbatch_divisor_two(self):
        # 4 microbatches, grad_acc_steps=1 -> groups of 2: [0, 1] and [2, 3].
        model, criterion, optimizer, scheduler = run_epoch(4, 1)
        self.assertEqual(optimizer.step_groups, [[0, 1], [2, 3]])

    def test_complete_groups_only_no_trailing_partial(self):
        model, criterion, optimizer, scheduler = run_epoch(6, 2)
        self.assertEqual(optimizer.step_groups, [[0, 1, 2], [3, 4, 5]])

    def test_trailing_partial_group_is_flushed(self):
        model, criterion, optimizer, scheduler = run_epoch(5, 2)
        self.assertEqual(optimizer.step_groups, [[0, 1, 2], [3, 4]])

    def test_grad_acc_zero_steps_every_batch(self):
        model, criterion, optimizer, scheduler = run_epoch(3, 0)
        self.assertEqual(optimizer.step_groups, [[0], [1], [2]])
        self.assertEqual(scheduler.steps, 3)


class TestNoPendingGradients(unittest.TestCase):
    def test_zero_pending_gradients_after_epoch_end(self):
        for n_batches in (1, 2, 3, 4, 5, 7):
            for grad_acc_steps in (0, 1, 2, 3):
                model, criterion, optimizer, scheduler = run_epoch(
                    n_batches, grad_acc_steps
                )
                for p in model.parameters():
                    self.assertTrue(
                        p.grad is None or int(torch.count_nonzero(p.grad)) == 0,
                        msg="pending grads after epoch L={} g={}".format(
                            n_batches, grad_acc_steps
                        ),
                    )


class TestBudgetAndSchedulerAlignment(unittest.TestCase):
    def test_update_count_matches_resolve_optimizer_budget(self):
        for n_batches in range(1, 9):
            for grad_acc_steps in (0, 1, 2, 3):
                model, criterion, optimizer, scheduler = run_epoch(
                    n_batches, grad_acc_steps
                )
                updates_per_epoch, total_updates, _ = tc.resolve_optimizer_budget(
                    n_batches, grad_acc_steps, [1], 0
                )
                self.assertEqual(
                    optimizer.step_calls, updates_per_epoch,
                    msg="L={} g={}".format(n_batches, grad_acc_steps),
                )
                self.assertEqual(total_updates, updates_per_epoch)

    def test_damped_scheduler_steps_once_per_optimizer_update(self):
        model, criterion, optimizer, scheduler = run_epoch(
            5, 1, kind="damped_cosine"
        )
        self.assertEqual(optimizer.step_calls, 3)
        self.assertEqual(scheduler.steps, optimizer.step_calls)

    def test_scheduler_steps_once_per_real_optimizer_update(self):
        # Canonical cadence (alignment pass): scheduler.step() exactly once
        # per real optimizer update for BOTH schedulers, at complete-group
        # steps and at the epoch-end flush (2 + 2 + 1 microbatches -> 3
        # optimizer updates for L=5, g=1).
        for kind in ("cosine", "damped_cosine"):
            model, criterion, optimizer, scheduler = run_epoch(5, 1, kind=kind)
            self.assertEqual(optimizer.step_calls, 3, msg=kind)
            self.assertEqual(scheduler.steps, 3, msg=kind)


class TestPartialGroupScaling(unittest.TestCase):
    def test_flush_scales_partial_group_to_its_fraction(self):
        # L=2 microbatches of a 3-microbatch group (grad_acc_steps=2): the
        # flush step must carry (g0 + g1) / 3 -- each microbatch weighted by
        # 1/(grad_acc_steps+1), i.e. the group's fraction (2/3) of a full
        # group's mean gradient.
        batches = make_batches(2)
        model, criterion, optimizer, scheduler = make_harness(2)
        tc.run_one_epoch(
            batches, model, criterion,
            optimizer=optimizer, scheduler=scheduler, grad_acc_steps=2,
        )
        self.assertEqual(optimizer.step_calls, 1)
        self.assertEqual(optimizer.step_groups, [[0, 1]])

        expected = torch.zeros_like(INIT_WEIGHT)
        for x, y in batches:
            w = nn.Parameter(INIT_WEIGHT.clone())
            loss = ((x @ w.t() - y.unsqueeze(1)) ** 2).mean()
            (loss / 3.0).backward()
            expected += w.grad.detach()
        self.assertTrue(
            torch.allclose(optimizer.step_grads[0][0], expected, atol=1e-7),
            msg="flush grad {} != expected {}".format(
                optimizer.step_grads[0][0], expected
            ),
        )


class TestResumeBehavior(unittest.TestCase):
    def test_resume_at_epoch_boundary_matches_uninterrupted(self):
        # Non-even division (review finding F-5): L=5 microbatches with G=2
        # ends each epoch in a flushed partial group ([0,1], [2,3], [4]), so
        # the resume boundary exercises the flush path.
        batches_1 = make_batches(5)
        batches_2 = make_batches(5, start=5)

        model_c, criterion_c, optimizer_c, scheduler_c = make_harness(1)
        tc.run_one_epoch(
            batches_1, model_c, criterion_c,
            optimizer=optimizer_c, scheduler=scheduler_c, grad_acc_steps=1,
        )
        tc.run_one_epoch(
            batches_2, model_c, criterion_c,
            optimizer=optimizer_c, scheduler=scheduler_c, grad_acc_steps=1,
        )

        model_a, criterion_a, optimizer_a, scheduler_a = make_harness(1)
        tc.run_one_epoch(
            batches_1, model_a, criterion_a,
            optimizer=optimizer_a, scheduler=scheduler_a, grad_acc_steps=1,
        )
        with tempfile.TemporaryDirectory(prefix="lwnet_gradacc_resume_") as tmp:
            save_model(tmp, model_a, optimizer_a, stats={"epoch": 1})
            model_b = TinyModel()
            optimizer_b = StepCountingSGD(model_b.parameters(), lr=0.1)
            model_b, stats, optimizer_state = load_model(
                model_b, tmp, with_opt=True
            )
            optimizer_b.load_state_dict(optimizer_state)
            optimizer_b.id_source = RecordingCriterion()
            scheduler_b = CountingScheduler()
            tc.run_one_epoch(
                batches_2, model_b, optimizer_b.id_source,
                optimizer=optimizer_b, scheduler=scheduler_b, grad_acc_steps=1,
            )

        for (name, p_b), (_, p_c) in zip(
            model_b.state_dict().items(), model_c.state_dict().items()
        ):
            self.assertTrue(
                torch.equal(p_b, p_c),
                msg="resumed {} diverged from uninterrupted run".format(name),
            )


if __name__ == "__main__":
    unittest.main()
