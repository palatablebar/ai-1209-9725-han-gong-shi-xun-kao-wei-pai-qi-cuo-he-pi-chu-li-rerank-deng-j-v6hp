"""Unit tests for schedule_grad_step module."""

from __future__ import annotations

from decimal import Decimal
import unittest

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_pad_norm import BoothNormalizer
from welder_bay_match.exam_slot_intake import ExamSlotTicket, SlotIntakeEngine
from welder_bay_match.schedule_grad_step import ScheduleGradStepper


class TestScheduleGradStep(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PolicyRuleSnapshot(base_lr=0.1, decay_gamma=0.9, max_grad_norm=0.5)
        self.intake = SlotIntakeEngine()
        self.normalizer = BoothNormalizer()
        self.stepper = ScheduleGradStepper()
        self.weights = ("0.25", "0.25", "-0.25", "-0.25")

    @staticmethod
    def _tickets() -> list[ExamSlotTicket]:
        return [
            ExamSlotTicket(f"W-{i}", "CTR-E", f"BAY-{i}", "Q235", "EXM-1", 10_000, 45.0 + i * 7, 10.0 + i, 120.0 + i * 20, 0.4 + i * 0.05, 0.8 - i * 0.1)
            for i in range(6)
        ]

    def test_all_padding_batch_produces_noop_step(self) -> None:
        pad = [
            ExamSlotTicket(f"PAD-{i}", "PAD", "PAD", "PAD", "PAD", 0, 9999.0, 99.0, 9999.0, 9.0, 99.0, 50.0, is_padding=True)
            for i in range(4)
        ]
        norm = self.normalizer.normalize_batch(pad, self.policy)
        out = self.stepper.accumulate_and_step([norm.samples], self.weights, step_index=3, policy=self.policy)
        self.assertFalse(out.step_applied)
        self.assertEqual(out.noop_reason, "empty_or_padding_only")
        self.assertEqual(out.updated_weights, self.weights)
        self.assertEqual(out.updated_step, 3)

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        tickets = self._tickets()
        full_norm = self.normalizer.normalize_batch(tickets, self.policy).samples
        full_out = self.stepper.accumulate_and_step([full_norm], self.weights, 0, self.policy)

        chunks = self.intake.partition_micro_batches(tickets, batch_size=2, pad_tail=True)
        mb_samples = [self.normalizer.normalize_batch(c, self.policy).samples for c in chunks]
        mb_out = self.stepper.accumulate_and_step(mb_samples, self.weights, 0, self.policy)

        self.assertTrue(full_out.step_applied)
        self.assertEqual(full_out.updated_weights, mb_out.updated_weights)
        self.assertEqual(full_out.reduction_digest, mb_out.reduction_digest)

    def test_gradient_norm_clipping_bounds_step_magnitude(self) -> None:
        extreme = [ExamSlotTicket("EXT-1", "CTR-E", "BAY-1", "Q235", "EXM-1", 10_000, 5000.0, 120.0, 500.0, 0.9, -20.0, 1.0)]
        norm = self.normalizer.normalize_batch(extreme, self.policy)
        out = self.stepper.accumulate_and_step([norm.samples], self.weights, 0, self.policy)
        self.assertTrue(out.was_clipped)
        self.assertEqual(out.clipped_grad_norm, Decimal(str(self.policy.max_grad_norm)))

    def test_step_decay_schedule_reduces_learning_rate(self) -> None:
        lr0 = self.stepper.effective_learning_rate(self.policy, 0)
        lr2 = self.stepper.effective_learning_rate(self.policy, 2)
        self.assertEqual(lr0, Decimal("0.1"))
        self.assertEqual(lr2, Decimal("0.081"))

    def test_score_samples_ranks_active_candidates_deterministically(self) -> None:
        tickets = self._tickets()
        norm = self.normalizer.normalize_batch(tickets, self.policy).samples
        ranked = self.stepper.score_samples(norm, self.weights, self.policy)
        self.assertEqual(len(ranked), 6)
        self.assertGreaterEqual(ranked[0].score, ranked[-1].score)
