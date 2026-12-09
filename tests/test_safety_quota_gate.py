"""Unit tests for safety_quota_gate module."""

from __future__ import annotations

from decimal import Decimal
import unittest

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_pad_norm import BoothNormalizer
from welder_bay_match.exam_slot_intake import ExamSlotTicket
from welder_bay_match.safety_quota_gate import SafetyQuotaGate
from welder_bay_match.schedule_grad_step import ScheduleGradStepper


class TestSafetyQuotaGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PolicyRuleSnapshot()
        self.normalizer = BoothNormalizer()
        self.gate = SafetyQuotaGate()
        self.stepper = ScheduleGradStepper()
        self.weights = ("0.25", "0.25", "-0.25", "-0.25")

    def test_timeout_and_examiner_overload_quarantined(self) -> None:
        tickets = [
            ExamSlotTicket("OK-1", "CTR-E", "BAY-1", "Q235", "EXM-1", 10_000, 50.0, 12.0, 300.0, 0.5, 0.7),
            ExamSlotTicket("TO-1", "CTR-E", "BAY-2", "Q235", "EXM-2", 10_000, 50.0, 12.0, 2400.0, 0.5, 0.7),
            ExamSlotTicket("OV-1", "CTR-E", "BAY-3", "Q235", "EXM-3", 10_000, 50.0, 12.0, 300.0, 1.5, 0.7),
            ExamSlotTicket("LOW-1", "CTR-E", "BAY-4", "Q235", "EXM-4", 10_000, 0.2, 12.0, 300.0, 0.5, 0.7),
        ]
        norm = self.normalizer.normalize_batch(tickets, self.policy)
        screen = self.gate.screen_samples(norm.samples, self.policy)
        self.assertEqual(screen.active_count, 1)
        self.assertEqual(len(screen.quarantined_slots), 3)
        reasons = {q.slot_id: q.reason for q in screen.quarantined_slots}
        self.assertEqual(reasons["TO-1"], "timeout_exceeded")
        self.assertEqual(reasons["OV-1"], "examiner_overload")
        self.assertEqual(reasons["LOW-1"], "insufficient_bay_capacity")

    def test_heavy_tail_coupon_and_elevated_load_preserved_with_downweight(self) -> None:
        tickets = [
            ExamSlotTicket("HVY-1", "CTR-E", "BAY-1", "16MnR-28MM", "EXM-1", 10_000, 60.0, 28.0, 300.0, 0.5, 0.8, 2.0),
            ExamSlotTicket("ELV-1", "CTR-E", "BAY-2", "Q235-12MM", "EXM-2", 10_000, 60.0, 12.0, 300.0, 1.0, 0.8, 1.0),
        ]
        norm = self.normalizer.normalize_batch(tickets, self.policy)
        screen = self.gate.screen_samples(norm.samples, self.policy)
        self.assertEqual(screen.active_count, 2)
        self.assertEqual(len(screen.quarantined_slots), 0)
        self.assertEqual(len(screen.downweighted_slots), 2)
        self.assertEqual(screen.screened_samples[0].effective_weight, Decimal("1.30"))

    def test_stale_policy_version_blocks_commit_without_mutating_state(self) -> None:
        tickets = [ExamSlotTicket("OK-1", "CTR-E", "BAY-1", "Q235", "EXM-1", 10_000, 60.0, 12.0, 300.0, 0.5, 0.8)]
        norm = self.normalizer.normalize_batch(tickets, self.policy)
        screen = self.gate.screen_samples(norm.samples, self.policy)
        outcome = self.stepper.accumulate_and_step([screen.screened_samples], self.weights, 0, self.policy)
        active_v2 = PolicyRuleSnapshot(policy_version="v2", revision=3)
        decision = self.gate.evaluate_commit_gate("B-STALE", "v1", 1, active_v2, frozenset(), outcome, screen)
        self.assertFalse(decision.commit_allowed)
        self.assertIn("stale_policy_version", decision.block_reason or "")

    def test_frozen_batch_blocked_at_commit_gate(self) -> None:
        tickets = [ExamSlotTicket("OK-1", "CTR-E", "BAY-1", "Q235", "EXM-1", 10_000, 60.0, 12.0, 300.0, 0.5, 0.8)]
        norm = self.normalizer.normalize_batch(tickets, self.policy)
        screen = self.gate.screen_samples(norm.samples, self.policy)
        outcome = self.stepper.accumulate_and_step([screen.screened_samples], self.weights, 0, self.policy)
        decision = self.gate.evaluate_commit_gate("B-FRZ", "v1", 1, self.policy, frozenset({"B-FRZ"}), outcome, screen)
        self.assertFalse(decision.commit_allowed)
        self.assertEqual(decision.block_reason, "batch_frozen_by_rollback_or_retraction")

    def test_parity_failure_blocks_commit(self) -> None:
        tickets = [ExamSlotTicket("OK-1", "CTR-E", "BAY-1", "Q235", "EXM-1", 10_000, 60.0, 12.0, 300.0, 0.5, 0.8)]
        norm = self.normalizer.normalize_batch(tickets, self.policy)
        screen = self.gate.screen_samples(norm.samples, self.policy)
        outcome = self.stepper.accumulate_and_step([screen.screened_samples], self.weights, 0, self.policy)
        decision = self.gate.evaluate_commit_gate("B-OK", "v1", 1, self.policy, frozenset(), outcome, screen, parity_verified=False)
        self.assertFalse(decision.commit_allowed)
        self.assertEqual(decision.block_reason, "parity_or_weight_integrity_failed")
