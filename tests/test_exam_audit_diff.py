"""Unit tests for exam_audit_diff module."""

from __future__ import annotations

import unittest

from welder_bay_match.academy_policy_wal import FrozenBatchError, PolicyRuleSnapshot
from welder_bay_match.exam_audit_diff import WelderBayMatchCoordinator
from welder_bay_match.exam_slot_intake import ExamSlotTicket, WindowPolicy


class TestExamAuditDiff(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = WelderBayMatchCoordinator(db_path=":memory:")
        self.window = WindowPolicy(window_start_ms=10_000, window_end_ms=30_000, late_grace_ms=5_000)

    def tearDown(self) -> None:
        self.coord.close()

    @staticmethod
    def _tickets(prefix: str = "T") -> list[ExamSlotTicket]:
        return [
            ExamSlotTicket(f"{prefix}-1", "CTR-EAST", "BAY-01", "Q235-12MM", "EXM-1", 15_000, 65.0, 12.0, 120.0, 0.5, 0.8),
            ExamSlotTicket(f"{prefix}-2", "CTR-NORTH", "BAY-02", "16MnR-26MM", "EXM-2", 18_000, 72.0, 26.0, 200.0, 0.6, 0.7),
            ExamSlotTicket(f"{prefix}-3", "CTR-SOUTH", "BAY-03", "Q345-10MM", "EXM-3", 20_000, 55.0, 10.0, 2100.0, 0.4, 0.6),
        ]

    def test_end_to_end_batch_commits_and_reconciles_parity(self) -> None:
        diff = self.coord.process_batch("B-1", self._tickets(), self.window, policy_version="v1", base_revision=1, micro_batch_size=2)
        self.assertTrue(diff.commit_allowed)
        self.assertTrue(diff.step_applied)
        self.assertTrue(diff.micro_full_parity_match)
        self.assertEqual(diff.quarantined_count, 1)
        self.assertEqual(diff.heavy_tail_preserved_count, 1)
        self.assertEqual(diff.resulting_revision, 2)
        self.assertTrue(len(diff.top_ranked_slots) >= 2)

    def test_stale_policy_version_blocks_commit_without_mutating_state(self) -> None:
        self.coord.publish_policy(PolicyRuleSnapshot(policy_version="v2", base_lr=0.07))
        pre_state = self.coord.academy_state()
        diff = self.coord.process_batch("B-OLD", self._tickets(), self.window, policy_version="v1", base_revision=1)
        post_state = self.coord.academy_state()
        self.assertFalse(diff.commit_allowed)
        self.assertIn("stale_policy_version", diff.block_reason or "")
        self.assertEqual(pre_state.weights, post_state.weights)
        self.assertEqual(pre_state.revision, post_state.revision)

    def test_rollback_and_retraction_freeze_stale_batches(self) -> None:
        self.coord.publish_policy(PolicyRuleSnapshot(policy_version="v2", base_lr=0.07))
        state_v2 = self.coord.academy_state()
        self.coord.process_batch("B-V2", self._tickets("V2"), self.window, policy_version="v2", base_revision=state_v2.revision)
        rb = self.coord.rollback_policy("v1", retract_batch_ids=("B-RETRACT",), reason="audit_rollback")
        self.assertIn("B-V2", rb["frozen_batches"])
        self.assertIn("B-RETRACT", rb["frozen_batches"])

        with self.assertRaises(FrozenBatchError):
            self.coord.process_batch("B-RETRACT", self._tickets("RET"), self.window)

    def test_retract_batch_blocks_future_submission_and_logs_audit(self) -> None:
        self.coord.retract_batch("B-LATE-01", reason="sensor_malfunction")
        with self.assertRaises(FrozenBatchError):
            self.coord.process_batch("B-LATE-01", self._tickets("LATE"), self.window)
        report = self.coord.audit_report(limit=10)
        events = [item["event_type"] for item in report["entries"]]
        self.assertIn("BATCH_FROZEN", events)
        self.assertIn("COMMIT_BLOCKED", events)

    def test_idempotent_batch_replay_returns_same_reconciliation(self) -> None:
        tickets = self._tickets("IDEMP")
        first = self.coord.process_batch("B-IDEMP", tickets, self.window, policy_version="v1", base_revision=1)
        second = self.coord.process_batch("B-IDEMP", tickets, self.window, policy_version="v1", base_revision=1)
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(first.post_weights, second.post_weights)
        self.assertEqual(first.resulting_revision, second.resulting_revision)
