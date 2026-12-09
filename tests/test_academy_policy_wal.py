"""Unit tests for academy_policy_wal module."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from welder_bay_match.academy_policy_wal import (
    AcademyPolicyStore,
    FrozenBatchError,
    PolicyConflictError,
    PolicyRuleSnapshot,
    StaleRevisionError,
)


class TestAcademyPolicyWal(unittest.TestCase):
    def test_bootstrap_and_publish_policy_increments_revision(self) -> None:
        store = AcademyPolicyStore(db_path=":memory:")
        try:
            p1 = store.active_policy()
            self.assertEqual(p1.policy_version, "v1")
            self.assertEqual(p1.revision, 1)
            ckpt = store.publish_policy(PolicyRuleSnapshot(policy_version="v2", base_lr=0.08))
            self.assertEqual(ckpt.policy_version, "v2")
            self.assertEqual(ckpt.revision, 2)
            self.assertEqual(store.active_policy().policy_version, "v2")
        finally:
            store.close()

    def test_idempotent_replay_deduplicates_and_conflict_raises(self) -> None:
        store = AcademyPolicyStore(db_path=":memory:")
        try:
            rec1 = store.commit_batch("B-1", "digest-a", "v1", 1, ("0.3", "0.2", "-0.2", "-0.3"), 1, "gd-1", {"k": 1})
            self.assertFalse(rec1.idempotent_replay)
            self.assertEqual(rec1.resulting_revision, 2)

            replay = store.commit_batch("B-1", "digest-a", "v1", 1, ("0.3", "0.2", "-0.2", "-0.3"), 1, "gd-1", {"k": 1})
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(store.active_checkpoint().revision, 2)

            with self.assertRaises(PolicyConflictError):
                store.commit_batch("B-1", "digest-other", "v1", 1, ("0.3", "0.2", "-0.2", "-0.3"), 1, "gd-1", {"k": 2})
        finally:
            store.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        store = AcademyPolicyStore(db_path=":memory:")
        try:
            store.commit_batch("B-1", "d1", "v1", 1, ("0.3", "0.2", "-0.2", "-0.3"), 1, "gd-1", {})
            with self.assertRaises(StaleRevisionError):
                store.commit_batch("B-2", "d2", "v1", 1, ("0.9", "0.9", "0.9", "0.9"), 2, "gd-2", {})
            self.assertEqual(store.active_checkpoint().weights, ("0.3", "0.2", "-0.2", "-0.3"))
        finally:
            store.close()

    def test_rollback_restores_weights_and_freezes_superseded_batches(self) -> None:
        store = AcademyPolicyStore(db_path=":memory:")
        try:
            store.publish_policy(PolicyRuleSnapshot(policy_version="v2", base_lr=0.1))
            store.commit_batch("B-V2", "dv2", "v2", 2, ("0.9", "0.1", "-0.1", "-0.1"), 1, "gd-v2", {})
            rb = store.rollback_policy("v1", retract_batch_ids=("B-LATE",), reason="drift_detected")
            self.assertEqual(rb["active_policy_version"], "v1")
            self.assertIn("B-V2", rb["frozen_batches"])
            self.assertIn("B-LATE", rb["frozen_batches"])
            self.assertEqual(store.active_checkpoint().weights, ("0.25", "0.25", "-0.25", "-0.25"))
            with self.assertRaises(FrozenBatchError):
                store.commit_batch("B-V2", "dv2", "v1", rb["new_revision"], ("0.5", "0.5", "0.0", "0.0"), 1, "g", {})
        finally:
            store.close()

    def test_wal_file_persistence_reopens_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "wal_test.db"
            s1 = AcademyPolicyStore(db_path=db_file)
            s1.commit_batch("B-PERSIST", "dp", "v1", 1, ("0.4", "0.2", "-0.2", "-0.2"), 1, "gd-p", {})
            s1.close()

            s2 = AcademyPolicyStore(db_path=db_file)
            try:
                self.assertEqual(s2.active_checkpoint().revision, 2)
                self.assertEqual(s2.active_checkpoint().weights, ("0.4", "0.2", "-0.2", "-0.2"))
                self.assertTrue(len(s2.recent_audit()) >= 2)
            finally:
                s2.close()
