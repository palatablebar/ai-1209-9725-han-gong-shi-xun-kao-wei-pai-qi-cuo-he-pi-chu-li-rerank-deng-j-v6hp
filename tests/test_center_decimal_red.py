"""Unit tests for center_decimal_red module."""

from __future__ import annotations

from decimal import Decimal
import unittest

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_pad_norm import BoothNormalizer
from welder_bay_match.center_decimal_red import (
    CenterDecimalReducer,
    DuplicateCanonicalKeyError,
    ShardVersionMismatchError,
)
from welder_bay_match.exam_slot_intake import ExamSlotTicket


class TestCenterDecimalRed(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PolicyRuleSnapshot()
        self.normalizer = BoothNormalizer()
        self.reducer = CenterDecimalReducer()
        self.weights = ("0.25", "0.25", "-0.25", "-0.25")

    @staticmethod
    def _sample_tickets() -> list[ExamSlotTicket]:
        return [
            ExamSlotTicket("S-3", "CTR-SOUTH", "BAY-02", "SUS304", "EXM-2", 10_000, 72.5, 10.0, 210.0, 0.7, 0.85, 1.5),
            ExamSlotTicket("S-1", "CTR-EAST", "BAY-01", "Q235", "EXM-1", 10_000, 58.0, 14.0, 120.0, 0.4, 0.55, 1.0),
            ExamSlotTicket("S-2", "CTR-EAST", "BAY-03", "Q345", "EXM-1", 10_000, 81.0, 18.0, 300.0, 0.6, 0.25, 0.8),
            ExamSlotTicket("S-4", "CTR-NORTH", "BAY-01", "16MnR", "EXM-3", 10_000, 65.0, 20.0, 90.0, 0.3, 0.90, 1.2),
        ]

    def test_exact_decimal_sum_eliminates_large_offset_cancellation(self) -> None:
        vals = [1e15, 0.125, -1e15, 0.375]
        total = self.reducer.exact_decimal_sum(vals, precision=50)
        self.assertEqual(total, Decimal("0.500"))

    def test_center_shard_split_and_merge_matches_unified_reduction(self) -> None:
        tickets = self._sample_tickets()
        unified_samples = self.normalizer.normalize_batch(tickets, self.policy).samples
        unified = self.reducer.merge_shards(
            [self.reducer.reduce_samples(unified_samples, self.weights, self.policy, "ALL")],
            self.policy,
        )
        by_center = {}
        for t in tickets:
            by_center.setdefault(t.center_id, []).append(t)
        shards = [
            self.reducer.reduce_samples(
                self.normalizer.normalize_batch(items, self.policy).samples,
                self.weights,
                self.policy,
                shard_id=cid,
            )
            for cid, items in by_center.items()
        ]
        merged = self.reducer.merge_shards(shards, self.policy)
        self.assertEqual(unified.reduction_digest, merged.reduction_digest)
        self.assertEqual(unified.mean_grad, merged.mean_grad)
        self.assertEqual(unified.mean_loss, merged.mean_loss)

    def test_shuffled_ticket_order_produces_identical_decimal_reduction(self) -> None:
        tickets = self._sample_tickets()
        r1 = self.reducer.reduce_samples(
            self.normalizer.normalize_batch(tickets, self.policy).samples,
            self.weights,
            self.policy,
        )
        r2 = self.reducer.reduce_samples(
            self.normalizer.normalize_batch(list(reversed(tickets)), self.policy).samples,
            self.weights,
            self.policy,
        )
        self.assertEqual(r1.shard_digest, r2.shard_digest)
        self.assertEqual(r1.grad_sums, r2.grad_sums)

    def test_cross_version_shard_merge_raises(self) -> None:
        tickets = self._sample_tickets()
        s1 = self.reducer.reduce_samples(
            self.normalizer.normalize_batch(tickets[:2], self.policy).samples,
            self.weights,
            self.policy,
            shard_id="CTR-EAST",
        )
        p2 = PolicyRuleSnapshot(policy_version="v2", revision=2)
        s2 = self.reducer.reduce_samples(
            self.normalizer.normalize_batch(tickets[2:], p2).samples,
            self.weights,
            p2,
            shard_id="CTR-NORTH",
        )
        with self.assertRaises(ShardVersionMismatchError):
            self.reducer.merge_shards([s1, s2], self.policy)

    def test_duplicate_canonical_key_across_shards_raises(self) -> None:
        tickets = self._sample_tickets()[:2]
        samples = self.normalizer.normalize_batch(tickets, self.policy).samples
        s1 = self.reducer.reduce_samples(samples, self.weights, self.policy, shard_id="S-A")
        s2 = self.reducer.reduce_samples(samples, self.weights, self.policy, shard_id="S-B")
        with self.assertRaises(DuplicateCanonicalKeyError):
            self.reducer.merge_shards([s1, s2], self.policy)

    def test_empty_samples_produce_zero_reduction(self) -> None:
        shard = self.reducer.reduce_samples([], self.weights, self.policy, shard_id="EMPTY")
        merged = self.reducer.merge_shards([shard], self.policy)
        self.assertEqual(merged.valid_count, 0)
        self.assertEqual(merged.mean_grad, (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")))
