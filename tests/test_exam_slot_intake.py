"""Unit tests for exam_slot_intake module."""

from __future__ import annotations

import unittest

from welder_bay_match.exam_slot_intake import (
    ExamSlotTicket,
    SlotIntakeEngine,
    SlotValidationError,
    WindowPolicy,
    WindowViolationError,
)


def _ticket(slot_id: str, ts_ms: int, center: str = "CTR-EAST", padding: bool = False) -> ExamSlotTicket:
    return ExamSlotTicket(
        slot_id=slot_id,
        center_id=center,
        booth_code="BAY-01",
        coupon_grade="Q235-12MM",
        examiner_id="EXM-01",
        event_ts_ms=ts_ms,
        bay_capacity=60.0,
        coupon_thickness_mm=12.0,
        wait_elapsed_sec=120.0,
        examiner_load_ratio=0.5,
        match_affinity=0.7,
        sample_weight=1.0,
        is_padding=padding,
    )


class TestExamSlotIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = SlotIntakeEngine()
        self.window = WindowPolicy(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=2_000)

    def test_valid_batch_ingestion_counts_active_and_padding(self) -> None:
        tickets = [_ticket("S-1", 12_000), _ticket("S-2", 8_500), _ticket("PAD-0", 0, padding=True)]
        result = self.engine.ingest_batch("B-1", tickets, self.window, "v1", 1)
        self.assertEqual(result.active_count, 2)
        self.assertEqual(result.padding_count, 1)
        self.assertTrue(result.payload_digest)

    def test_future_timestamp_leakage_raises(self) -> None:
        with self.assertRaises(WindowViolationError):
            self.engine.ingest_batch("B-FUT", [_ticket("S-FUT", 20_001)], self.window, "v1", 1)

    def test_expired_late_slot_outside_grace_raises(self) -> None:
        with self.assertRaises(WindowViolationError):
            self.engine.ingest_batch("B-LATE", [_ticket("S-OLD", 7_999)], self.window, "v1", 1)

    def test_canonical_digest_invariant_to_reordering_and_padding(self) -> None:
        a, b = _ticket("S-1", 11_000), _ticket("S-2", 15_000, center="CTR-WEST")
        d1 = self.engine.ingest_batch("B-1", [a, b], self.window, "v1", 1).payload_digest
        d2 = self.engine.ingest_batch("B-2", [b, _ticket("PAD", 99_999, padding=True), a], self.window, "v1", 1).payload_digest
        self.assertEqual(d1, d2)

    def test_micro_batch_chunking_with_tail_padding_and_center_sharding(self) -> None:
        tickets = [_ticket("S-1", 11_000, "CTR-A"), _ticket("S-2", 12_000, "CTR-B"), _ticket("S-3", 13_000, "CTR-A")]
        chunks = self.engine.partition_micro_batches(tickets, batch_size=2, pad_tail=True, base_ts_ms=10_000)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[1]), 2)
        self.assertTrue(chunks[1][1].is_padding)
        shards = self.engine.split_by_center_shard(tickets)
        self.assertEqual(len(shards["CTR-A"]), 2)
        self.assertEqual(len(shards["CTR-B"]), 1)

    def test_duplicate_slot_id_and_negative_weight_rejected(self) -> None:
        with self.assertRaises(SlotValidationError):
            self.engine.ingest_batch("B-DUP", [_ticket("S-1", 11_000), _ticket("S-1", 12_000)], self.window, "v1", 1)
        bad_weight = ExamSlotTicket(
            "S-NEG", "CTR-A", "BAY-1", "Q235", "EXM-1", 12_000, 50.0, 12.0, 100.0, 0.5, 0.4, sample_weight=-0.5
        )
        with self.assertRaises(SlotValidationError):
            self.engine.ingest_batch("B-NEG", [bad_weight], self.window, "v1", 1)
