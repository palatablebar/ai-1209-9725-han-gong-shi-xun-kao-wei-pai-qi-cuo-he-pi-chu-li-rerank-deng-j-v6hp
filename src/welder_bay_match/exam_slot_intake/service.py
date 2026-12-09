"""Ingestion, time-window gating, micro-batch chunking, and shard splitting service."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Sequence

from .contracts import (
    ExamSlotTicket,
    IntakeBatchResult,
    SlotValidationError,
    WindowPolicy,
    WindowViolationError,
)


class SlotIntakeEngine:
    """Validates exam slot matching tickets, enforces time windows, and chunks batches."""

    def parse_tickets(self, raw_items: Iterable[dict[str, Any]]) -> tuple[ExamSlotTicket, ...]:
        parsed: list[ExamSlotTicket] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                raise SlotValidationError(f"Ticket entry at index {idx} must be a JSON object")
            parsed.append(
                ExamSlotTicket(
                    slot_id=str(item.get("slot_id", f"SLOT-{idx}")),
                    center_id=str(item.get("center_id", "CTR-DEFAULT")),
                    booth_code=str(item.get("booth_code", "BAY-01")),
                    coupon_grade=str(item.get("coupon_grade", "Q235-12MM")),
                    examiner_id=str(item.get("examiner_id", "EXM-01")),
                    event_ts_ms=int(item.get("event_ts_ms", 0)),
                    bay_capacity=float(item.get("bay_capacity", 0.0)),
                    coupon_thickness_mm=float(item.get("coupon_thickness_mm", 0.0)),
                    wait_elapsed_sec=float(item.get("wait_elapsed_sec", 0.0)),
                    examiner_load_ratio=float(item.get("examiner_load_ratio", 0.0)),
                    match_affinity=float(item.get("match_affinity", 0.0)),
                    sample_weight=float(item.get("sample_weight", 1.0)),
                    is_padding=bool(item.get("is_padding", False)),
                )
            )
        return tuple(parsed)

    def _validate_ticket(self, ticket: ExamSlotTicket, window: WindowPolicy) -> None:
        if ticket.is_padding:
            return
        if not ticket.slot_id.strip() or not ticket.center_id.strip() or not ticket.booth_code.strip():
            raise SlotValidationError("Active ticket requires non-empty slot_id, center_id, and booth_code")
        if not ticket.coupon_grade.strip():
            raise SlotValidationError(f"Ticket {ticket.slot_id} missing coupon_grade")
        if ticket.sample_weight < 0.0:
            raise SlotValidationError(f"Ticket {ticket.slot_id} has negative sample_weight: {ticket.sample_weight}")
        if ticket.event_ts_ms > window.window_end_ms:
            raise WindowViolationError(
                f"Future timestamp leakage on slot {ticket.slot_id}: "
                f"{ticket.event_ts_ms} > window_end {window.window_end_ms}"
            )
        earliest_allowed = window.window_start_ms - window.late_grace_ms
        if ticket.event_ts_ms < earliest_allowed:
            raise WindowViolationError(
                f"Expired late slot {ticket.slot_id}: {ticket.event_ts_ms} < earliest_allowed {earliest_allowed}"
            )

    def compute_canonical_digest(
        self,
        tickets: Sequence[ExamSlotTicket],
        policy_version: str,
        window: WindowPolicy,
    ) -> str:
        active = sorted((t for t in tickets if not t.is_padding), key=lambda item: item.canonical_key())
        serializable = [
            {
                "slot_id": t.slot_id,
                "center_id": t.center_id,
                "booth_code": t.booth_code,
                "coupon_grade": t.coupon_grade,
                "examiner_id": t.examiner_id,
                "event_ts_ms": t.event_ts_ms,
                "bay_capacity": repr(t.bay_capacity),
                "coupon_thickness_mm": repr(t.coupon_thickness_mm),
                "wait_elapsed_sec": repr(t.wait_elapsed_sec),
                "examiner_load_ratio": repr(t.examiner_load_ratio),
                "match_affinity": repr(t.match_affinity),
                "sample_weight": repr(t.sample_weight),
            }
            for t in active
        ]
        blob = json.dumps(
            {
                "policy_version": policy_version,
                "window_start_ms": window.window_start_ms,
                "window_end_ms": window.window_end_ms,
                "tickets": serializable,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def ingest_batch(
        self,
        batch_id: str,
        tickets: Sequence[ExamSlotTicket],
        window: WindowPolicy,
        policy_version: str,
        base_revision: int,
    ) -> IntakeBatchResult:
        if not batch_id.strip():
            raise SlotValidationError("batch_id must be non-empty")
        seen_ids: set[str] = set()
        active_count = 0
        padding_count = 0
        for ticket in tickets:
            self._validate_ticket(ticket, window)
            if ticket.is_padding:
                padding_count += 1
            else:
                if ticket.slot_id in seen_ids:
                    raise SlotValidationError(f"Duplicate active slot_id in batch {batch_id}: {ticket.slot_id}")
                seen_ids.add(ticket.slot_id)
                active_count += 1
        digest = self.compute_canonical_digest(tickets, policy_version, window)
        return IntakeBatchResult(
            batch_id=batch_id,
            policy_version=policy_version,
            base_revision=base_revision,
            window=window,
            tickets=tuple(tickets),
            active_count=active_count,
            padding_count=padding_count,
            payload_digest=digest,
        )

    def partition_micro_batches(
        self,
        tickets: Sequence[ExamSlotTicket],
        batch_size: int,
        pad_tail: bool = False,
        base_ts_ms: int = 0,
    ) -> list[tuple[ExamSlotTicket, ...]]:
        if batch_size <= 0:
            raise SlotValidationError("batch_size must be positive")
        if not tickets:
            return []
        chunks: list[tuple[ExamSlotTicket, ...]] = []
        for offset in range(0, len(tickets), batch_size):
            slice_items = list(tickets[offset : offset + batch_size])
            if pad_tail and len(slice_items) < batch_size:
                pad_needed = batch_size - len(slice_items)
                for p_idx in range(pad_needed):
                    slice_items.append(
                        ExamSlotTicket(
                            slot_id=f"PAD-{offset}-{p_idx}",
                            center_id="PAD-CTR",
                            booth_code="PAD-BAY",
                            coupon_grade="PAD-NONE",
                            examiner_id="PAD-EXM",
                            event_ts_ms=base_ts_ms,
                            bay_capacity=999999.0,
                            coupon_thickness_mm=88.0,
                            wait_elapsed_sec=9999.0,
                            examiner_load_ratio=9.5,
                            match_affinity=42.0,
                            sample_weight=77.0,
                            is_padding=True,
                        )
                    )
            chunks.append(tuple(slice_items))
        return chunks

    def split_by_center_shard(
        self,
        tickets: Sequence[ExamSlotTicket],
    ) -> dict[str, tuple[ExamSlotTicket, ...]]:
        grouped: dict[str, list[ExamSlotTicket]] = {}
        for ticket in tickets:
            key = "PAD-CTR" if ticket.is_padding else ticket.center_id
            grouped.setdefault(key, []).append(ticket)
        return {center: tuple(items) for center, items in sorted(grouped.items())}
