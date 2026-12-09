"""Public data contracts for welding practical exam slot batch ingestion and chunking."""

from __future__ import annotations

from dataclasses import dataclass


class IntakeError(ValueError):
    """Base validation error during slot batch ingestion."""


class WindowViolationError(IntakeError):
    """Raised when an exam ticket timestamp violates the active schedule window."""


class SlotValidationError(IntakeError):
    """Raised when a slot ticket fails structural or domain field validation."""


@dataclass(frozen=True)
class ExamSlotTicket:
    """Single welding practical exam bay/coupon/examiner assignment proposal."""

    slot_id: str
    center_id: str
    booth_code: str
    coupon_grade: str
    examiner_id: str
    event_ts_ms: int
    bay_capacity: float
    coupon_thickness_mm: float
    wait_elapsed_sec: float
    examiner_load_ratio: float
    match_affinity: float
    sample_weight: float = 1.0
    is_padding: bool = False

    def canonical_key(self) -> tuple[str, str, str, str]:
        return (self.center_id, self.booth_code, self.coupon_grade, self.slot_id)


@dataclass(frozen=True)
class WindowPolicy:
    """Inclusive scheduling time window with bounded late-arrival grace interval."""

    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 60000

    def __post_init__(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise SlotValidationError("window_end_ms must be >= window_start_ms")
        if self.late_grace_ms < 0:
            raise SlotValidationError("late_grace_ms must be >= 0")


@dataclass(frozen=True)
class IntakeBatchResult:
    """Validated batch envelope ready for normalization and center reduction."""

    batch_id: str
    policy_version: str
    base_revision: int
    window: WindowPolicy
    tickets: tuple[ExamSlotTicket, ...]
    active_count: int
    padding_count: int
    payload_digest: str
