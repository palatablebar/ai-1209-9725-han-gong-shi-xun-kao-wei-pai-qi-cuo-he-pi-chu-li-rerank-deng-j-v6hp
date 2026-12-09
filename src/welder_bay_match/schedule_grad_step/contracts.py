"""Public contracts for ranking gradient accumulation, norm clipping, and step scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class RankedSlotScore:
    """Predicted bay-assignment priority score for an active exam slot."""

    slot_id: str
    center_id: str
    booth_code: str
    coupon_grade: str
    score: Decimal


@dataclass(frozen=True)
class WeightUpdateOutcome:
    """Result of applying a versioned ranking gradient step from a reduced batch."""

    policy_version: str
    revision: int
    step_applied: bool
    noop_reason: str | None
    previous_step: int
    updated_step: int
    effective_lr: Decimal
    raw_grad_norm: Decimal
    clipped_grad_norm: Decimal
    was_clipped: bool
    previous_weights: tuple[str, ...]
    updated_weights: tuple[str, ...]
    mean_loss: Decimal
    reduction_digest: str
