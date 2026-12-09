"""Public contracts for bay-capacity normalization, padding zero-masking, and sentinel filtering."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from welder_bay_match.exam_slot_intake import ExamSlotTicket


@dataclass(frozen=True)
class CenterPriorProfile:
    """Training center baseline prior used for cold-start capacity shrinkage."""

    center_id: str
    prior_capacity: float = 50.0
    prior_thickness_mm: float = 12.0


@dataclass(frozen=True)
class ShiftedMomentSummary:
    """Order-invariant centered moments immune to large-offset cancellation and zero variance."""

    valid_count: int
    anchor_value: Decimal
    mean_value: Decimal
    variance_value: Decimal
    scale_std: Decimal


@dataclass(frozen=True)
class NormalizedSlotSample:
    """Normalized 4-D feature vector and mask state for a single exam slot ticket."""

    ticket: ExamSlotTicket
    canonical_key: tuple[str, str, str, str]
    features: tuple[Decimal, Decimal, Decimal, Decimal]
    target: Decimal
    effective_weight: Decimal
    is_valid: bool
    exclusion_reason: str | None = None


@dataclass(frozen=True)
class NormPassResult:
    """Full output of normalizing a slot matching batch under an active policy snapshot."""

    policy_version: str
    revision: int
    samples: tuple[NormalizedSlotSample, ...]
    valid_count: int
    padding_masked_count: int
    sentinel_filtered_count: int
    capacity_moments: ShiftedMomentSummary
    center_shrinkage: dict[str, Decimal]
