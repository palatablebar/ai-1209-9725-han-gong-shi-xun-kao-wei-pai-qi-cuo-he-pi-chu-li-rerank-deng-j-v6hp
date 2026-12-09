"""Public contracts for safety-quota quarantine, heavy-tail preservation, and commit gating."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from welder_bay_match.booth_pad_norm import NormalizedSlotSample


@dataclass(frozen=True)
class QuarantinedBoothSlot:
    """Slot excluded from bay ranking due to timeout or hard safety-quota breach."""

    slot_id: str
    center_id: str
    booth_code: str
    reason: str
    observed_value: float


@dataclass(frozen=True)
class DownweightedTailSlot:
    """High-thickness or elevated-load slot preserved with dampened ranking weight."""

    slot_id: str
    center_id: str
    booth_code: str
    original_weight: Decimal
    adjusted_weight: Decimal
    trigger: str


@dataclass(frozen=True)
class SafetyScreenResult:
    """Output of screening normalized slot samples before reduction and ranking."""

    screened_samples: tuple[NormalizedSlotSample, ...]
    quarantined_slots: tuple[QuarantinedBoothSlot, ...]
    downweighted_slots: tuple[DownweightedTailSlot, ...]
    active_count: int


@dataclass(frozen=True)
class SafetyGateDecision:
    """Final pre-commit gate verdict enforcing version lock, parity, and freeze isolation."""

    batch_id: str
    commit_allowed: bool
    block_reason: str | None
    policy_version: str
    expected_revision: int
    quarantined_count: int
    heavy_tail_preserved_count: int
    parity_verified: bool
