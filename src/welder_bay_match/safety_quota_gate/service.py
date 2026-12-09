"""Safety-quota quarantine, heavy-tail preservation, and version-aware commit gate."""

from __future__ import annotations

from decimal import Context, Decimal, InvalidOperation, ROUND_HALF_EVEN
from typing import AbstractSet, Sequence

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_pad_norm import NormalizedSlotSample
from welder_bay_match.schedule_grad_step import WeightUpdateOutcome

from .contracts import (
    DownweightedTailSlot,
    QuarantinedBoothSlot,
    SafetyGateDecision,
    SafetyScreenResult,
)

ZERO = Decimal("0")


class SafetyQuotaGate:
    """Enforces timeout/quota quarantine, tail preservation, and stale-version commit blocking."""

    @staticmethod
    def _context(policy: PolicyRuleSnapshot) -> Context:
        return Context(prec=max(28, policy.decimal_precision), rounding=ROUND_HALF_EVEN)

    def screen_samples(
        self,
        samples: Sequence[NormalizedSlotSample],
        policy: PolicyRuleSnapshot,
    ) -> SafetyScreenResult:
        ctx = self._context(policy)
        down_factor = Decimal(str(min(1.0, max(0.05, policy.heavy_tail_downweight))))
        screened: list[NormalizedSlotSample] = []
        quarantined: list[QuarantinedBoothSlot] = []
        downweighted: list[DownweightedTailSlot] = []
        active_count = 0

        for sample in samples:
            if not sample.is_valid:
                screened.append(sample)
                continue

            ticket = sample.ticket
            q_reason: str | None = None
            q_val = 0.0
            if ticket.wait_elapsed_sec > policy.timeout_limit_sec:
                q_reason = "timeout_exceeded"
                q_val = ticket.wait_elapsed_sec
            elif ticket.examiner_load_ratio > policy.hard_examiner_quota:
                q_reason = "examiner_overload"
                q_val = ticket.examiner_load_ratio
            elif ticket.bay_capacity < policy.min_bay_capacity:
                q_reason = "insufficient_bay_capacity"
                q_val = ticket.bay_capacity

            if q_reason is not None:
                quarantined.append(
                    QuarantinedBoothSlot(
                        slot_id=ticket.slot_id,
                        center_id=ticket.center_id,
                        booth_code=ticket.booth_code,
                        reason=q_reason,
                        observed_value=q_val,
                    )
                )
                screened.append(
                    NormalizedSlotSample(
                        ticket=ticket,
                        canonical_key=sample.canonical_key,
                        features=(ZERO, ZERO, ZERO, ZERO),
                        target=ZERO,
                        effective_weight=ZERO,
                        is_valid=False,
                        exclusion_reason=q_reason,
                    )
                )
                continue

            tail_trigger: str | None = None
            if ticket.examiner_load_ratio > policy.soft_examiner_quota:
                tail_trigger = "elevated_examiner_load"
            elif ticket.coupon_thickness_mm >= policy.heavy_coupon_mm:
                tail_trigger = "heavy_coupon_plate"

            if tail_trigger is not None:
                adj_w = ctx.multiply(sample.effective_weight, down_factor)
                downweighted.append(
                    DownweightedTailSlot(
                        slot_id=ticket.slot_id,
                        center_id=ticket.center_id,
                        booth_code=ticket.booth_code,
                        original_weight=sample.effective_weight,
                        adjusted_weight=adj_w,
                        trigger=tail_trigger,
                    )
                )
                screened.append(
                    NormalizedSlotSample(
                        ticket=ticket,
                        canonical_key=sample.canonical_key,
                        features=sample.features,
                        target=sample.target,
                        effective_weight=adj_w,
                        is_valid=True,
                        exclusion_reason=None,
                    )
                )
                active_count += 1
                continue

            screened.append(sample)
            active_count += 1

        return SafetyScreenResult(
            screened_samples=tuple(screened),
            quarantined_slots=tuple(quarantined),
            downweighted_slots=tuple(downweighted),
            active_count=active_count,
        )

    @staticmethod
    def _weights_are_finite(weights: Sequence[str]) -> bool:
        if len(weights) != 4:
            return False
        for raw in weights:
            try:
                val = Decimal(raw)
                if not val.is_finite():
                    return False
            except (InvalidOperation, ValueError):
                return False
        return True

    def evaluate_commit_gate(
        self,
        batch_id: str,
        batch_policy_version: str,
        batch_base_revision: int,
        active_policy: PolicyRuleSnapshot,
        frozen_batch_ids: AbstractSet[str],
        outcome: WeightUpdateOutcome,
        screen: SafetyScreenResult,
        parity_verified: bool = True,
    ) -> SafetyGateDecision:
        if batch_id in frozen_batch_ids:
            return SafetyGateDecision(
                batch_id=batch_id,
                commit_allowed=False,
                block_reason="batch_frozen_by_rollback_or_retraction",
                policy_version=active_policy.policy_version,
                expected_revision=active_policy.revision,
                quarantined_count=len(screen.quarantined_slots),
                heavy_tail_preserved_count=len(screen.downweighted_slots),
                parity_verified=parity_verified,
            )

        if batch_policy_version != active_policy.policy_version:
            return SafetyGateDecision(
                batch_id=batch_id,
                commit_allowed=False,
                block_reason=f"stale_policy_version:{batch_policy_version}!={active_policy.policy_version}",
                policy_version=active_policy.policy_version,
                expected_revision=active_policy.revision,
                quarantined_count=len(screen.quarantined_slots),
                heavy_tail_preserved_count=len(screen.downweighted_slots),
                parity_verified=parity_verified,
            )

        if int(batch_base_revision) != active_policy.revision:
            return SafetyGateDecision(
                batch_id=batch_id,
                commit_allowed=False,
                block_reason=f"stale_revision:{batch_base_revision}!={active_policy.revision}",
                policy_version=active_policy.policy_version,
                expected_revision=active_policy.revision,
                quarantined_count=len(screen.quarantined_slots),
                heavy_tail_preserved_count=len(screen.downweighted_slots),
                parity_verified=parity_verified,
            )

        if not parity_verified or not outcome.reduction_digest or not self._weights_are_finite(outcome.updated_weights):
            return SafetyGateDecision(
                batch_id=batch_id,
                commit_allowed=False,
                block_reason="parity_or_weight_integrity_failed",
                policy_version=active_policy.policy_version,
                expected_revision=active_policy.revision,
                quarantined_count=len(screen.quarantined_slots),
                heavy_tail_preserved_count=len(screen.downweighted_slots),
                parity_verified=parity_verified,
            )

        return SafetyGateDecision(
            batch_id=batch_id,
            commit_allowed=True,
            block_reason=None,
            policy_version=active_policy.policy_version,
            expected_revision=active_policy.revision,
            quarantined_count=len(screen.quarantined_slots),
            heavy_tail_preserved_count=len(screen.downweighted_slots),
            parity_verified=True,
        )
