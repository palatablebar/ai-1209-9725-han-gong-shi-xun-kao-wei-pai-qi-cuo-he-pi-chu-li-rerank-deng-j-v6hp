"""Normalization service handling sentinel isolation, padding zero-masking, and shifted moments."""

from __future__ import annotations

from decimal import Context, Decimal, ROUND_HALF_EVEN
import math
from typing import Mapping, Sequence

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.exam_slot_intake import ExamSlotTicket

from .contracts import (
    CenterPriorProfile,
    NormalizedSlotSample,
    NormPassResult,
    ShiftedMomentSummary,
)

ZERO = Decimal("0")


class BoothNormalizer:
    """Scales bay/coupon attributes under a policy snapshot while isolating padding and sentinels."""

    def __init__(self, default_priors: Mapping[str, CenterPriorProfile] | None = None) -> None:
        self._default_priors = dict(default_priors or {})

    @staticmethod
    def make_context(policy: PolicyRuleSnapshot) -> Context:
        return Context(prec=max(28, policy.decimal_precision), rounding=ROUND_HALF_EVEN)

    @staticmethod
    def _is_bad_number(value: float, sentinels: tuple[float, ...]) -> bool:
        if not math.isfinite(value):
            return True
        return any(math.isclose(value, s, rel_tol=0.0, abs_tol=1e-9) for s in sentinels)

    def is_sentinel_ticket(self, ticket: ExamSlotTicket, policy: PolicyRuleSnapshot) -> bool:
        sentinels = policy.sentinel_values
        fields = (
            ticket.bay_capacity,
            ticket.coupon_thickness_mm,
            ticket.wait_elapsed_sec,
            ticket.examiner_load_ratio,
            ticket.match_affinity,
            ticket.sample_weight,
        )
        if any(self._is_bad_number(val, sentinels) for val in fields):
            return True
        if ticket.bay_capacity < 0.0 or ticket.coupon_thickness_mm <= 0.0:
            return True
        if ticket.wait_elapsed_sec < 0.0 or ticket.examiner_load_ratio < 0.0:
            return True
        return False

    def compute_shifted_moments(
        self,
        values: Sequence[float | Decimal],
        policy: PolicyRuleSnapshot,
    ) -> ShiftedMomentSummary:
        ctx = self.make_context(policy)
        floor_dec = Decimal(str(policy.min_scale_floor))
        if not values:
            return ShiftedMomentSummary(0, ZERO, ZERO, ZERO, floor_dec)

        dec_vals = sorted(Decimal(str(v)) if not isinstance(v, Decimal) else v for v in values)
        anchor = dec_vals[0]
        n = Decimal(len(dec_vals))

        delta_sum = ZERO
        sq_sum = ZERO
        for val in dec_vals:
            diff = ctx.subtract(val, anchor)
            delta_sum = ctx.add(delta_sum, diff)
            sq_sum = ctx.add(sq_sum, ctx.multiply(diff, diff))

        mean_shift = ctx.divide(delta_sum, n)
        mean_val = ctx.add(anchor, mean_shift)
        mean_sq_diff = ctx.divide(sq_sum, n)
        variance = ctx.subtract(mean_sq_diff, ctx.multiply(mean_shift, mean_shift))
        if variance < ZERO:
            variance = ZERO
        std_val = ctx.sqrt(variance) if variance > ZERO else ZERO
        if std_val < floor_dec:
            std_val = floor_dec
        return ShiftedMomentSummary(len(dec_vals), anchor, mean_val, variance, std_val)

    def _safe_scale(self, raw_scale: float, min_floor: float) -> Decimal:
        bounded = max(abs(raw_scale), abs(min_floor), 1e-12)
        return Decimal(str(bounded))

    def _transform_valid_ticket(
        self,
        ticket: ExamSlotTicket,
        policy: PolicyRuleSnapshot,
        ctx: Context,
    ) -> NormalizedSlotSample:
        prior = self._default_priors.get(
            ticket.center_id,
            CenterPriorProfile(center_id=ticket.center_id),
        )
        cap_scale = self._safe_scale(policy.capacity_scale, policy.min_scale_floor)
        thick_scale = self._safe_scale(policy.thickness_scale, policy.min_scale_floor)
        wait_scale = self._safe_scale(policy.wait_scale, policy.min_scale_floor)
        exm_scale = self._safe_scale(policy.examiner_scale, policy.min_scale_floor)

        cap_dec = Decimal(str(ticket.bay_capacity))
        prior_cap_dec = Decimal(str(prior.prior_capacity))
        thick_dec = Decimal(str(ticket.coupon_thickness_mm))
        prior_thick_dec = Decimal(str(prior.prior_thickness_mm))
        wait_dec = Decimal(str(ticket.wait_elapsed_sec))
        exm_dec = Decimal(str(ticket.examiner_load_ratio))

        f0 = ctx.divide(ctx.subtract(cap_dec, prior_cap_dec), cap_scale)
        f1 = ctx.divide(ctx.subtract(thick_dec, prior_thick_dec), thick_scale)
        f2 = ctx.divide(wait_dec, wait_scale)
        f3 = ctx.divide(exm_dec, exm_scale)

        target_dec = Decimal(str(ticket.match_affinity))
        weight_dec = Decimal(str(ticket.sample_weight))
        return NormalizedSlotSample(
            ticket=ticket,
            canonical_key=ticket.canonical_key(),
            features=(f0, f1, f2, f3),
            target=target_dec,
            effective_weight=weight_dec,
            is_valid=True,
            exclusion_reason=None,
        )

    def normalize_batch(
        self,
        tickets: Sequence[ExamSlotTicket],
        policy: PolicyRuleSnapshot,
    ) -> NormPassResult:
        ctx = self.make_context(policy)
        samples: list[NormalizedSlotSample] = []
        valid_capacities: list[Decimal] = []
        center_counts: dict[str, int] = {}
        padding_count = 0
        sentinel_count = 0
        valid_count = 0

        for ticket in tickets:
            if ticket.is_padding:
                padding_count += 1
                samples.append(
                    NormalizedSlotSample(
                        ticket=ticket,
                        canonical_key=ticket.canonical_key(),
                        features=(ZERO, ZERO, ZERO, ZERO),
                        target=ZERO,
                        effective_weight=ZERO,
                        is_valid=False,
                        exclusion_reason="padding",
                    )
                )
                continue

            if self.is_sentinel_ticket(ticket, policy):
                sentinel_count += 1
                samples.append(
                    NormalizedSlotSample(
                        ticket=ticket,
                        canonical_key=ticket.canonical_key(),
                        features=(ZERO, ZERO, ZERO, ZERO),
                        target=ZERO,
                        effective_weight=ZERO,
                        is_valid=False,
                        exclusion_reason="sentinel_or_nonfinite",
                    )
                )
                continue

            norm_sample = self._transform_valid_ticket(ticket, policy, ctx)
            samples.append(norm_sample)
            valid_count += 1
            valid_capacities.append(Decimal(str(ticket.bay_capacity)))
            center_counts[ticket.center_id] = center_counts.get(ticket.center_id, 0) + 1

        cap_moments = self.compute_shifted_moments(valid_capacities, policy)
        prior_strength = Decimal(str(max(0.0, policy.prior_strength)))
        shrinkage: dict[str, Decimal] = {}
        for cid, cnt in sorted(center_counts.items()):
            cnt_dec = Decimal(cnt)
            denom = ctx.add(cnt_dec, prior_strength)
            shrinkage[cid] = ctx.divide(cnt_dec, denom) if denom > ZERO else Decimal("1")

        return NormPassResult(
            policy_version=policy.policy_version,
            revision=policy.revision,
            samples=tuple(samples),
            valid_count=valid_count,
            padding_masked_count=padding_count,
            sentinel_filtered_count=sentinel_count,
            capacity_moments=cap_moments,
            center_shrinkage=shrinkage,
        )
