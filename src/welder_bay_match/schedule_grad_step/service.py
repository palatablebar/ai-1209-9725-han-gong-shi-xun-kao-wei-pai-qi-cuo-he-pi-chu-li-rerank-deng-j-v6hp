"""Versioned bay-allocation ranking gradient step, norm clipping, and scoring service."""

from __future__ import annotations

from decimal import Context, Decimal, ROUND_HALF_EVEN
from typing import Sequence

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_pad_norm import NormalizedSlotSample
from welder_bay_match.center_decimal_red import (
    CanonicalReductionResult,
    CenterDecimalReducer,
    ShardAccumulatorState,
)

from .contracts import RankedSlotScore, WeightUpdateOutcome

ZERO = Decimal("0")
QUANT_SCALE = Decimal("1e-24")


class ScheduleGradStepper:
    """Applies deterministic Decimal gradient clipping and versioned step decay."""

    def __init__(self, reducer: CenterDecimalReducer | None = None) -> None:
        self._reducer = reducer or CenterDecimalReducer()

    @staticmethod
    def _context(policy: PolicyRuleSnapshot) -> Context:
        return Context(prec=max(28, policy.decimal_precision), rounding=ROUND_HALF_EVEN)

    @staticmethod
    def _format_weight(val: Decimal) -> str:
        if val == ZERO:
            return "0"
        quantized = val.quantize(QUANT_SCALE, rounding=ROUND_HALF_EVEN).normalize()
        return "0" if quantized == ZERO else str(quantized)

    def effective_learning_rate(self, policy: PolicyRuleSnapshot, step_index: int) -> Decimal:
        ctx = self._context(policy)
        base_lr = Decimal(str(max(0.0, policy.base_lr)))
        gamma = Decimal(str(min(1.0, max(0.0, policy.decay_gamma))))
        if step_index <= 0:
            return base_lr
        decay = ctx.power(gamma, Decimal(step_index))
        return ctx.multiply(base_lr, decay)

    def score_samples(
        self,
        samples: Sequence[NormalizedSlotSample],
        weights: Sequence[str | Decimal | float],
        policy: PolicyRuleSnapshot,
    ) -> tuple[RankedSlotScore, ...]:
        ctx = self._context(policy)
        w_dec = tuple(w if isinstance(w, Decimal) else Decimal(str(w)) for w in weights)
        scored: list[RankedSlotScore] = []
        for sample in samples:
            if not sample.is_valid or sample.effective_weight <= ZERO:
                continue
            val = ZERO
            for idx in range(4):
                val = ctx.add(val, ctx.multiply(w_dec[idx], sample.features[idx]))
            scored.append(
                RankedSlotScore(
                    slot_id=sample.ticket.slot_id,
                    center_id=sample.ticket.center_id,
                    booth_code=sample.ticket.booth_code,
                    coupon_grade=sample.ticket.coupon_grade,
                    score=val,
                )
            )
        scored.sort(key=lambda item: (-item.score, item.center_id, item.booth_code, item.coupon_grade, item.slot_id))
        return tuple(scored)

    def apply_reduction(
        self,
        reduction: CanonicalReductionResult,
        current_weights: Sequence[str | Decimal | float],
        step_index: int,
        policy: PolicyRuleSnapshot,
    ) -> WeightUpdateOutcome:
        if reduction.policy_version != policy.policy_version or reduction.revision != policy.revision:
            raise ValueError(
                f"Reduction version ({reduction.policy_version}, {reduction.revision}) "
                f"does not match policy ({policy.policy_version}, {policy.revision})"
            )
        ctx = self._context(policy)
        prev_strs = tuple(self._format_weight(w if isinstance(w, Decimal) else Decimal(str(w))) for w in current_weights)
        if reduction.valid_count == 0 or reduction.weight_sum <= ZERO:
            return WeightUpdateOutcome(
                policy_version=policy.policy_version,
                revision=policy.revision,
                step_applied=False,
                noop_reason="empty_or_padding_only",
                previous_step=step_index,
                updated_step=step_index,
                effective_lr=ZERO,
                raw_grad_norm=ZERO,
                clipped_grad_norm=ZERO,
                was_clipped=False,
                previous_weights=prev_strs,
                updated_weights=prev_strs,
                mean_loss=ZERO,
                reduction_digest=reduction.reduction_digest,
            )

        mean_g = reduction.mean_grad
        sq_norm = ZERO
        for g in mean_g:
            sq_norm = ctx.add(sq_norm, ctx.multiply(g, g))
        raw_norm = ctx.sqrt(sq_norm) if sq_norm > ZERO else ZERO
        max_norm = Decimal(str(max(1e-12, policy.max_grad_norm)))

        was_clipped = raw_norm > max_norm
        if was_clipped and raw_norm > ZERO:
            scale = ctx.divide(max_norm, raw_norm)
            clipped_g = tuple(ctx.multiply(g, scale) for g in mean_g)
            clipped_norm = max_norm
        else:
            clipped_g = mean_g
            clipped_norm = raw_norm

        lr = self.effective_learning_rate(policy, step_index)
        w_old = tuple(Decimal(s) for s in prev_strs)
        w_new = tuple(
            self._format_weight(ctx.subtract(w_old[i], ctx.multiply(lr, clipped_g[i])))
            for i in range(4)
        )
        return WeightUpdateOutcome(
            policy_version=policy.policy_version,
            revision=policy.revision,
            step_applied=True,
            noop_reason=None,
            previous_step=step_index,
            updated_step=step_index + 1,
            effective_lr=lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            previous_weights=prev_strs,
            updated_weights=w_new,
            mean_loss=reduction.mean_loss,
            reduction_digest=reduction.reduction_digest,
        )

    def accumulate_and_step(
        self,
        micro_batches: Sequence[Sequence[NormalizedSlotSample]],
        current_weights: Sequence[str | Decimal | float],
        step_index: int,
        policy: PolicyRuleSnapshot,
    ) -> WeightUpdateOutcome:
        shards: list[ShardAccumulatorState] = []
        for idx, mb in enumerate(micro_batches):
            shard = self._reducer.reduce_samples(mb, current_weights, policy, shard_id=f"MB-{idx:05d}")
            shards.append(shard)
        merged = self._reducer.merge_shards(shards, policy)
        return self.apply_reduction(merged, current_weights, step_index, policy)
