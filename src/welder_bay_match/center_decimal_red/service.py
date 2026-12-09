"""Exact Decimal canonical-key accumulation and shard-merging service."""

from __future__ import annotations

from decimal import Context, Decimal, ROUND_HALF_EVEN
import hashlib
import json
from typing import Sequence

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_pad_norm import NormalizedSlotSample

from .contracts import (
    CanonicalReductionResult,
    DuplicateCanonicalKeyError,
    ShardAccumulatorState,
    ShardVersionMismatchError,
)

ZERO = Decimal("0")
HALF = Decimal("0.5")


class CenterDecimalReducer:
    """Performs canonical-key Decimal exact reduction across micro-batches and center shards."""

    @staticmethod
    def _context(policy: PolicyRuleSnapshot) -> Context:
        return Context(prec=max(28, policy.decimal_precision), rounding=ROUND_HALF_EVEN)

    def exact_decimal_sum(
        self,
        values: Sequence[float | str | Decimal],
        precision: int = 50,
    ) -> Decimal:
        ctx = Context(prec=max(28, precision), rounding=ROUND_HALF_EVEN)
        ordered = sorted(
            (v if isinstance(v, Decimal) else Decimal(str(v)) for v in values),
            key=lambda d: (abs(d), d),
        )
        total = ZERO
        for item in ordered:
            total = ctx.add(total, item)
        return total

    def _compute_digest(
        self,
        policy_version: str,
        revision: int,
        valid_count: int,
        weight_sum: Decimal,
        loss_sum: Decimal,
        grad_sums: tuple[Decimal, Decimal, Decimal, Decimal],
        keys: Sequence[tuple[str, str, str, str]],
    ) -> str:
        payload = {
            "policy_version": policy_version,
            "revision": revision,
            "valid_count": valid_count,
            "weight_sum": str(weight_sum.normalize() if weight_sum != ZERO else ZERO),
            "loss_sum": str(loss_sum.normalize() if loss_sum != ZERO else ZERO),
            "grad_sums": [str(g.normalize() if g != ZERO else ZERO) for g in grad_sums],
            "keys": [list(k) for k in keys],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def reduce_samples(
        self,
        samples: Sequence[NormalizedSlotSample],
        weights: Sequence[str | Decimal | float],
        policy: PolicyRuleSnapshot,
        shard_id: str = "ALL",
    ) -> ShardAccumulatorState:
        ctx = self._context(policy)
        w_dec = tuple(w if isinstance(w, Decimal) else Decimal(str(w)) for w in weights)
        if len(w_dec) != 4:
            raise ValueError(f"Expected 4 ranking weights, got {len(w_dec)}")

        valid_samples = sorted(
            (s for s in samples if s.is_valid and s.effective_weight > ZERO),
            key=lambda item: item.canonical_key,
        )

        g0 = g1 = g2 = g3 = ZERO
        f0 = f1 = f2 = f3 = ZERO
        weight_sum = ZERO
        loss_sum = ZERO
        keys: list[tuple[str, str, str, str]] = []

        for sample in valid_samples:
            keys.append(sample.canonical_key)
            x = sample.features
            pred = ZERO
            for idx in range(4):
                pred = ctx.add(pred, ctx.multiply(w_dec[idx], x[idx]))
            err = ctx.subtract(pred, sample.target)
            ew = sample.effective_weight
            weighted_err = ctx.multiply(err, ew)

            weight_sum = ctx.add(weight_sum, ew)
            sq_err = ctx.multiply(err, err)
            loss_sum = ctx.add(loss_sum, ctx.multiply(HALF, ctx.multiply(ew, sq_err)))

            g0 = ctx.add(g0, ctx.multiply(weighted_err, x[0]))
            g1 = ctx.add(g1, ctx.multiply(weighted_err, x[1]))
            g2 = ctx.add(g2, ctx.multiply(weighted_err, x[2]))
            g3 = ctx.add(g3, ctx.multiply(weighted_err, x[3]))

            f0 = ctx.add(f0, ctx.multiply(ew, x[0]))
            f1 = ctx.add(f1, ctx.multiply(ew, x[1]))
            f2 = ctx.add(f2, ctx.multiply(ew, x[2]))
            f3 = ctx.add(f3, ctx.multiply(ew, x[3]))

        grad_sums = (g0, g1, g2, g3)
        feature_sums = (f0, f1, f2, f3)
        key_tuple = tuple(keys)
        digest = self._compute_digest(
            policy.policy_version,
            policy.revision,
            len(valid_samples),
            weight_sum,
            loss_sum,
            grad_sums,
            key_tuple,
        )
        return ShardAccumulatorState(
            shard_id=shard_id,
            policy_version=policy.policy_version,
            revision=policy.revision,
            valid_count=len(valid_samples),
            weight_sum=weight_sum,
            loss_sum=loss_sum,
            grad_sums=grad_sums,
            feature_sums=feature_sums,
            canonical_keys=key_tuple,
            shard_digest=digest,
        )

    def merge_shards(
        self,
        shards: Sequence[ShardAccumulatorState],
        policy: PolicyRuleSnapshot,
    ) -> CanonicalReductionResult:
        ctx = self._context(policy)
        ordered_shards = sorted(shards, key=lambda s: s.shard_id)

        seen_keys: set[tuple[str, str, str, str]] = set()
        all_keys: list[tuple[str, str, str, str]] = []
        g0 = g1 = g2 = g3 = ZERO
        weight_sum = ZERO
        loss_sum = ZERO
        valid_count = 0

        for shard in ordered_shards:
            if shard.policy_version != policy.policy_version or shard.revision != policy.revision:
                raise ShardVersionMismatchError(
                    f"Shard {shard.shard_id} bound to ({shard.policy_version}, {shard.revision}), "
                    f"expected ({policy.policy_version}, {policy.revision})"
                )
            for key in shard.canonical_keys:
                if key in seen_keys:
                    raise DuplicateCanonicalKeyError(f"Duplicate canonical slot key across shards: {key}")
                seen_keys.add(key)
                all_keys.append(key)

            valid_count += shard.valid_count
            weight_sum = ctx.add(weight_sum, shard.weight_sum)
            loss_sum = ctx.add(loss_sum, shard.loss_sum)
            g0 = ctx.add(g0, shard.grad_sums[0])
            g1 = ctx.add(g1, shard.grad_sums[1])
            g2 = ctx.add(g2, shard.grad_sums[2])
            g3 = ctx.add(g3, shard.grad_sums[3])

        all_keys.sort()
        grad_sums = (g0, g1, g2, g3)
        if weight_sum > ZERO:
            mean_grad = tuple(ctx.divide(g, weight_sum) for g in grad_sums)
            mean_loss = ctx.divide(loss_sum, weight_sum)
        else:
            mean_grad = (ZERO, ZERO, ZERO, ZERO)
            mean_loss = ZERO

        digest = self._compute_digest(
            policy.policy_version,
            policy.revision,
            valid_count,
            weight_sum,
            loss_sum,
            grad_sums,
            all_keys,
        )
        return CanonicalReductionResult(
            policy_version=policy.policy_version,
            revision=policy.revision,
            shard_count=len(ordered_shards),
            valid_count=valid_count,
            weight_sum=weight_sum,
            loss_sum=loss_sum,
            grad_sums=grad_sums,
            mean_grad=(mean_grad[0], mean_grad[1], mean_grad[2], mean_grad[3]),
            mean_loss=mean_loss,
            reduction_digest=digest,
        )
