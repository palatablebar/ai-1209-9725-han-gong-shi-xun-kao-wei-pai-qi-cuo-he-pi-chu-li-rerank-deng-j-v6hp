"""Public contracts for canonical-key Decimal exact shard reduction."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


class ReductionError(ValueError):
    """Base error for center-shard Decimal reduction."""


class ShardVersionMismatchError(ReductionError):
    """Raised when merging shards produced under conflicting policy versions or revisions."""


class DuplicateCanonicalKeyError(ReductionError):
    """Raised when duplicate canonical slot keys appear across shards."""


@dataclass(frozen=True)
class ShardAccumulatorState:
    """Exact Decimal accumulator state for one training-center shard or micro-batch."""

    shard_id: str
    policy_version: str
    revision: int
    valid_count: int
    weight_sum: Decimal
    loss_sum: Decimal
    grad_sums: tuple[Decimal, Decimal, Decimal, Decimal]
    feature_sums: tuple[Decimal, Decimal, Decimal, Decimal]
    canonical_keys: tuple[tuple[str, str, str, str], ...]
    shard_digest: str


@dataclass(frozen=True)
class CanonicalReductionResult:
    """Deterministic merged reduction output invariant to batch size, ordering, and sharding."""

    policy_version: str
    revision: int
    shard_count: int
    valid_count: int
    weight_sum: Decimal
    loss_sum: Decimal
    grad_sums: tuple[Decimal, Decimal, Decimal, Decimal]
    mean_grad: tuple[Decimal, Decimal, Decimal, Decimal]
    mean_loss: Decimal
    reduction_digest: str
