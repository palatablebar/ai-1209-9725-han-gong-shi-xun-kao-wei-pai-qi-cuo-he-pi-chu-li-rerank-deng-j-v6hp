"""Public facade for canonical-key Decimal exact center-shard reduction."""

from .contracts import (
    CanonicalReductionResult,
    DuplicateCanonicalKeyError,
    ReductionError,
    ShardAccumulatorState,
    ShardVersionMismatchError,
)
from .service import CenterDecimalReducer

__all__ = [
    "CanonicalReductionResult",
    "CenterDecimalReducer",
    "DuplicateCanonicalKeyError",
    "ReductionError",
    "ShardAccumulatorState",
    "ShardVersionMismatchError",
]
