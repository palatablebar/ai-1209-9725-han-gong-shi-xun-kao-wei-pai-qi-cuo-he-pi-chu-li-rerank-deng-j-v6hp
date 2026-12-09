"""Public facade for bay-capacity normalization and padding/sentinel filtering."""

from .contracts import (
    CenterPriorProfile,
    NormalizedSlotSample,
    NormPassResult,
    ShiftedMomentSummary,
)
from .service import BoothNormalizer

__all__ = [
    "BoothNormalizer",
    "CenterPriorProfile",
    "NormPassResult",
    "NormalizedSlotSample",
    "ShiftedMomentSummary",
]
