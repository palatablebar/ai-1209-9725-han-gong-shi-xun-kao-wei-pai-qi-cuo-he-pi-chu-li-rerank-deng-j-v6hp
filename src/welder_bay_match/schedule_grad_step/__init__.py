"""Public facade for bay allocation ranking gradient accumulation and step scheduling."""

from .contracts import RankedSlotScore, WeightUpdateOutcome
from .service import ScheduleGradStepper

__all__ = [
    "RankedSlotScore",
    "ScheduleGradStepper",
    "WeightUpdateOutcome",
]
