"""Public facade for welding practical exam slot batch ingestion."""

from .contracts import (
    ExamSlotTicket,
    IntakeBatchResult,
    IntakeError,
    SlotValidationError,
    WindowPolicy,
    WindowViolationError,
)
from .service import SlotIntakeEngine

__all__ = [
    "ExamSlotTicket",
    "IntakeBatchResult",
    "IntakeError",
    "SlotIntakeEngine",
    "SlotValidationError",
    "WindowPolicy",
    "WindowViolationError",
]
