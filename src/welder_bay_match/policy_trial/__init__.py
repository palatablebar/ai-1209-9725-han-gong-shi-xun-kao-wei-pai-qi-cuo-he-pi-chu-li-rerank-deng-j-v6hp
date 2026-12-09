"""Public facade for ledger-isolated policy trials and adaptive switch orchestration."""

from .contracts import (
    ActivationDecision,
    BoardEntry,
    GENESIS_WEIGHTS,
    PARITY_MODES_ALL,
    PARITY_MODES_CHUNKED,
    PolicyTrialError,
    RankParityReport,
    ReturnedTicket,
    SwitchResult,
    TrialAccounting,
    TrialObservation,
    TrialReport,
    TrialWindowConfig,
    policy_from_payload,
)
from .service import PolicySwitchOrchestrator, PolicyTrialRunner, TrialWindowController

__all__ = [
    "ActivationDecision",
    "BoardEntry",
    "GENESIS_WEIGHTS",
    "PARITY_MODES_ALL",
    "PARITY_MODES_CHUNKED",
    "PolicySwitchOrchestrator",
    "PolicyTrialError",
    "PolicyTrialRunner",
    "RankParityReport",
    "ReturnedTicket",
    "SwitchResult",
    "TrialAccounting",
    "TrialObservation",
    "TrialReport",
    "TrialWindowConfig",
    "TrialWindowController",
    "policy_from_payload",
]
