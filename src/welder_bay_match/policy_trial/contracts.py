"""Contracts for ledger-isolated policy trials, adaptive activation, and switch returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from welder_bay_match.exam_slot_intake import ExamSlotTicket


class PolicyTrialError(ValueError):
    """Base error for the policy trial / switch orchestration layer."""


@dataclass(frozen=True)
class BoardEntry:
    """One row of the re-ranked booth board under a candidate policy.

    ``rank`` is the 1-based global rank within the ranked board and is ``None``
    for tickets that were quarantined or masked and therefore do not hold a
    ranking position.
    """

    rank: int | None
    slot_id: str
    center_id: str
    booth_code: str
    coupon_grade: str
    score: str | None
    effective_weight: str
    base_weight: str
    status: str
    trigger: str | None = None
    exclusion_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "slot_id": self.slot_id,
            "center_id": self.center_id,
            "booth_code": self.booth_code,
            "coupon_grade": self.coupon_grade,
            "score": self.score,
            "effective_weight": self.effective_weight,
            "base_weight": self.base_weight,
            "status": self.status,
            "trigger": self.trigger,
            "exclusion_reason": self.exclusion_reason,
        }


@dataclass(frozen=True)
class TrialAccounting:
    """Exact ticket reconciliation so a rule change can never silently drop votes."""

    input_count: int
    ranked_count: int
    active_count: int
    downweighted_count: int
    quarantined_count: int
    sentinel_filtered_count: int
    padding_masked_count: int
    unranked_zero_weight_count: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "input_count": self.input_count,
            "ranked_count": self.ranked_count,
            "active_count": self.active_count,
            "downweighted_count": self.downweighted_count,
            "quarantined_count": self.quarantined_count,
            "sentinel_filtered_count": self.sentinel_filtered_count,
            "padding_masked_count": self.padding_masked_count,
            "unranked_zero_weight_count": self.unranked_zero_weight_count,
            "accounted_count": (
                self.ranked_count
                + self.quarantined_count
                + self.sentinel_filtered_count
                + self.padding_masked_count
                + self.unranked_zero_weight_count
            ),
        }


@dataclass(frozen=True)
class RankParityReport:
    """Order/split/shard invariant proof including rank *sequence* equality."""

    all_matched: bool
    digest: str
    weights: tuple[str, ...]
    rank_order: tuple[str, ...]
    mode_digests: dict[str, str]
    mode_weights: dict[str, tuple[str, ...]]
    mode_rank_orders: dict[str, tuple[str, ...]]
    max_weight_diff: float
    mode_count: int

    def to_dict(self, compact: bool = False) -> dict[str, Any]:
        def _rank(seq: tuple[str, ...]) -> Any:
            if compact:
                return {"length": len(seq), "first": list(seq[:10])}
            return list(seq)

        return {
            "all_matched": self.all_matched,
            "digest": self.digest,
            "weights": list(self.weights),
            "rank_order": _rank(self.rank_order),
            "max_weight_diff": self.max_weight_diff,
            "mode_count": self.mode_count,
            "modes": {
                mode: {
                    "digest": self.mode_digests[mode],
                    "weights": list(self.mode_weights[mode]),
                    "rank_order": _rank(self.mode_rank_orders[mode]),
                }
                for mode in sorted(self.mode_digests)
            },
        }


@dataclass(frozen=True)
class TrialReport:
    """Full result of a ledger-free candidate-policy trial."""

    candidate_version: str
    candidate_revision: int
    base_weights: tuple[str, ...]
    post_weights: tuple[str, ...]
    step_index: int
    step_applied: bool
    noop_reason: str | None
    reduction_digest: str
    board: tuple[BoardEntry, ...]
    accounting: TrialAccounting
    parity: RankParityReport | None
    elapsed_ms: float
    peak_memory_kib: float | None = None

    def board_top(self, limit: int = 20) -> list[dict[str, Any]]:
        return [entry.to_dict() for entry in self.board if entry.rank is not None][:limit]

    def to_dict(self, compact: bool = False) -> dict[str, Any]:
        visible_board = self.board[:20] if compact else self.board
        return {
            "candidate_policy_version": self.candidate_version,
            "candidate_revision": self.candidate_revision,
            "base_weights": list(self.base_weights),
            "post_weights": list(self.post_weights),
            "step_index": self.step_index,
            "step_applied": self.step_applied,
            "noop_reason": self.noop_reason,
            "reduction_digest": self.reduction_digest,
            "board_size": len(self.board),
            "board": [entry.to_dict() for entry in visible_board],
            "accounting": self.accounting.to_dict(),
            "parity": self.parity.to_dict(compact=compact) if self.parity is not None else None,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2) if self.peak_memory_kib is not None else None,
        }


@dataclass(frozen=True)
class TrialWindowConfig:
    """Adaptive activation window.

    Times are business-milliseconds on an injectable clock (virtual clocks are
    used by deterministic tests and the CLI scenario); the controller itself
    never sleeps.
    """

    start_ms: int = 0
    max_wait_ms: int = 60_000
    min_tickets: int = 32
    min_heavy_tickets: int = 1
    heavy_threshold_mm: float | None = None
    ad_hoc_deadline_ms: int | None = None
    ad_hoc_min_tickets: int = 1

    def effective_deadline_ms(self) -> int:
        deadline = int(self.start_ms) + int(self.max_wait_ms)
        if self.ad_hoc_deadline_ms is not None:
            deadline = min(deadline, int(self.ad_hoc_deadline_ms))
        return deadline

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_ms": self.start_ms,
            "max_wait_ms": self.max_wait_ms,
            "min_tickets": self.min_tickets,
            "min_heavy_tickets": self.min_heavy_tickets,
            "heavy_threshold_mm": self.heavy_threshold_mm,
            "ad_hoc_deadline_ms": self.ad_hoc_deadline_ms,
            "ad_hoc_min_tickets": self.ad_hoc_min_tickets,
            "effective_deadline_ms": self.effective_deadline_ms(),
        }


@dataclass(frozen=True)
class TrialObservation:
    """One center report wave arriving during a trial window."""

    at_ms: int
    tickets: tuple[ExamSlotTicket, ...] = ()
    ad_hoc: bool = False


@dataclass(frozen=True)
class ActivationDecision:
    """System decision on whether the candidate rules may be enabled now."""

    activate: bool
    reason: str
    at_ms: int
    elapsed_ms: int
    observed_tickets: int
    observed_heavy_tickets: int
    required_tickets: int
    required_heavy_tickets: int
    deadline_ms: int
    ad_hoc_signal: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "activate": self.activate,
            "reason": self.reason,
            "at_ms": self.at_ms,
            "elapsed_ms": self.elapsed_ms,
            "observed_tickets": self.observed_tickets,
            "observed_heavy_tickets": self.observed_heavy_tickets,
            "required_tickets": self.required_tickets,
            "required_heavy_tickets": self.required_heavy_tickets,
            "deadline_ms": self.deadline_ms,
            "ad_hoc_signal": self.ad_hoc_signal,
        }


@dataclass(frozen=True)
class ReturnedTicket:
    """An old-schedule ticket sent back to its reporting center after a switch."""

    slot_id: str
    center_id: str
    booth_code: str
    batch_id: str
    reason: str
    event_ts_ms: int | None
    from_policy_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "center_id": self.center_id,
            "booth_code": self.booth_code,
            "batch_id": self.batch_id,
            "reason": self.reason,
            "event_ts_ms": self.event_ts_ms,
            "from_policy_version": self.from_policy_version,
        }


@dataclass(frozen=True)
class SwitchResult:
    """Outcome of an isolated trial + adaptive decision + atomic switch/return."""

    switched: bool
    reason: str
    decision: ActivationDecision | None
    trial: TrialReport | None
    state_before: dict[str, Any] | None
    state_after: dict[str, Any] | None
    returned_tickets: tuple[ReturnedTicket, ...] = ()
    carried_ticket_ids: tuple[str, ...] = ()
    ledger_return_ids: tuple[str, ...] = ()
    switch_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, compact: bool = False) -> dict[str, Any]:
        return {
            "switched": self.switched,
            "reason": self.reason,
            "decision": self.decision.to_dict() if self.decision is not None else None,
            "trial": self.trial.to_dict(compact=compact) if self.trial is not None else None,
            "state_before": self.state_before,
            "state_after": self.state_after,
            "returned_tickets": [item.to_dict() for item in self.returned_tickets],
            "returned_count": len(self.returned_tickets),
            "carried_ticket_ids": list(self.carried_ticket_ids),
            "ledger_return_ids": list(self.ledger_return_ids),
            "switch_info": self.switch_info,
        }


GENESIS_WEIGHTS: tuple[str, ...] = ("0.25", "0.25", "-0.25", "-0.25")

PARITY_MODES_ALL: tuple[str, ...] = (
    "single_item",
    "micro_batch",
    "full_batch",
    "shuffled_order",
    "center_sharded",
)
PARITY_MODES_CHUNKED: tuple[str, ...] = (
    "micro_batch",
    "full_batch",
    "shuffled_order",
    "center_sharded",
)

POLICY_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "policy_version",
        "revision",
        "decimal_precision",
        "capacity_scale",
        "thickness_scale",
        "wait_scale",
        "examiner_scale",
        "min_scale_floor",
        "prior_strength",
        "sentinel_values",
        "base_lr",
        "decay_gamma",
        "max_grad_norm",
        "timeout_limit_sec",
        "min_bay_capacity",
        "soft_examiner_quota",
        "hard_examiner_quota",
        "heavy_coupon_mm",
        "heavy_tail_downweight",
        "late_grace_ms",
        "is_active",
    }
)


def policy_from_payload(
    payload: dict[str, Any],
    *,
    default_version: str = "v2-trial",
    default_revision: int = 2,
) -> "PolicyRuleSnapshot":
    """Build a PolicyRuleSnapshot from an HTTP/CLI JSON policy fragment.

    Unknown keys are ignored so forward-compatible callers never break the API;
    ``sentinel_values`` may arrive as a list.
    """

    from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot

    fragment = {k: v for k, v in (payload or {}).items() if k in POLICY_FIELD_NAMES}
    fragment.setdefault("policy_version", default_version)
    fragment.setdefault("revision", default_revision)
    if "sentinel_values" in fragment and fragment["sentinel_values"] is not None:
        fragment["sentinel_values"] = tuple(float(v) for v in fragment["sentinel_values"])
    return PolicyRuleSnapshot(**fragment)
