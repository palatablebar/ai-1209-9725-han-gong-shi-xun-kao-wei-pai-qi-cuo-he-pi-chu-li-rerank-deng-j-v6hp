"""Public contracts for end-to-end reconciliation diff and audit journal orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AuditReconciliationDiff:
    """Pre/post batch reconciliation summary and parity comparison."""

    batch_id: str
    policy_version: str
    base_revision: int
    resulting_revision: int
    active_count: int
    padding_masked_count: int
    sentinel_filtered_count: int
    quarantined_count: int
    heavy_tail_preserved_count: int
    step_applied: bool
    idempotent_replay: bool
    commit_allowed: bool
    block_reason: str | None
    pre_weights: tuple[str, ...]
    post_weights: tuple[str, ...]
    weight_deltas: tuple[str, ...]
    micro_full_parity_match: bool
    reduction_digest: str
    top_ranked_slots: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "policy_version": self.policy_version,
            "base_revision": self.base_revision,
            "resulting_revision": self.resulting_revision,
            "active_count": self.active_count,
            "padding_masked_count": self.padding_masked_count,
            "sentinel_filtered_count": self.sentinel_filtered_count,
            "quarantined_count": self.quarantined_count,
            "heavy_tail_preserved_count": self.heavy_tail_preserved_count,
            "step_applied": self.step_applied,
            "idempotent_replay": self.idempotent_replay,
            "commit_allowed": self.commit_allowed,
            "block_reason": self.block_reason,
            "pre_weights": list(self.pre_weights),
            "post_weights": list(self.post_weights),
            "weight_deltas": list(self.weight_deltas),
            "micro_full_parity_match": self.micro_full_parity_match,
            "reduction_digest": self.reduction_digest,
            "top_ranked_slots": list(self.top_ranked_slots),
        }


@dataclass(frozen=True)
class AcademyStateView:
    """Current live state of active policy, checkpoint weights, and batch ledger counts."""

    policy_version: str
    revision: int
    step_index: int
    weights: tuple[str, ...]
    grad_digest: str
    committed_batches: int
    frozen_batches: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "revision": self.revision,
            "step_index": self.step_index,
            "weights": list(self.weights),
            "grad_digest": self.grad_digest,
            "committed_batches": self.committed_batches,
            "frozen_batches": self.frozen_batches,
        }
