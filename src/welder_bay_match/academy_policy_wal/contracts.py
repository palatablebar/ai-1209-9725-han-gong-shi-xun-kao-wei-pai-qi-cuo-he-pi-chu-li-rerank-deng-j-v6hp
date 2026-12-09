"""Public data contracts and errors for the academy scheduling policy WAL ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class PolicyStoreError(RuntimeError):
    """Base error for scheduling policy ledger operations."""


class PolicyConflictError(PolicyStoreError):
    """Raised when an idempotency key is reused with a conflicting payload digest."""


class StaleRevisionError(PolicyStoreError):
    """Raised when a batch targets an outdated policy version or checkpoint revision."""


class FrozenBatchError(PolicyStoreError):
    """Raised when a retracted or rollback-frozen batch attempts to commit."""


@dataclass(frozen=True)
class PolicyRuleSnapshot:
    """Versioned scheduling, normalization, gradient step, and safety quota rules."""

    policy_version: str = "v1"
    revision: int = 1
    decimal_precision: int = 50
    capacity_scale: float = 100.0
    thickness_scale: float = 32.0
    wait_scale: float = 1800.0
    examiner_scale: float = 1.0
    min_scale_floor: float = 1e-6
    prior_strength: float = 4.0
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0)
    base_lr: float = 0.05
    decay_gamma: float = 0.98
    max_grad_norm: float = 2.5
    timeout_limit_sec: float = 1800.0
    min_bay_capacity: float = 1.0
    soft_examiner_quota: float = 0.85
    hard_examiner_quota: float = 1.25
    heavy_coupon_mm: float = 24.0
    heavy_tail_downweight: float = 0.65
    late_grace_ms: int = 60000
    is_active: bool = True

    def to_params_dict(self) -> dict[str, Any]:
        return {
            "decimal_precision": self.decimal_precision,
            "capacity_scale": self.capacity_scale,
            "thickness_scale": self.thickness_scale,
            "wait_scale": self.wait_scale,
            "examiner_scale": self.examiner_scale,
            "min_scale_floor": self.min_scale_floor,
            "prior_strength": self.prior_strength,
            "sentinel_values": list(self.sentinel_values),
            "base_lr": self.base_lr,
            "decay_gamma": self.decay_gamma,
            "max_grad_norm": self.max_grad_norm,
            "timeout_limit_sec": self.timeout_limit_sec,
            "min_bay_capacity": self.min_bay_capacity,
            "soft_examiner_quota": self.soft_examiner_quota,
            "hard_examiner_quota": self.hard_examiner_quota,
            "heavy_coupon_mm": self.heavy_coupon_mm,
            "heavy_tail_downweight": self.heavy_tail_downweight,
            "late_grace_ms": self.late_grace_ms,
        }

    @classmethod
    def from_parts(
        cls,
        policy_version: str,
        revision: int,
        params: dict[str, Any],
        is_active: bool = True,
    ) -> "PolicyRuleSnapshot":
        return cls(
            policy_version=policy_version,
            revision=int(revision),
            decimal_precision=int(params.get("decimal_precision", 50)),
            capacity_scale=float(params.get("capacity_scale", 100.0)),
            thickness_scale=float(params.get("thickness_scale", 32.0)),
            wait_scale=float(params.get("wait_scale", 1800.0)),
            examiner_scale=float(params.get("examiner_scale", 1.0)),
            min_scale_floor=float(params.get("min_scale_floor", 1e-6)),
            prior_strength=float(params.get("prior_strength", 4.0)),
            sentinel_values=tuple(float(v) for v in params.get("sentinel_values", (-999.0, -9999.0))),
            base_lr=float(params.get("base_lr", 0.05)),
            decay_gamma=float(params.get("decay_gamma", 0.98)),
            max_grad_norm=float(params.get("max_grad_norm", 2.5)),
            timeout_limit_sec=float(params.get("timeout_limit_sec", 1800.0)),
            min_bay_capacity=float(params.get("min_bay_capacity", 1.0)),
            soft_examiner_quota=float(params.get("soft_examiner_quota", 0.85)),
            hard_examiner_quota=float(params.get("hard_examiner_quota", 1.25)),
            heavy_coupon_mm=float(params.get("heavy_coupon_mm", 24.0)),
            heavy_tail_downweight=float(params.get("heavy_tail_downweight", 0.65)),
            late_grace_ms=int(params.get("late_grace_ms", 60000)),
            is_active=is_active,
        )


@dataclass(frozen=True)
class CheckpointRecord:
    """Persisted ranking weight checkpoint bound to a policy version and revision."""

    checkpoint_id: str
    policy_version: str
    revision: int
    step_index: int
    weights: tuple[str, ...]
    grad_digest: str
    created_at: str


@dataclass(frozen=True)
class BatchCommitRecord:
    """Idempotent batch commit ledger entry."""

    batch_id: str
    payload_digest: str
    policy_version: str
    base_revision: int
    resulting_revision: int
    status: str
    summary: dict[str, Any] = field(default_factory=dict)
    idempotent_replay: bool = False


@dataclass(frozen=True)
class AuditJournalEntry:
    """Append-only WAL audit entry for policy transitions, commits, and freezes."""

    seq: int
    event_type: str
    batch_id: str
    policy_version: str
    revision: int
    detail: dict[str, Any]
    created_at: str
