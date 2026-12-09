"""Public contracts for 5-way parity verification, O(N) linear bench, and fault replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FiveWayParityReport:
    """Comparison across single-item, micro-batch, full-batch, shuffled, and center-sharded modes."""

    all_matched: bool
    max_weight_diff: float
    digests: dict[str, str]
    weights_by_mode: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_matched": self.all_matched,
            "max_weight_diff": self.max_weight_diff,
            "digests": dict(self.digests),
            "weights_by_mode": {k: list(v) for k, v in self.weights_by_mode.items()},
        }


@dataclass(frozen=True)
class LinearBenchReport:
    """Throughput, P95 batch latency, and tracemalloc peak memory metrics."""

    items: int
    batch_size: int
    batches: int
    elapsed_ms: float
    items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "items_per_sec": round(self.items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Aggregated outcome of adversarial numerical, window, and rollback fault replays."""

    all_passed: bool
    checks: dict[str, bool]
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "checks": dict(self.checks),
            "details": dict(self.details),
        }
