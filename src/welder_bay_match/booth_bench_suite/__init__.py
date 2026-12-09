"""Public facade for 5-way parity verification, O(N) linear bench, and fault replay."""

from .contracts import FaultReplayReport, FiveWayParityReport, LinearBenchReport
from .service import BoothBenchRunner

__all__ = [
    "BoothBenchRunner",
    "FaultReplayReport",
    "FiveWayParityReport",
    "LinearBenchReport",
]
