"""Verification runner for 5-way batch invariance, tracemalloc bench, and fault replay."""

from __future__ import annotations

from decimal import Decimal
import math
import random
import time
import tracemalloc
from typing import Sequence

from welder_bay_match.academy_policy_wal import FrozenBatchError, PolicyRuleSnapshot
from welder_bay_match.booth_pad_norm import BoothNormalizer
from welder_bay_match.center_decimal_red import CenterDecimalReducer
from welder_bay_match.exam_audit_diff import WelderBayMatchCoordinator
from welder_bay_match.exam_slot_intake import ExamSlotTicket, SlotIntakeEngine, WindowPolicy, WindowViolationError
from welder_bay_match.safety_quota_gate import SafetyQuotaGate
from welder_bay_match.schedule_grad_step import ScheduleGradStepper

from .contracts import FaultReplayReport, FiveWayParityReport, LinearBenchReport


class BoothBenchRunner:
    """Exercises 5-way rearrangement equivalence, linear scaling, and fault isolation."""

    def __init__(self) -> None:
        self.intake = SlotIntakeEngine()
        self.normalizer = BoothNormalizer()
        self.reducer = CenterDecimalReducer()
        self.stepper = ScheduleGradStepper(self.reducer)
        self.gate = SafetyQuotaGate()

    def build_sample_tickets(
        self,
        count: int,
        base_ts_ms: int = 1_730_000_000_000,
        seed: int = 9725,
    ) -> tuple[ExamSlotTicket, ...]:
        rng = random.Random(seed)
        centers = ("CTR-EAST", "CTR-NORTH", "CTR-SOUTH", "CTR-WEST")
        grades = ("Q235-10MM", "Q345-16MM", "SUS304-8MM", "16MnR-26MM")
        tickets: list[ExamSlotTicket] = []
        for idx in range(count):
            center = centers[idx % len(centers)]
            grade = grades[idx % len(grades)]
            thickness = 26.0 if "26MM" in grade else float(8 + (idx % 12))
            tickets.append(
                ExamSlotTicket(
                    slot_id=f"WB-{idx:05d}",
                    center_id=center,
                    booth_code=f"BAY-{(idx % 12) + 1:02d}",
                    coupon_grade=grade,
                    examiner_id=f"EXM-{(idx % 6) + 1:02d}",
                    event_ts_ms=base_ts_ms + (idx % 500) * 100,
                    bay_capacity=round(40.0 + rng.uniform(5.0, 55.0), 3),
                    coupon_thickness_mm=thickness,
                    wait_elapsed_sec=round(rng.uniform(30.0, 950.0), 2),
                    examiner_load_ratio=round(rng.uniform(0.25, 0.95), 3),
                    match_affinity=round(rng.uniform(-0.8, 0.95), 4),
                    sample_weight=round(rng.uniform(0.5, 2.0), 3),
                    is_padding=False,
                )
            )
        return tuple(tickets)

    def _run_chunked_outcome(
        self,
        chunks: Sequence[Sequence[ExamSlotTicket]],
        weights: tuple[str, ...],
        step_index: int,
        policy: PolicyRuleSnapshot,
    ) -> tuple[str, tuple[str, ...]]:
        screened_chunks = []
        for chunk in chunks:
            norm = self.normalizer.normalize_batch(chunk, policy)
            screened = self.gate.screen_samples(norm.samples, policy)
            screened_chunks.append(screened.screened_samples)
        outcome = self.stepper.accumulate_and_step(screened_chunks, weights, step_index, policy)
        return outcome.reduction_digest, outcome.updated_weights

    def verify_five_way_parity(
        self,
        tickets: Sequence[ExamSlotTicket],
        micro_batch_size: int = 4,
        policy: PolicyRuleSnapshot | None = None,
        weights: tuple[str, ...] = ("0.25", "0.25", "-0.25", "-0.25"),
        step_index: int = 0,
        seed: int = 42,
    ) -> FiveWayParityReport:
        active_policy = policy or PolicyRuleSnapshot()
        base_ts = min((t.event_ts_ms for t in tickets if not t.is_padding), default=0)

        single_chunks = self.intake.partition_micro_batches(tickets, batch_size=1, pad_tail=False, base_ts_ms=base_ts)
        micro_chunks = self.intake.partition_micro_batches(
            tickets, batch_size=max(1, micro_batch_size), pad_tail=True, base_ts_ms=base_ts
        )
        full_chunks = [tuple(tickets)] if tickets else []
        shuffled = list(tickets)
        random.Random(seed).shuffle(shuffled)
        shuffled_chunks = self.intake.partition_micro_batches(
            shuffled, batch_size=max(1, micro_batch_size), pad_tail=True, base_ts_ms=base_ts
        )
        shard_map = self.intake.split_by_center_shard(tickets)
        shard_chunks = [shard_map[key] for key in sorted(shard_map)]

        modes = {
            "single_item": single_chunks,
            "micro_batch": micro_chunks,
            "full_batch": full_chunks,
            "shuffled_order": shuffled_chunks,
            "center_sharded": shard_chunks,
        }
        digests: dict[str, str] = {}
        weights_by_mode: dict[str, tuple[str, ...]] = {}
        for mode_name, mode_chunks in modes.items():
            digest, updated = self._run_chunked_outcome(mode_chunks, weights, step_index, active_policy)
            digests[mode_name] = digest
            weights_by_mode[mode_name] = updated

        ref_weights = weights_by_mode["single_item"]
        ref_digest = digests["single_item"]
        max_diff = 0.0
        for w_vec in weights_by_mode.values():
            for idx in range(4):
                diff = abs(float(Decimal(w_vec[idx]) - Decimal(ref_weights[idx])))
                if diff > max_diff:
                    max_diff = diff
        all_matched = (
            len(set(digests.values())) == 1
            and all(w == ref_weights for w in weights_by_mode.values())
            and digests["full_batch"] == ref_digest
            and max_diff == 0.0
        )
        return FiveWayParityReport(
            all_matched=all_matched,
            max_weight_diff=max_diff,
            digests=digests,
            weights_by_mode=weights_by_mode,
        )

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50) -> LinearBenchReport:
        policy = PolicyRuleSnapshot()
        tickets = self.build_sample_tickets(items)
        chunks = self.intake.partition_micro_batches(tickets, batch_size=max(1, batch_size), pad_tail=True)
        weights = ("0.25", "0.25", "-0.25", "-0.25")
        batch_latencies_ms: list[float] = []

        tracemalloc.start()
        t0 = time.perf_counter()
        shards = []
        for idx, chunk in enumerate(chunks):
            b0 = time.perf_counter()
            norm = self.normalizer.normalize_batch(chunk, policy)
            screened = self.gate.screen_samples(norm.samples, policy)
            shard = self.reducer.reduce_samples(screened.screened_samples, weights, policy, shard_id=f"B-{idx}")
            shards.append(shard)
            batch_latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        merged = self.reducer.merge_shards(shards, policy)
        _ = self.stepper.apply_reduction(merged, weights, 0, policy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ordered_lat = sorted(batch_latencies_ms)
        p95_idx = min(len(ordered_lat) - 1, int(0.95 * len(ordered_lat))) if ordered_lat else 0
        p95_ms = ordered_lat[p95_idx] if ordered_lat else 0.0
        ips = (items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return LinearBenchReport(
            items=items,
            batch_size=batch_size,
            batches=len(chunks),
            elapsed_ms=elapsed_ms,
            items_per_sec=ips,
            p95_batch_ms=p95_ms,
            peak_memory_kib=peak_bytes / 1024.0,
        )

    def run_fault_replay(self) -> FaultReplayReport:
        policy = PolicyRuleSnapshot()
        base_tickets = self.build_sample_tickets(24)
        parity = self.verify_five_way_parity(base_tickets, micro_batch_size=5, policy=policy)

        offset_vals = [1e13 + 0.25, 1e13 + 0.75, 1e13 + 1.5]
        moments = self.normalizer.compute_shifted_moments(offset_vals, policy)
        offset_ok = abs(float(moments.mean_value - Decimal("10000000000000.833333333333333333"))) < 1e-6 and moments.variance_value > Decimal("0")

        sentinel_ticket = ExamSlotTicket(
            "WB-SENT", "CTR-EAST", "BAY-01", "Q235-10MM", "EXM-01",
            1_730_000_000_100, -999.0, 12.0, 100.0, 0.5, 0.4, 1.0, False
        )
        nan_ticket = ExamSlotTicket(
            "WB-NAN", "CTR-EAST", "BAY-02", "Q235-10MM", "EXM-01",
            1_730_000_000_200, math.nan, 12.0, 100.0, 0.5, 0.4, 1.0, False
        )
        norm_sentinel = self.normalizer.normalize_batch([sentinel_ticket, nan_ticket], policy)
        sentinel_ok = norm_sentinel.sentinel_filtered_count == 2 and norm_sentinel.valid_count == 0

        window_rejected = False
        try:
            self.intake.ingest_batch(
                "WIN-BAD",
                [ExamSlotTicket("WB-FUT", "CTR-EAST", "BAY-01", "Q235", "EXM-1", 2000, 50.0, 10.0, 60.0, 0.5, 0.5)],
                WindowPolicy(1000, 1500, 100),
                "v1",
                1,
            )
        except WindowViolationError:
            window_rejected = True

        coord = WelderBayMatchCoordinator(db_path=":memory:")
        try:
            win = WindowPolicy(1_730_000_000_000, 1_730_000_100_000, 60_000)
            coord.process_batch("B-V1", base_tickets[:6], win, policy_version="v1", base_revision=1)
            coord.publish_policy(PolicyRuleSnapshot(policy_version="v2", base_lr=0.08))
            coord.process_batch("B-V2", base_tickets[6:12], win, policy_version="v2", base_revision=3)
            rb = coord.rollback_policy("v1", retract_batch_ids=("B-V2",), reason="fault_replay")
            stale_blocked = False
            try:
                coord.process_batch("B-V2", base_tickets[6:12], win, policy_version="v2", base_revision=3)
            except FrozenBatchError:
                stale_blocked = True
            stale_rev_diff = coord.process_batch("B-STALE", base_tickets[12:18], win, policy_version="v2", base_revision=3)
            rollback_ok = stale_blocked and not stale_rev_diff.commit_allowed and "B-V2" in rb["frozen_batches"]
        finally:
            coord.close()

        checks = {
            "five_way_parity": parity.all_matched,
            "large_offset_moments": offset_ok,
            "sentinel_isolation": sentinel_ok,
            "future_window_rejected": window_rejected,
            "rollback_freezes_stale": rollback_ok,
        }
        return FaultReplayReport(
            all_passed=all(checks.values()),
            checks=checks,
            details={"parity_max_diff": parity.max_weight_diff, "moments_std": str(moments.scale_std)},
        )
