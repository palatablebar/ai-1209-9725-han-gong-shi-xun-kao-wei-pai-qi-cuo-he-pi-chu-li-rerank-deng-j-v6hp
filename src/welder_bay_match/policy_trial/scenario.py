"""Deterministic 1000-ticket trial scenario with adaptive activation and switch returns.

This module powers ``python3 -m welder_bay_match.cli trial`` and the budget
acceptance checks.  Everything is deterministic (fixed seed, virtual business
clock, no sleeps); the only wall-clock measurement is the trial compute itself.
"""

from __future__ import annotations

import time
import tracemalloc
from typing import Any

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_bench_suite import BoothBenchRunner
from welder_bay_match.exam_audit_diff import WelderBayMatchCoordinator
from welder_bay_match.exam_slot_intake import ExamSlotTicket, WindowPolicy

from .contracts import (
    GENESIS_WEIGHTS,
    PARITY_MODES_ALL,
    TrialObservation,
    TrialWindowConfig,
)
from .service import PolicySwitchOrchestrator, PolicyTrialRunner, TrialWindowController

START_MS = 1_730_000_000_000


def build_scenario_corpus(items: int = 1000, seed: int = 2611) -> tuple[ExamSlotTicket, ...]:
    """``items`` tickets: a deterministic mixed base plus a few rare thick plates.

    The base builder's thickest standard coupon is 26 mm; the three injected
    plates at 31/35/42 mm are the rare heavy class under the candidate's
    30 mm threshold.
    """
    rare_count = 3
    base = BoothBenchRunner().build_sample_tickets(max(1, items - rare_count), seed=seed)
    rare = (
        ExamSlotTicket(
            "HEAVY-RARE-001", "CTR-WEST", "BAY-11", "16MnR-42MM", "EXM-09",
            START_MS + 45_000, 70.0, 42.0, 420.0, 0.92, 0.91, 1.25,
        ),
        ExamSlotTicket(
            "HEAVY-RARE-002", "CTR-NORTH", "BAY-12", "16MnR-35MM", "EXM-10",
            START_MS + 47_000, 68.0, 35.0, 380.0, 0.88, 0.88, 1.1,
        ),
        ExamSlotTicket(
            "HEAVY-RARE-003", "CTR-EAST", "BAY-10", "Q345-31MM", "EXM-11",
            START_MS + 49_000, 66.0, 31.0, 360.0, 0.81, 0.86, 1.0,
        ),
    )
    return tuple(base) + rare[: max(0, min(rare_count, items - len(base)))]


def _alternative_activation_paths(candidate: PolicyRuleSnapshot) -> dict[str, Any]:
    runner = BoothBenchRunner()
    normal = runner.build_sample_tickets(997, seed=4242)

    # Path A: evidence never arrives before the ad-hoc session deadline ->
    # the system activates at the deadline so the temporary add-session is
    # not missed.
    deadline_cfg = TrialWindowConfig(
        start_ms=START_MS, max_wait_ms=10_000, min_tickets=200,
        min_heavy_tickets=1, ad_hoc_deadline_ms=START_MS + 8_000,
    )
    deadline_ctl = TrialWindowController(deadline_cfg)
    deadline_decision = deadline_ctl.observe(
        TrialObservation(at_ms=START_MS + 8_001, tickets=normal), candidate
    )

    # Path B: plain trial cap reached without heavy evidence -> deadline.
    cap_cfg = TrialWindowConfig(start_ms=START_MS, max_wait_ms=5_000, min_tickets=200, min_heavy_tickets=1)
    cap_ctl = TrialWindowController(cap_cfg)
    cap_decision = cap_ctl.observe(
        TrialObservation(at_ms=START_MS + 5_001, tickets=normal[:300]), candidate
    )

    # Path C: an explicit ad-hoc add-session signal forces immediate activation
    # once a minimum viable report wave is present (the ordinary quorum is set
    # above the observed wave so the signal, not coverage, is the trigger).
    adhoc_cfg = TrialWindowConfig(
        start_ms=START_MS, max_wait_ms=60_000, min_tickets=500, min_heavy_tickets=0,
        ad_hoc_min_tickets=1,
    )
    adhoc_ctl = TrialWindowController(adhoc_cfg)
    adhoc_ctl.observe(TrialObservation(at_ms=START_MS + 500, tickets=normal[:300]), candidate)
    adhoc_decision = adhoc_ctl.observe(
        TrialObservation(at_ms=START_MS + 1_200, tickets=(), ad_hoc=True), candidate
    )
    return {
        "ad_hoc_deadline_path": deadline_decision.to_dict(),
        "trial_cap_deadline_path": cap_decision.to_dict(),
        "ad_hoc_signal_path": adhoc_decision.to_dict(),
    }


def run_deterministic_trial_scenario(
    *,
    items: int = 1000,
    batch_size: int = 50,
    seed: int = 2611,
    time_limit_ms: float = 1000.0,
    memory_limit_kib: float = 4096.0,
    parity_modes: tuple[str, ...] = PARITY_MODES_ALL,
) -> dict[str, Any]:
    """Run the full narrative scenario and return object-rich results.

    The returned dict contains ``budget_trial`` and ``switch`` domain objects;
    the CLI serializes them through their ``to_dict`` methods.
    """
    trial_runner = PolicyTrialRunner()
    candidate = PolicyRuleSnapshot(
        policy_version="v2-trial",
        revision=2,
        base_lr=0.08,
        soft_examiner_quota=0.80,
        hard_examiner_quota=1.10,
        heavy_coupon_mm=30.0,
        heavy_tail_downweight=0.65,
    )

    # --- budgeted 1000-ticket trial -------------------------------------------
    # Build the corpus once (mirrors the bench convention: input materialization
    # is not part of the traced compute peak).  The 1 s SLA is measured on an
    # unprofiled run because tracemalloc perturbs allocation-heavy Decimal
    # workloads by an order of magnitude; the 4 MiB peak is measured on a
    # dedicated identical run under tracemalloc.
    corpus = build_scenario_corpus(items=items, seed=seed)
    timing_started = time.perf_counter()
    budget_report = trial_runner.run_trial(
        corpus,
        candidate,
        weights=GENESIS_WEIGHTS,
        step_index=0,
        micro_batch_size=batch_size,
        verify_parity=True,
        parity_modes=parity_modes,
    )
    elapsed_ms = (time.perf_counter() - timing_started) * 1000.0

    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start(1)
    trial_runner.run_trial(
        corpus,
        candidate,
        weights=GENESIS_WEIGHTS,
        step_index=0,
        micro_batch_size=batch_size,
        verify_parity=True,
        parity_modes=parity_modes,
    )
    _, peak_bytes = tracemalloc.get_traced_memory()
    if not already_tracing:
        tracemalloc.stop()
    peak_kib = peak_bytes / 1024.0
    budget = {
        "items": len(corpus),
        "batch_size": batch_size,
        "parity_modes": list(parity_modes),
        "elapsed_ms": round(elapsed_ms, 3),
        "peak_memory_kib": round(peak_kib, 2),
        "time_limit_ms": time_limit_ms,
        "memory_limit_kib": memory_limit_kib,
        "within_time_limit": elapsed_ms <= time_limit_ms,
        "within_memory_limit": peak_kib <= memory_limit_kib,
    }

    # --- adaptive activation timeline: early wave lacks rare thick plates ---
    # Wave slicing/quorum scale with ``items`` so the scenario is coherent at
    # any size; at items=1000 this is exactly the 600 / 399+2 / 1 narrative.
    early_count = max(1, int(items) * 3 // 5)
    quorum = min(200, max(1, int(items) // 2))
    window_cfg = TrialWindowConfig(
        start_ms=START_MS,
        max_wait_ms=10_000,
        min_tickets=quorum,
        min_heavy_tickets=1,
        ad_hoc_deadline_ms=START_MS + 8_000,
    )
    controller = TrialWindowController(window_cfg)
    wave_early = TrialObservation(at_ms=START_MS + 1_000, tickets=corpus[:early_count])
    decision_early = controller.observe(wave_early, candidate)
    wave_heavy = TrialObservation(
        at_ms=START_MS + 3_000, tickets=corpus[early_count : len(corpus) - 1]
    )
    decision_heavy = controller.observe(wave_heavy, candidate)
    wave_tail = TrialObservation(at_ms=START_MS + 4_000, tickets=corpus[-1:])
    decision_tail = controller.observe(wave_tail, candidate)
    timeline = [decision_early.to_dict(), decision_heavy.to_dict(), decision_tail.to_dict()]
    alternative_paths = _alternative_activation_paths(candidate)

    # --- real ledger-backed switch with expired old-ticket returns ---
    coord = WelderBayMatchCoordinator(db_path=":memory:")
    try:
        old_window = WindowPolicy(START_MS, START_MS + 100_000, 60_000)
        old_expired = (
            ExamSlotTicket("OLD-EXP-1", "CTR-EAST", "BAY-01", "Q235-12MM", "EXM-1", START_MS + 10_000, 60.0, 12.0, 200.0, 0.5, 0.7),
            ExamSlotTicket("OLD-EXP-2", "CTR-NORTH", "BAY-02", "Q235-12MM", "EXM-1", START_MS + 11_000, 60.0, 12.0, 200.0, 0.5, 0.7),
            ExamSlotTicket("OLD-EXP-3", "CTR-SOUTH", "BAY-03", "Q345-16MM", "EXM-2", START_MS + 12_000, 60.0, 16.0, 200.0, 0.5, 0.7),
            ExamSlotTicket("OLD-EXP-4", "CTR-WEST", "BAY-04", "Q235-12MM", "EXM-3", START_MS + 13_000, 60.0, 12.0, 200.0, 0.5, 0.7),
            ExamSlotTicket("OLD-EXP-5", "CTR-EAST", "BAY-05", "Q345-16MM", "EXM-4", START_MS + 14_000, 60.0, 16.0, 200.0, 0.5, 0.7),
        )
        old_carried = (
            ExamSlotTicket("OLD-KEEP-1", "CTR-EAST", "BAY-06", "Q345-16MM", "EXM-5", START_MS + 50_000, 60.0, 16.0, 200.0, 0.5, 0.7),
            ExamSlotTicket("OLD-KEEP-2", "CTR-WEST", "BAY-08", "16MnR-26MM", "EXM-6", START_MS + 60_000, 60.0, 26.0, 200.0, 0.9, 0.8),
        )
        coord.process_batch(
            "OLD-SCHEDULE-BATCH",
            old_expired + old_carried,
            old_window,
            policy_version="v1",
            base_revision=1,
            micro_batch_size=4,
        )

        state_before_trial = coord.academy_state()
        isolation_probe = trial_runner.run_trial(
            corpus, candidate, weights=GENESIS_WEIGHTS, step_index=0, verify_parity=False, micro_batch_size=batch_size
        )
        state_after_trial = coord.academy_state()
        ledger_isolated = (
            state_before_trial.revision == state_after_trial.revision
            and state_before_trial.weights == state_after_trial.weights
            and state_before_trial.committed_batches == state_after_trial.committed_batches
            and state_before_trial.frozen_batches == state_after_trial.frozen_batches
        )
        # The isolation probe must still produce a full re-ranked board.
        isolation_board_ids = {entry.slot_id for entry in isolation_probe.board}
        ledger_isolated = ledger_isolated and all(t.slot_id in isolation_board_ids for t in corpus)

        orchestrator = PolicySwitchOrchestrator(coord, trial_runner)
        switch = orchestrator.decide_and_switch(
            candidate,
            corpus + old_carried,
            old_tickets=old_expired,
            observations=[wave_early, wave_heavy, wave_tail],
            now_ms=START_MS + 200_000,
            window_end_ms=START_MS + 100_000,
            late_grace_ms=60_000,
            old_batch_id="OLD-SCHEDULE-BATCH",
            config=window_cfg,
            reason="adaptive_trial_promotion",
            verify_parity=False,
            micro_batch_size=batch_size,
        )
        returned_rows = coord.store.recent_ticket_returns(limit=20)
        audit_events = [entry.event_type for entry in coord.store.recent_audit(limit=100)]
        switch_board_ids = {entry.slot_id for entry in switch.trial.board} if switch.trial else set()
        carried_reranked = all(ticket.slot_id in switch_board_ids for ticket in old_carried)

        checks = {
            "budget_time_within_1s": budget["within_time_limit"],
            "budget_memory_within_4mib": budget["within_memory_limit"],
            "trial_five_way_rank_parity": bool(budget_report.parity and budget_report.parity.all_matched),
            "early_wave_not_activated": decision_early.activate is False,
            "heavy_evidence_triggers_activation": decision_heavy.activate is True
            and decision_heavy.reason == "heavy_coverage_met",
            "deadline_paths_activate": all(
                path["activate"] for path in alternative_paths.values()
            ),
            "trial_does_not_mutate_ledger": ledger_isolated,
            "switch_publishes_candidate": bool(
                switch.switched
                and switch.state_after is not None
                and switch.state_after["policy_version"] == "v2-trial"
            ),
            "expired_old_tickets_returned": len(switch.returned_tickets) == len(old_expired) == len(returned_rows),
            "returns_recorded_in_audit": "TICKETS_RETURNED" in audit_events,
            "carried_old_tickets_reranked": carried_reranked,
            "switch_trial_accounting_reconciles": (
                switch.trial is not None
                and switch.trial.accounting.input_count
                == switch.trial.accounting.to_dict()["accounted_count"]
            ),
        }
        all_passed = all(checks.values())
    finally:
        coord.close()

    return {
        "candidate": candidate,
        "corpus_size": len(corpus),
        "rare_heavy_ids": ["HEAVY-RARE-001", "HEAVY-RARE-002", "HEAVY-RARE-003"],
        "timeline": timeline,
        "alternative_paths": alternative_paths,
        "budget": budget,
        "budget_trial": budget_report,
        "switch": switch,
        "checks": checks,
        "all_passed": all_passed,
    }
