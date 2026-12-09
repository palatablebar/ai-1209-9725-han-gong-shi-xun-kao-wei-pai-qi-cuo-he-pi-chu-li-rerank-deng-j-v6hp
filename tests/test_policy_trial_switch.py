"""Tests for ledger-isolated policy trials, adaptive activation, switch returns, and concurrency."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from decimal import Decimal

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_bench_suite import BoothBenchRunner
from welder_bay_match.cli import main as cli_main
from welder_bay_match.exam_audit_diff import WelderBayMatchCoordinator
from welder_bay_match.exam_slot_intake import ExamSlotTicket, WindowPolicy
from welder_bay_match.http_api import AcademyHttpRouter
from welder_bay_match.policy_trial import (
    PolicySwitchOrchestrator,
    PolicyTrialRunner,
    TrialObservation,
    TrialWindowConfig,
    TrialWindowController,
)
from welder_bay_match.policy_trial.scenario import START_MS, build_scenario_corpus


def _ticket(
    slot_id: str,
    *,
    center: str = "CTR-EAST",
    booth: str = "BAY-01",
    grade: str = "Q235-12MM",
    ts: int = 173_000_000_000 + 10_000,
    capacity: float = 60.0,
    thickness: float = 12.0,
    wait_sec: float = 200.0,
    load: float = 0.5,
    affinity: float = 0.7,
    weight: float = 1.0,
    padding: bool = False,
) -> ExamSlotTicket:
    return ExamSlotTicket(
        slot_id=slot_id,
        center_id=center,
        booth_code=booth,
        coupon_grade=grade,
        examiner_id="EXM-01",
        event_ts_ms=ts,
        bay_capacity=capacity,
        coupon_thickness_mm=thickness,
        wait_elapsed_sec=wait_sec,
        examiner_load_ratio=load,
        match_affinity=affinity,
        sample_weight=weight,
        is_padding=padding,
    )


class TestTrialAccountingAndRuleChange(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = PolicyTrialRunner()

    def _corpus(self) -> list[ExamSlotTicket]:
        return [
            _ticket("OK-1", thickness=12.0, load=0.4),
            _ticket("HEAVY-1", grade="16MnR-28MM", thickness=28.0, load=0.6, weight=2.0),
            _ticket("HEAVY-2", grade="16MnR-36MM", thickness=36.0, load=0.7),
            _ticket("OVERLOAD-1", load=1.5),
            _ticket("TIMEOUT-1", wait_sec=2400.0),
            _ticket("LOWCAP-1", capacity=0.2),
            _ticket("SENTINEL-1", capacity=-999.0),
            _ticket("PAD-1", padding=True, capacity=999999.0, thickness=88.0, load=9.5),
        ]

    def test_every_ticket_accounted_under_default_rules(self) -> None:
        report = self.runner.run_trial(self._corpus(), PolicyRuleSnapshot(), micro_batch_size=2)
        acct = report.accounting.to_dict()
        self.assertEqual(acct["input_count"], 8)
        self.assertEqual(acct["accounted_count"], 8)
        board_ids = [entry.slot_id for entry in report.board]
        self.assertEqual(len(board_ids), len(set(board_ids)))
        self.assertEqual(set(board_ids), {t.slot_id for t in self._corpus()})
        statuses = {entry.slot_id: entry.status for entry in report.board}
        reasons = {
            entry.slot_id: entry.exclusion_reason
            for entry in report.board
            if entry.status == "quarantined"
        }
        self.assertEqual(statuses["OVERLOAD-1"], "quarantined")
        self.assertEqual(reasons["OVERLOAD-1"], "examiner_overload")
        self.assertEqual(reasons["TIMEOUT-1"], "timeout_exceeded")
        self.assertEqual(reasons["LOWCAP-1"], "insufficient_bay_capacity")
        self.assertEqual(statuses["SENTINEL-1"], "sentinel_filtered")
        self.assertEqual(statuses["PAD-1"], "padding")
        # Rare thick plates are preserved and downweighted, never dropped.
        heavy = {e.slot_id: e for e in report.board if e.slot_id.startswith("HEAVY")}
        self.assertTrue(all(e.rank is not None for e in heavy.values()))
        self.assertEqual({e.status for e in heavy.values()}, {"downweighted"})
        self.assertEqual(Decimal(heavy["HEAVY-1"].effective_weight), Decimal("1.30"))

    def test_threshold_or_cap_change_never_silently_drops_board_rows(self) -> None:
        corpus = self._corpus()
        base = self.runner.run_trial(corpus, PolicyRuleSnapshot(policy_version="v1"), verify_parity=False)
        # Raise the thick-plate threshold above the rare plates: they become
        # ordinary ranked tickets instead of disappearing.
        raised = self.runner.run_trial(
            corpus,
            PolicyRuleSnapshot(policy_version="v2", revision=2, heavy_coupon_mm=40.0),
            verify_parity=False,
        )
        base_ids = {e.slot_id for e in base.board}
        raised_ids = {e.slot_id for e in raised.board}
        self.assertEqual(base_ids, raised_ids)
        heavy_under_raised = {e.slot_id: e.status for e in raised.board if e.slot_id.startswith("HEAVY")}
        self.assertEqual(heavy_under_raised, {"HEAVY-1": "ranked", "HEAVY-2": "ranked"})

        # Tighten the examiner cap: overload class grows, but every newly
        # quarantined ticket remains visible on the board with an explicit reason.
        tight = self.runner.run_trial(
            corpus,
            PolicyRuleSnapshot(policy_version="v3", revision=3, hard_examiner_quota=0.6),
            verify_parity=False,
        )
        tight_ids = {e.slot_id for e in tight.board}
        self.assertEqual(tight_ids, base_ids)
        tight_status = {e.slot_id: (e.status, e.exclusion_reason) for e in tight.board}
        self.assertEqual(tight_status["HEAVY-2"][0], "quarantined")
        self.assertEqual(tight_status["HEAVY-2"][1], "examiner_overload")
        self.assertEqual(tight.accounting.to_dict()["accounted_count"], len(corpus))

    def test_candidate_trial_does_not_require_ledger(self) -> None:
        # A runner has no store reference at all: concurrent-safe by construction.
        report = self.runner.run_trial(self._corpus(), PolicyRuleSnapshot(policy_version="x"), verify_parity=False)
        self.assertEqual(report.candidate_version, "x")
        self.assertTrue(report.board)


class TestRankAndWeightParity(unittest.TestCase):
    def test_five_way_modes_match_rank_sequence_weights_and_digest(self) -> None:
        runner = PolicyTrialRunner()
        tickets = [
            _ticket(f"R-{i:03d}", center=f"CTR-{['EAST', 'NORTH', 'SOUTH', 'WEST'][i % 4]}",
                    booth=f"BAY-{i % 12 + 1:02d}",
                    grade=("16MnR-30MM" if i % 9 == 0 else "Q235-12MM"),
                    ts=START_MS + i * 1000,
                    thickness=(30.0 if i % 9 == 0 else 10.0 + (i % 10)),
                    load=0.3 + (i % 7) * 0.12,
                    affinity=0.2 + (i % 11) * 0.06,
                    weight=0.5 + (i % 5) * 0.25)
            for i in range(36)
        ]
        policy = PolicyRuleSnapshot(policy_version="v2", revision=4, base_lr=0.07, heavy_coupon_mm=28.0)
        report = runner.run_trial(tickets, policy, weights=("0.25", "0.25", "-0.25", "-0.25"),
                                  step_index=2, micro_batch_size=5, verify_parity=True)
        parity = report.parity
        self.assertIsNotNone(parity)
        self.assertTrue(parity.all_matched)
        self.assertEqual(parity.mode_count, 5)
        self.assertEqual(parity.max_weight_diff, 0.0)
        # The full-batch parity reference reproduces the main whole-batch result.
        self.assertEqual(parity.weights, report.post_weights)
        self.assertEqual(parity.digest, report.reduction_digest)
        board_ranks = tuple(e.slot_id for e in report.board if e.rank is not None)
        self.assertEqual(parity.rank_order, board_ranks)
        # Every rearrangement mode reports the exact same rank sequence.
        for mode, order in parity.mode_rank_orders.items():
            self.assertEqual(order, parity.rank_order, msg=mode)
            self.assertEqual(parity.mode_weights[mode], report.post_weights, msg=mode)

    def test_shuffled_split_1000_ticket_rank_parity_is_fast_and_lean(self) -> None:
        runner = PolicyTrialRunner()
        corpus = build_scenario_corpus(1000, seed=2611)
        policy = PolicyRuleSnapshot(policy_version="v2-trial", revision=2,
                                    heavy_coupon_mm=30.0, hard_examiner_quota=1.1)
        report = runner.run_trial(corpus, policy, micro_batch_size=50,
                                 verify_parity=True,
                                 parity_modes=("micro_batch", "full_batch", "shuffled_order", "center_sharded"))
        self.assertTrue(report.parity.all_matched)
        self.assertEqual(len(report.parity.rank_order), 1000)
        self.assertLess(report.elapsed_ms, 1000.0)
        self.assertEqual(report.accounting.to_dict()["accounted_count"], 1000)


class TestTrialWindowController(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = PolicyRuleSnapshot(policy_version="v2", heavy_coupon_mm=30.0)
        self.start = START_MS

    def test_short_window_without_rare_plate_waits_then_coverage_activates(self) -> None:
        cfg = TrialWindowConfig(start_ms=self.start, max_wait_ms=10_000,
                                min_tickets=200, min_heavy_tickets=1,
                                ad_hoc_deadline_ms=self.start + 8_000)
        ctl = TrialWindowController(cfg)
        normal = [_ticket(f"N-{i}", thickness=12.0) for i in range(300)]
        early = ctl.observe(TrialObservation(at_ms=self.start + 1_000, tickets=tuple(normal)), self.policy)
        self.assertFalse(early.activate)
        self.assertEqual(early.reason, "awaiting_evidence")
        self.assertEqual(early.observed_heavy_tickets, 0)

        heavy_wave = tuple(normal[200:]) + (_ticket("RARE", thickness=42.0),)
        hit = ctl.observe(TrialObservation(at_ms=self.start + 3_000, tickets=heavy_wave), self.policy)
        self.assertTrue(hit.activate)
        self.assertEqual(hit.reason, "heavy_coverage_met")
        self.assertGreaterEqual(hit.observed_heavy_tickets, 1)

        # Once activated the decision is sticky/idempotent; later observations
        # return the cached decision without appending new history.
        again = ctl.observe(TrialObservation(at_ms=self.start + 9_000, tickets=(_ticket("LATE", thickness=50.0),)),
                            self.policy)
        self.assertIs(again, ctl.activated_decision)
        self.assertEqual(len(ctl.history), 2)

    def test_deadline_activates_for_add_session_even_without_heavy_evidence(self) -> None:
        cfg = TrialWindowConfig(start_ms=self.start, max_wait_ms=10_000, min_tickets=500,
                                min_heavy_tickets=1, ad_hoc_deadline_ms=self.start + 8_000)
        ctl = TrialWindowController(cfg)
        decision = ctl.observe(
            TrialObservation(at_ms=self.start + 8_001, tickets=tuple(_ticket(f"N-{i}") for i in range(997))),
            self.policy,
        )
        self.assertTrue(decision.activate)
        self.assertEqual(decision.reason, "ad_hoc_deadline")

    def test_plain_cap_deadline_and_explicit_ad_hoc_signal(self) -> None:
        cap_cfg = TrialWindowConfig(start_ms=self.start, max_wait_ms=5_000, min_tickets=200, min_heavy_tickets=1)
        cap_ctl = TrialWindowController(cap_cfg)
        cap_decision = cap_ctl.observe(
            TrialObservation(at_ms=self.start + 5_001, tickets=tuple(_ticket(f"N-{i}") for i in range(300))),
            self.policy,
        )
        self.assertEqual(cap_decision.reason, "trial_deadline")
        self.assertTrue(cap_decision.activate)

        adhoc_cfg = TrialWindowConfig(start_ms=self.start, max_wait_ms=60_000, min_tickets=500,
                                      min_heavy_tickets=0, ad_hoc_min_tickets=1)
        adhoc_ctl = TrialWindowController(adhoc_cfg)
        adhoc_ctl.observe(TrialObservation(at_ms=self.start + 500,
                                          tickets=tuple(_ticket(f"N-{i}") for i in range(300))), self.policy)
        signal = adhoc_ctl.observe(TrialObservation(at_ms=self.start + 1_200, tickets=(), ad_hoc=True), self.policy)
        self.assertTrue(signal.activate)
        self.assertEqual(signal.reason, "ad_hoc_session")

    def test_heavy_counter_ignores_padding_and_non_finite(self) -> None:
        tickets = [
            _ticket("P", padding=True, thickness=99.0),
            _ticket("NAN", thickness=float("nan")),
            _ticket("H", thickness=30.0),
            _ticket("H2", thickness=29.999),
        ]
        count = TrialWindowController.count_heavy_tickets(tickets, 30.0)
        self.assertEqual(count, 1)


class TestSwitchOrchestration(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = WelderBayMatchCoordinator(db_path=":memory:")
        self.orch = PolicySwitchOrchestrator(self.coord, PolicyTrialRunner())
        self.window = WindowPolicy(START_MS, START_MS + 100_000, 60_000)

    def tearDown(self) -> None:
        self.coord.close()

    def _old_expired(self) -> list[ExamSlotTicket]:
        return [_ticket(f"OLD-EXP-{i}", ts=START_MS + 10_000 + i * 1000) for i in range(5)]

    def test_not_due_decision_does_not_touch_ledger(self) -> None:
        before = self.coord.academy_state()
        cfg = TrialWindowConfig(start_ms=START_MS, min_tickets=10_000, min_heavy_tickets=5)
        result = self.orch.decide_and_switch(
            PolicyRuleSnapshot(policy_version="v2", revision=2, heavy_coupon_mm=30.0),
            [_ticket("NEW-1", thickness=12.0)],
            old_tickets=self._old_expired(),
            now_ms=START_MS + 1_000,
            window_end_ms=START_MS + 100_000,
            config=cfg,
        )
        after = self.coord.academy_state()
        self.assertFalse(result.switched)
        self.assertIn("activation_not_due", result.reason)
        self.assertEqual(before.revision, after.revision)
        self.assertEqual(before.weights, after.weights)
        self.assertEqual(self.coord.store.recent_ticket_returns(), [])
        # Classification is still reported for audit even without a switch.
        self.assertEqual(len(result.returned_tickets), 0)  # now is inside the window

    def test_switch_publishes_and_returns_expired_old_tickets(self) -> None:
        self.coord.process_batch(
            "OLD-BATCH", self._old_expired(), self.window,
            policy_version="v1", base_revision=1, micro_batch_size=4,
        )
        state_before = self.coord.academy_state()
        candidate = PolicyRuleSnapshot(policy_version="v2-switch", revision=2, heavy_coupon_mm=30.0)
        observations = [
            TrialObservation(at_ms=START_MS + 1_000,
                             tickets=tuple(_ticket(f"N-{i}") for i in range(300))),
            TrialObservation(at_ms=START_MS + 3_000,
                             tickets=(_ticket("RARE", thickness=40.0),)),
        ]
        result = self.orch.decide_and_switch(
            candidate,
            [_ticket("NEW-1", thickness=31.0), _ticket("NEW-2", thickness=12.0)],
            old_tickets=self._old_expired(),
            observations=observations,
            now_ms=START_MS + 200_000,
            window_end_ms=START_MS + 100_000,
            old_batch_id="OLD-BATCH",
            config=TrialWindowConfig(start_ms=START_MS, min_tickets=200, min_heavy_tickets=1),
            verify_parity=False,
        )
        self.assertTrue(result.switched)
        self.assertEqual(result.reason, "heavy_coverage_met")
        state_after = self.coord.academy_state()
        self.assertEqual(state_after.policy_version, "v2-switch")
        self.assertGreater(state_after.revision, state_before.revision)
        # The trial's projected weight step must NOT overwrite the checkpoint.
        self.assertEqual(state_after.weights, state_before.weights)
        self.assertEqual(len(result.returned_tickets), 5)
        self.assertTrue(all(item.reason == "schedule_window_ended" for item in result.returned_tickets))
        rows = self.coord.store.recent_ticket_returns(limit=20)
        self.assertEqual(len(rows), 5)
        self.assertEqual({row["slot_id"] for row in rows}, {f"OLD-EXP-{i}" for i in range(5)})
        events = [e.event_type for e in self.coord.store.recent_audit(limit=50)]
        self.assertIn("POLICY_PUBLISHED", events)
        self.assertIn("TICKETS_RETURNED", events)
        self.assertEqual(len(result.ledger_return_ids), 5)

    def test_carried_valid_old_tickets_are_reranked_under_new_rules(self) -> None:
        kept = _ticket("OLD-KEEP", grade="16MnR-26MM", thickness=26.0, load=0.9)
        result = self.orch.decide_and_switch(
            PolicyRuleSnapshot(policy_version="v2-keep", revision=2, heavy_coupon_mm=24.0),
            [kept, _ticket("NEW-1", thickness=10.0)],
            old_tickets=(),
            force=True,
            verify_parity=True,
            micro_batch_size=2,
        )
        self.assertTrue(result.switched)
        board_ids = {e.slot_id for e in result.trial.board}
        self.assertIn("OLD-KEEP", board_ids)
        keep_entry = next(e for e in result.trial.board if e.slot_id == "OLD-KEEP")
        # Under the new 24 mm threshold the 26 mm plate is a preserved tail ticket.
        self.assertEqual(keep_entry.status, "downweighted")
        self.assertTrue(result.trial.parity.all_matched)

    def test_classify_returns_per_ticket_fallback(self) -> None:
        tickets = [_ticket("A", ts=START_MS + 1_000), _ticket("B", ts=START_MS + 9_000)]
        returned = self.orch.classify_returns(
            tickets, now_ms=START_MS + 10_000, late_grace_ms=2_000
        )
        # A: 10_000 > 1_000 + 2_000 -> expired; B: 10_000 <= 9_000 + 2_000 -> kept.
        self.assertEqual([r.slot_id for r in returned], ["A"])


class TestConcurrencyHardening(unittest.TestCase):
    def test_concurrent_center_reports_all_commit_with_monotonic_revisions(self) -> None:
        coord = WelderBayMatchCoordinator(db_path=":memory:")
        window = WindowPolicy(START_MS, START_MS + 900_000, 60_000)
        errors: list[tuple[int, str]] = []
        outcomes: list[tuple[int, int]] = []
        barrier = threading.Barrier(24)

        def worker(n: int) -> None:
            try:
                barrier.wait(timeout=10)
                tickets = [
                    _ticket(f"C-{n}-{j}", center=f"CTR-{n % 4}",
                            ts=START_MS + n * 1000 + j * 100, thickness=12.0)
                    for j in range(8)
                ]
                diff = coord.process_batch(f"CONC-{n:03d}", tickets, window, micro_batch_size=3)
                outcomes.append((n, diff.resulting_revision if diff.commit_allowed else -1))
            except Exception as exc:  # pragma: no cover - reported as failure
                errors.append((n, f"{type(exc).__name__}: {exc}"))

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(24)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        coord.close()
        self.assertEqual(errors, [])
        self.assertEqual(len(outcomes), 24)
        revisions = [rev for _, rev in outcomes]
        self.assertTrue(all(rev > 0 for rev in revisions))
        self.assertEqual(len(set(revisions)), 24)
        self.assertEqual(sorted(revisions), list(range(2, 26)))

    def test_concurrent_trials_and_submissions_never_corrupt_ledger(self) -> None:
        coord = WelderBayMatchCoordinator(db_path=":memory:")
        runner = PolicyTrialRunner()
        window = WindowPolicy(START_MS, START_MS + 900_000, 60_000)
        candidate = PolicyRuleSnapshot(policy_version="v2-conc", revision=2, heavy_coupon_mm=28.0)
        errors: list[str] = []

        def trial_worker(n: int) -> None:
            try:
                tickets = [_ticket(f"T-{n}-{j}", thickness=12 + (j % 20)) for j in range(50)]
                report = runner.run_trial(tickets, candidate, micro_batch_size=10, verify_parity=True)
                assert report.parity.all_matched
            except Exception as exc:  # pragma: no cover
                errors.append(f"trial {n}: {type(exc).__name__}: {exc}")

        def submit_worker(n: int) -> None:
            try:
                tickets = [_ticket(f"B-{n}-{j}", ts=START_MS + n * 1000 + j) for j in range(6)]
                coord.process_batch(f"PAR-{n:03d}", tickets, window, micro_batch_size=2)
            except Exception as exc:  # pragma: no cover
                errors.append(f"submit {n}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=trial_worker, args=(i,)) for i in range(8)]
        threads += [threading.Thread(target=submit_worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        state = coord.academy_state()
        counts = coord.store.batch_counts()
        coord.close()
        self.assertEqual(errors, [])
        self.assertEqual(counts.get("COMMITTED"), 8)
        self.assertEqual(state.revision, 9)  # genesis rev 1 + 8 commits


class TestHttpTrialSwitchRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = WelderBayMatchCoordinator(db_path=":memory:")
        self.router = AcademyHttpRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_trial_route_is_ledger_free_and_returns_parity_board(self) -> None:
        body = json.dumps({
            "policy": {"policy_version": "v2-http", "revision": 2, "heavy_coupon_mm": 30.0},
            "tickets": [
                {"slot_id": "H1", "center_id": "CTR-E", "booth_code": "BAY-1", "coupon_grade": "16MnR-32MM",
                 "examiner_id": "X", "event_ts_ms": START_MS + 1000, "bay_capacity": 60,
                 "coupon_thickness_mm": 32, "wait_elapsed_sec": 100, "examiner_load_ratio": 0.5,
                 "match_affinity": 0.8},
                {"slot_id": "N1", "center_id": "CTR-N", "booth_code": "BAY-2", "coupon_grade": "Q235-12MM",
                 "examiner_id": "Y", "event_ts_ms": START_MS + 2000, "bay_capacity": 60,
                 "coupon_thickness_mm": 12, "wait_elapsed_sec": 100, "examiner_load_ratio": 0.5,
                 "match_affinity": 0.6},
            ],
            "micro_batch_size": 1,
        })
        code, res = self.router.dispatch("POST", "/api/v1/academy/policies/trial", body)
        self.assertEqual(code, 200, res)
        self.assertTrue(res["parity"]["all_matched"])
        self.assertEqual(res["board_size"], 2)
        self.assertEqual(res["accounting"]["accounted_count"], 2)
        self.assertEqual(res["ledger_state_after_trial"]["revision"], 1)
        self.assertEqual(self.coord.academy_state().revision, 1)

    def test_switch_route_returns_expired_and_lists_returns(self) -> None:
        body = json.dumps({
            "policy": {"policy_version": "v2-http", "revision": 2, "heavy_coupon_mm": 30.0},
            "tickets": [{"slot_id": "NEW-1", "center_id": "CTR-E", "booth_code": "BAY-1",
                         "coupon_grade": "Q235-12MM", "examiner_id": "X", "event_ts_ms": START_MS + 1000,
                         "bay_capacity": 60, "coupon_thickness_mm": 12, "wait_elapsed_sec": 100,
                         "examiner_load_ratio": 0.5, "match_affinity": 0.7}],
            "old_tickets": [{"slot_id": "OLD-1", "center_id": "CTR-E", "booth_code": "BAY-1",
                             "coupon_grade": "Q235-12MM", "examiner_id": "X", "event_ts_ms": START_MS + 5000,
                             "bay_capacity": 60, "coupon_thickness_mm": 12, "wait_elapsed_sec": 100,
                             "examiner_load_ratio": 0.5, "match_affinity": 0.7}],
            "now_ms": START_MS + 200_000,
            "window_end_ms": START_MS + 100_000,
            "force": True,
        })
        code, res = self.router.dispatch("POST", "/api/v1/academy/policies/switch", body)
        self.assertEqual(code, 200, res)
        self.assertTrue(res["switched"])
        self.assertEqual(res["returned_count"], 1)
        code_r, rows = self.router.dispatch("GET", "/api/v1/academy/ticket-returns")
        self.assertEqual(code_r, 200)
        self.assertEqual(len(rows["returns"]), 1)
        code_routes, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_routes, 200)
        self.assertIn("POST /api/v1/academy/policies/trial", routes["routes"])
        self.assertIn("POST /api/v1/academy/policies/switch", routes["routes"])

    def test_switch_without_policy_object_is_400(self) -> None:
        code, res = self.router.dispatch("POST", "/api/v1/academy/policies/switch", json.dumps({"tickets": []}))
        self.assertEqual(code, 400)
        self.assertEqual(res["error"], "missing_policy_object")

    def test_concurrent_router_trials_are_thread_safe(self) -> None:
        body = json.dumps({
            "policy": {"policy_version": "v2-c", "revision": 2},
            "tickets": [{"slot_id": f"X-{i}", "center_id": "CTR-E", "booth_code": "BAY-1",
                         "coupon_grade": "Q235-12MM", "examiner_id": "X", "event_ts_ms": START_MS + i,
                         "bay_capacity": 60, "coupon_thickness_mm": 12, "wait_elapsed_sec": 100,
                         "examiner_load_ratio": 0.5, "match_affinity": 0.7} for i in range(20)],
        })
        errors: list[str] = []

        def call() -> None:
            try:
                code, res = self.router.dispatch("POST", "/api/v1/academy/policies/trial", body)
                assert code == 200 and res["parity"]["all_matched"]
            except Exception as exc:  # pragma: no cover
                errors.append(repr(exc))

        threads = [threading.Thread(target=call) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(errors, [])
        self.assertEqual(self.coord.academy_state().revision, 1)


class TestCliTrialBudget(unittest.TestCase):
    def test_cli_trial_1000_tickets_meets_1s_and_4mib_and_all_checks(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["trial", "--items", "1000", "--batch-size", "50"])
        self.assertEqual(rc, 0, buf.getvalue()[:2000])
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_passed"], json.dumps(payload["checks"], indent=2))
        budget = payload["budget"]
        self.assertLessEqual(budget["elapsed_ms"], 1000.0, budget)
        self.assertLessEqual(budget["peak_memory_kib"], 4096.0, budget)
        self.assertTrue(budget["within_time_limit"])
        self.assertTrue(budget["within_memory_limit"])
        self.assertTrue(payload["budget_trial"]["parity"]["all_matched"])
        self.assertEqual(payload["switch"]["returned_count"], 5)

    def test_cli_trial_small_all_five_modes(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["trial", "--items", "24", "--parity-modes", "all"])
        self.assertEqual(rc, 0, buf.getvalue()[:2000])
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_passed"])
        self.assertEqual(payload["budget"]["parity_modes"],
                         ["single_item", "micro_batch", "full_batch", "shuffled_order", "center_sharded"])


class TestExistingBenchBudgetContract(unittest.TestCase):
    def test_linear_bench_1000_items_within_limits(self) -> None:
        report = BoothBenchRunner().run_linear_bench(items=1000, batch_size=50)
        self.assertEqual(report.items, 1000)
        self.assertLess(report.elapsed_ms, 1000.0)
        self.assertLess(report.peak_memory_kib, 4096.0)


if __name__ == "__main__":
    unittest.main()
