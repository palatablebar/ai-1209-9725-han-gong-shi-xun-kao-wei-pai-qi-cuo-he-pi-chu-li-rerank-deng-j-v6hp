"""Unit tests for booth_bench_suite module."""

from __future__ import annotations

import unittest

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_bench_suite import BoothBenchRunner


class TestBoothBenchSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = BoothBenchRunner()

    def test_five_way_parity_all_modes_match_exactly(self) -> None:
        tickets = self.runner.build_sample_tickets(24)
        report = self.runner.verify_five_way_parity(tickets, micro_batch_size=5, policy=PolicyRuleSnapshot())
        self.assertTrue(report.all_matched)
        self.assertEqual(report.max_weight_diff, 0.0)
        self.assertEqual(len(set(report.digests.values())), 1)

    def test_five_way_parity_under_updated_policy_version(self) -> None:
        tickets = self.runner.build_sample_tickets(18, seed=101)
        policy = PolicyRuleSnapshot(policy_version="v3", revision=4, base_lr=0.09, capacity_scale=150.0)
        report = self.runner.verify_five_way_parity(tickets, micro_batch_size=4, policy=policy, step_index=2)
        self.assertTrue(report.all_matched)
        self.assertEqual(report.max_weight_diff, 0.0)

    def test_linear_bench_reports_throughput_and_peak_memory(self) -> None:
        bench = self.runner.run_linear_bench(items=120, batch_size=24)
        self.assertEqual(bench.items, 120)
        self.assertEqual(bench.batches, 5)
        self.assertGreater(bench.items_per_sec, 0.0)
        self.assertGreater(bench.peak_memory_kib, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)

    def test_fault_replay_passes_all_adversarial_checks(self) -> None:
        replay = self.runner.run_fault_replay()
        self.assertTrue(replay.all_passed)
        self.assertTrue(all(replay.checks.values()))

    def test_sample_ticket_builder_deterministic_across_calls(self) -> None:
        t1 = self.runner.build_sample_tickets(10, seed=77)
        t2 = self.runner.build_sample_tickets(10, seed=77)
        self.assertEqual(t1, t2)
