"""Unit tests for booth_pad_norm module."""

from __future__ import annotations

from decimal import Decimal
import math
import unittest

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_pad_norm import BoothNormalizer
from welder_bay_match.exam_slot_intake import ExamSlotTicket


class TestBoothPadNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = BoothNormalizer()
        self.policy = PolicyRuleSnapshot()

    @staticmethod
    def _make(slot_id: str, cap: float = 60.0, thick: float = 14.0, is_padding: bool = False) -> ExamSlotTicket:
        return ExamSlotTicket(
            slot_id=slot_id,
            center_id="CTR-NORTH",
            booth_code="BAY-02",
            coupon_grade="Q345-14MM",
            examiner_id="EXM-03",
            event_ts_ms=10_000,
            bay_capacity=cap,
            coupon_thickness_mm=thick,
            wait_elapsed_sec=180.0,
            examiner_load_ratio=0.5,
            match_affinity=0.6,
            sample_weight=1.0,
            is_padding=is_padding,
        )

    def test_padding_slots_have_zero_contribution_to_moments_and_shrinkage(self) -> None:
        valid = [self._make("S-1", cap=50.0), self._make("S-2", cap=70.0)]
        padded = valid + [self._make("PAD-1", cap=999999.0, is_padding=True), self._make("PAD-2", cap=888888.0, is_padding=True)]
        res_clean = self.normalizer.normalize_batch(valid, self.policy)
        res_padded = self.normalizer.normalize_batch(padded, self.policy)
        self.assertEqual(res_padded.valid_count, 2)
        self.assertEqual(res_padded.padding_masked_count, 2)
        self.assertEqual(res_clean.capacity_moments, res_padded.capacity_moments)
        self.assertEqual(res_clean.center_shrinkage, res_padded.center_shrinkage)
        self.assertEqual(res_padded.samples[2].effective_weight, Decimal("0"))
        self.assertEqual(res_padded.samples[2].features, (Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")))

    def test_sentinel_and_non_finite_readings_isolated(self) -> None:
        tickets = [
            self._make("S-OK", cap=55.0),
            self._make("S-SENT", cap=-999.0),
            self._make("S-NAN", cap=math.nan),
            self._make("S-INF", cap=math.inf),
            self._make("S-ZERO-THICK", cap=55.0, thick=0.0),
        ]
        res = self.normalizer.normalize_batch(tickets, self.policy)
        self.assertEqual(res.valid_count, 1)
        self.assertEqual(res.sentinel_filtered_count, 4)
        self.assertFalse(res.samples[1].is_valid)
        self.assertEqual(res.samples[1].exclusion_reason, "sentinel_or_nonfinite")

    def test_shifted_moments_resist_large_offset_cancellation(self) -> None:
        values = [1e13 + 1.0, 1e13 + 3.0, 1e13 + 5.0]
        summary = self.normalizer.compute_shifted_moments(values, self.policy)
        self.assertEqual(summary.valid_count, 3)
        self.assertEqual(summary.mean_value, Decimal("10000000000003"))
        ctx = self.normalizer.make_context(self.policy)
        self.assertEqual(summary.variance_value, ctx.divide(Decimal("8"), Decimal("3")))
        self.assertGreater(summary.scale_std, Decimal("1.6"))

    def test_zero_variance_uses_min_scale_floor(self) -> None:
        summary = self.normalizer.compute_shifted_moments([42.5, 42.5, 42.5], self.policy)
        self.assertEqual(summary.variance_value, Decimal("0"))
        self.assertEqual(summary.scale_std, Decimal(str(self.policy.min_scale_floor)))

    def test_policy_scale_change_propagates_to_normalized_features(self) -> None:
        t = [self._make("S-1", cap=90.0)]
        r1 = self.normalizer.normalize_batch(t, PolicyRuleSnapshot(policy_version="v1", capacity_scale=100.0))
        r2 = self.normalizer.normalize_batch(t, PolicyRuleSnapshot(policy_version="v2", capacity_scale=200.0))
        self.assertEqual(r1.samples[0].features[0], Decimal("0.4"))
        self.assertEqual(r2.samples[0].features[0], Decimal("0.2"))

    def test_empty_input_moments_return_floor(self) -> None:
        summary = self.normalizer.compute_shifted_moments([], self.policy)
        self.assertEqual(summary.valid_count, 0)
        self.assertEqual(summary.scale_std, Decimal(str(self.policy.min_scale_floor)))
