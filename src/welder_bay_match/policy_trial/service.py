"""Ledger-isolated trial execution, adaptive activation window, and switch orchestration.

The trial path composes the same normalization / safety screening / Decimal
reduction / gradient-step / ranking engines as the live coordinator, but it
never opens a write transaction on the official policy ledger.  Concurrent
trials are therefore safe by construction: all engines are stateless and every
trial owns its intermediate objects.

The switch orchestrator adds the system-side activation decision (evidence
quorum for rare thick-plate tickets versus a hard deadline for an ad-hoc
session) and the post-switch return of expired old tickets to their centers.
"""

from __future__ import annotations

import math
import random
import time
from decimal import Decimal
from typing import Any, Sequence

from welder_bay_match.academy_policy_wal import PolicyRuleSnapshot
from welder_bay_match.booth_pad_norm import BoothNormalizer
from welder_bay_match.center_decimal_red import CenterDecimalReducer
from welder_bay_match.exam_slot_intake import ExamSlotTicket, SlotIntakeEngine
from welder_bay_match.safety_quota_gate import SafetyQuotaGate
from welder_bay_match.schedule_grad_step import ScheduleGradStepper

from .contracts import (
    ActivationDecision,
    BoardEntry,
    GENESIS_WEIGHTS,
    PARITY_MODES_ALL,
    RankParityReport,
    ReturnedTicket,
    SwitchResult,
    TrialAccounting,
    TrialObservation,
    TrialReport,
    TrialWindowConfig,
)

ZERO = Decimal("0")
RANK_SEED = 20261209


class PolicyTrialRunner:
    """Runs a full candidate-policy dry run with batch-invariant rank parity."""

    def __init__(
        self,
        normalizer: BoothNormalizer | None = None,
        gate: SafetyQuotaGate | None = None,
        reducer: CenterDecimalReducer | None = None,
        stepper: ScheduleGradStepper | None = None,
        intake: SlotIntakeEngine | None = None,
    ) -> None:
        self.intake = intake or SlotIntakeEngine()
        self.normalizer = normalizer or BoothNormalizer()
        self.gate = gate or SafetyQuotaGate()
        self.reducer = reducer or CenterDecimalReducer()
        self.stepper = stepper or ScheduleGradStepper(self.reducer)

    def coerce_tickets(self, tickets: Sequence[ExamSlotTicket | dict[str, Any]]) -> tuple[ExamSlotTicket, ...]:
        parsed: list[ExamSlotTicket] = []
        for item in tickets:
            if isinstance(item, ExamSlotTicket):
                parsed.append(item)
            else:
                parsed.extend(self.intake.parse_tickets([item]))
        return tuple(parsed)

    def _run_mode(
        self,
        chunks: Sequence[Sequence[ExamSlotTicket]],
        policy: PolicyRuleSnapshot,
        weights: tuple[str, ...],
        step_index: int,
        mode: str,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        """Run one rearrangement mode with a streaming shard fold.

        Shard states are folded into the running Decimal accumulator as each
        chunk finishes instead of retaining every shard (the single-item mode
        would otherwise hold ~1000 shard states and breach the 4 MiB trial
        budget).  The fold is numerically and digest-equivalent to
        ``CenterDecimalReducer.merge_shards`` in chunk order.
        """
        ctx = self.reducer._context(policy)
        screened_all: list[Any] = []
        g = [ZERO, ZERO, ZERO, ZERO]
        weight_sum = ZERO
        loss_sum = ZERO
        valid_count = 0
        keys: list[tuple[str, str, str, str]] = []
        seen_keys: set[tuple[str, str, str, str]] = set()

        for idx, chunk in enumerate(chunks):
            norm = self.normalizer.normalize_batch(chunk, policy)
            screened = self.gate.screen_samples(norm.samples, policy)
            screened_all.extend(screened.screened_samples)
            shard = self.reducer.reduce_samples(
                screened.screened_samples,
                weights,
                policy,
                shard_id=f"TRIAL-{mode}-{idx:05d}",
            )
            if shard.policy_version != policy.policy_version or shard.revision != policy.revision:
                from welder_bay_match.center_decimal_red import ShardVersionMismatchError

                raise ShardVersionMismatchError(
                    f"Shard {shard.shard_id} bound to ({shard.policy_version}, {shard.revision}), "
                    f"expected ({policy.policy_version}, {policy.revision})"
                )
            for key in shard.canonical_keys:
                if key in seen_keys:
                    from welder_bay_match.center_decimal_red import DuplicateCanonicalKeyError

                    raise DuplicateCanonicalKeyError(f"Duplicate canonical slot key in mode {mode}: {key}")
                seen_keys.add(key)
                keys.append(key)

            valid_count += shard.valid_count
            weight_sum = ctx.add(weight_sum, shard.weight_sum)
            loss_sum = ctx.add(loss_sum, shard.loss_sum)
            for component in range(4):
                g[component] = ctx.add(g[component], shard.grad_sums[component])

        all_keys = sorted(keys)
        grad_sums = (g[0], g[1], g[2], g[3])
        digest = self.reducer._compute_digest(
            policy.policy_version,
            policy.revision,
            valid_count,
            weight_sum,
            loss_sum,
            grad_sums,
            all_keys,
        )
        if weight_sum > ZERO:
            mean_grad = tuple(ctx.divide(gv, weight_sum) for gv in grad_sums)
            mean_loss = ctx.divide(loss_sum, weight_sum)
        else:
            mean_grad = (ZERO, ZERO, ZERO, ZERO)
            mean_loss = ZERO
        from welder_bay_match.center_decimal_red import CanonicalReductionResult

        reduction = CanonicalReductionResult(
            policy_version=policy.policy_version,
            revision=policy.revision,
            shard_count=len(chunks),
            valid_count=valid_count,
            weight_sum=weight_sum,
            loss_sum=loss_sum,
            grad_sums=grad_sums,
            mean_grad=mean_grad,
            mean_loss=mean_loss,
            reduction_digest=digest,
        )
        outcome = self.stepper.apply_reduction(reduction, weights, step_index, policy)
        ranked = self.stepper.score_samples(screened_all, outcome.updated_weights, policy)
        return (
            digest,
            outcome.updated_weights,
            tuple(item.slot_id for item in ranked),
        )

    def verify_rank_parity(
        self,
        tickets: Sequence[ExamSlotTicket],
        policy: PolicyRuleSnapshot,
        weights: Sequence[str],
        step_index: int = 0,
        micro_batch_size: int = 8,
        modes: Sequence[str] = PARITY_MODES_ALL,
        seed: int = RANK_SEED,
    ) -> RankParityReport:
        """Compare digest, weights, and the full rank sequence across rearrangements."""
        weight_tuple = tuple(str(w) for w in weights)
        tickets = tuple(tickets)
        base_ts = min((t.event_ts_ms for t in tickets if not t.is_padding), default=0)
        batch = max(1, int(micro_batch_size))

        mode_chunks: dict[str, list[tuple[ExamSlotTicket, ...]]] = {}
        if "single_item" in modes:
            mode_chunks["single_item"] = self.intake.partition_micro_batches(
                tickets, batch_size=1, pad_tail=False, base_ts_ms=base_ts
            )
        if "micro_batch" in modes:
            mode_chunks["micro_batch"] = self.intake.partition_micro_batches(
                tickets, batch_size=batch, pad_tail=True, base_ts_ms=base_ts
            )
        if "full_batch" in modes:
            mode_chunks["full_batch"] = [tickets] if tickets else []
        if "shuffled_order" in modes:
            shuffled = list(tickets)
            random.Random(seed).shuffle(shuffled)
            mode_chunks["shuffled_order"] = self.intake.partition_micro_batches(
                shuffled, batch_size=batch, pad_tail=True, base_ts_ms=base_ts
            )
        if "center_sharded" in modes:
            shard_map = self.intake.split_by_center_shard(tickets)
            mode_chunks["center_sharded"] = [shard_map[key] for key in sorted(shard_map)]

        mode_digests: dict[str, str] = {}
        mode_weights: dict[str, tuple[str, ...]] = {}
        mode_ranks: dict[str, tuple[str, ...]] = {}
        for mode_name, chunks in mode_chunks.items():
            digest, updated, rank_order = self._run_mode(chunks, policy, weight_tuple, step_index, mode_name)
            mode_digests[mode_name] = digest
            mode_weights[mode_name] = updated
            mode_ranks[mode_name] = rank_order

        reference_mode = "full_batch" if "full_batch" in mode_chunks else next(iter(mode_chunks))
        ref_digest = mode_digests[reference_mode]
        ref_weights = mode_weights[reference_mode]
        ref_rank = mode_ranks[reference_mode]
        max_diff = 0.0
        all_matched = True
        for mode_name in mode_chunks:
            if mode_digests[mode_name] != ref_digest:
                all_matched = False
            if mode_weights[mode_name] != ref_weights:
                all_matched = False
            if mode_ranks[mode_name] != ref_rank:
                all_matched = False
            for idx in range(4):
                diff = abs(float(Decimal(mode_weights[mode_name][idx]) - Decimal(ref_weights[idx])))
                if diff > max_diff:
                    max_diff = diff
        if max_diff != 0.0:
            all_matched = False

        return RankParityReport(
            all_matched=all_matched,
            digest=ref_digest,
            weights=ref_weights,
            rank_order=ref_rank,
            mode_digests=mode_digests,
            mode_weights=mode_weights,
            mode_rank_orders=mode_ranks,
            max_weight_diff=max_diff,
            mode_count=len(mode_chunks),
        )

    def run_trial(
        self,
        tickets: Sequence[ExamSlotTicket | dict[str, Any]],
        candidate: PolicyRuleSnapshot,
        *,
        weights: Sequence[str | Decimal] | None = None,
        step_index: int = 0,
        micro_batch_size: int = 8,
        verify_parity: bool = True,
        parity_modes: Sequence[str] = PARITY_MODES_ALL,
    ) -> TrialReport:
        """Execute the candidate rules on a ticket corpus without ledger writes."""
        started = time.perf_counter()
        ticket_tuple = self.coerce_tickets(tickets)
        weight_tuple = tuple(str(w) for w in (weights if weights is not None else GENESIS_WEIGHTS))
        if len(weight_tuple) != 4:
            raise ValueError("Trial ranking weights must contain exactly 4 components")

        norm_result = self.normalizer.normalize_batch(ticket_tuple, candidate)
        screen_result = self.gate.screen_samples(norm_result.samples, candidate)

        full_shard = self.reducer.reduce_samples(
            screen_result.screened_samples, weight_tuple, candidate, shard_id="TRIAL-FULL"
        )
        reduction = self.reducer.merge_shards([full_shard], candidate)
        outcome = self.stepper.apply_reduction(reduction, weight_tuple, step_index, candidate)

        # Parity is evaluated from the SAME anchor weights/step as the main
        # run, so the full_batch mode must reproduce ``outcome`` exactly.
        parity = None
        if verify_parity:
            parity = self.verify_rank_parity(
                ticket_tuple,
                candidate,
                weight_tuple,
                step_index,
                micro_batch_size=micro_batch_size,
                modes=parity_modes,
            )

        ranked = self.stepper.score_samples(
            screen_result.screened_samples, outcome.updated_weights, candidate
        )
        rank_by_id = {item.slot_id: idx + 1 for idx, item in enumerate(ranked)}
        screened_by_id = {sample.ticket.slot_id: sample for sample in screen_result.screened_samples}
        ticket_by_id = {ticket.slot_id: ticket for ticket in ticket_tuple}
        down_map = {slot.slot_id: slot for slot in screen_result.downweighted_slots}
        quar_map = {slot.slot_id: slot for slot in screen_result.quarantined_slots}

        board: list[BoardEntry] = []
        for item in ranked:
            down = down_map.get(item.slot_id)
            screened_sample = screened_by_id.get(item.slot_id)
            base_weight = ticket_by_id[item.slot_id].sample_weight
            board.append(
                BoardEntry(
                    rank=rank_by_id[item.slot_id],
                    slot_id=item.slot_id,
                    center_id=item.center_id,
                    booth_code=item.booth_code,
                    coupon_grade=item.coupon_grade,
                    score=str(item.score),
                    effective_weight=str(
                        screened_sample.effective_weight if screened_sample is not None else ZERO
                    ),
                    base_weight=str(base_weight),
                    status="downweighted" if down is not None else "ranked",
                    trigger=down.trigger if down is not None else None,
                    exclusion_reason=None,
                )
            )

        ranked_ids = set(rank_by_id)
        excluded: list[BoardEntry] = []
        zero_weight_count = 0
        for sample in screen_result.screened_samples:
            sid = sample.ticket.slot_id
            if sid in ranked_ids:
                continue
            ticket = ticket_by_id.get(sid)
            base_weight = ticket.sample_weight if ticket is not None else sample.effective_weight
            quar = quar_map.get(sid)
            if quar is not None:
                excluded.append(
                    BoardEntry(
                        rank=None,
                        slot_id=sid,
                        center_id=quar.center_id,
                        booth_code=quar.booth_code,
                        coupon_grade=sample.ticket.coupon_grade,
                        score=None,
                        effective_weight="0",
                        base_weight=str(base_weight),
                        status="quarantined",
                        trigger=None,
                        exclusion_reason=quar.reason,
                    )
                )
            elif sample.exclusion_reason == "padding":
                excluded.append(
                    BoardEntry(
                        rank=None,
                        slot_id=sid,
                        center_id=sample.ticket.center_id,
                        booth_code=sample.ticket.booth_code,
                        coupon_grade=sample.ticket.coupon_grade,
                        score=None,
                        effective_weight="0",
                        base_weight=str(base_weight),
                        status="padding",
                        trigger=None,
                        exclusion_reason="padding",
                    )
                )
            elif sample.exclusion_reason == "sentinel_or_nonfinite":
                excluded.append(
                    BoardEntry(
                        rank=None,
                        slot_id=sid,
                        center_id=sample.ticket.center_id,
                        booth_code=sample.ticket.booth_code,
                        coupon_grade=sample.ticket.coupon_grade,
                        score=None,
                        effective_weight="0",
                        base_weight=str(base_weight),
                        status="sentinel_filtered",
                        trigger=None,
                        exclusion_reason="sentinel_or_nonfinite",
                    )
                )
            elif sample.is_valid and sample.effective_weight <= ZERO:
                zero_weight_count += 1
                excluded.append(
                    BoardEntry(
                        rank=None,
                        slot_id=sid,
                        center_id=sample.ticket.center_id,
                        booth_code=sample.ticket.booth_code,
                        coupon_grade=sample.ticket.coupon_grade,
                        score=None,
                        effective_weight=str(sample.effective_weight),
                        base_weight=str(base_weight),
                        status="unranked_zero_weight",
                        trigger=None,
                        exclusion_reason="zero_sample_weight",
                    )
                )
            else:
                # Defensive catch-all: every ticket must remain visible.
                excluded.append(
                    BoardEntry(
                        rank=None,
                        slot_id=sid,
                        center_id=sample.ticket.center_id,
                        booth_code=sample.ticket.booth_code,
                        coupon_grade=sample.ticket.coupon_grade,
                        score=None,
                        effective_weight=str(sample.effective_weight),
                        base_weight=str(base_weight),
                        status="excluded",
                        trigger=None,
                        exclusion_reason=sample.exclusion_reason or "not_ranked",
                    )
                )
        excluded.sort(key=lambda entry: (entry.status, entry.slot_id))
        board.extend(excluded)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        accounting = TrialAccounting(
            input_count=len(ticket_tuple),
            ranked_count=len(ranked),
            active_count=screen_result.active_count,
            downweighted_count=len(screen_result.downweighted_slots),
            quarantined_count=len(screen_result.quarantined_slots),
            sentinel_filtered_count=norm_result.sentinel_filtered_count,
            padding_masked_count=norm_result.padding_masked_count,
            unranked_zero_weight_count=zero_weight_count,
        )
        return TrialReport(
            candidate_version=candidate.policy_version,
            candidate_revision=candidate.revision,
            base_weights=weight_tuple,
            post_weights=outcome.updated_weights,
            step_index=outcome.updated_step,
            step_applied=outcome.step_applied,
            noop_reason=outcome.noop_reason,
            reduction_digest=outcome.reduction_digest,
            board=tuple(board),
            accounting=accounting,
            parity=parity,
            elapsed_ms=elapsed_ms,
        )


class TrialWindowController:
    """System-side adaptive decision for when to enable a candidate policy.

    The window balances two failure modes from the scenario: activating too
    early misses rare thick-plate tickets (the evidence quorum includes a
    minimum heavy-plate count under the *new* threshold), while waiting too
    long misses an ad-hoc added session (the effective deadline forces a decision
    with whatever evidence exists).  All clock values are injected, so the
    controller is deterministic and never blocks.
    """

    def __init__(self, config: TrialWindowConfig | None = None) -> None:
        self.config = config or TrialWindowConfig()
        self._seen_tickets = 0
        self._seen_heavy = 0
        self._activated: ActivationDecision | None = None
        self.history: list[ActivationDecision] = []

    @property
    def activated_decision(self) -> ActivationDecision | None:
        return self._activated

    @staticmethod
    def count_heavy_tickets(tickets: Sequence[ExamSlotTicket], threshold_mm: float) -> int:
        count = 0
        for ticket in tickets:
            if ticket.is_padding:
                continue
            thickness = ticket.coupon_thickness_mm
            if isinstance(thickness, (int, float)) and math.isfinite(thickness) and thickness >= threshold_mm:
                count += 1
        return count

    def _heavy_threshold(self, policy: PolicyRuleSnapshot) -> float:
        if self.config.heavy_threshold_mm is not None:
            return float(self.config.heavy_threshold_mm)
        return float(policy.heavy_coupon_mm)

    def _evaluate(self, now_ms: int, ad_hoc_signal: bool) -> ActivationDecision:
        cfg = self.config
        start = int(cfg.start_ms)
        elapsed = max(0, int(now_ms) - start)
        deadline = cfg.effective_deadline_ms()
        heavy_required = max(0, int(cfg.min_heavy_tickets))

        if ad_hoc_signal and self._seen_tickets >= max(1, int(cfg.ad_hoc_min_tickets)):
            return ActivationDecision(
                activate=True,
                reason="ad_hoc_session",
                at_ms=int(now_ms),
                elapsed_ms=elapsed,
                observed_tickets=self._seen_tickets,
                observed_heavy_tickets=self._seen_heavy,
                required_tickets=int(cfg.min_tickets),
                required_heavy_tickets=heavy_required,
                deadline_ms=deadline,
                ad_hoc_signal=True,
            )

        if (
            self._seen_tickets >= int(cfg.min_tickets)
            and self._seen_heavy >= heavy_required
        ):
            reason = "heavy_coverage_met" if heavy_required > 0 else "ticket_quorum_met"
            return ActivationDecision(
                activate=True,
                reason=reason,
                at_ms=int(now_ms),
                elapsed_ms=elapsed,
                observed_tickets=self._seen_tickets,
                observed_heavy_tickets=self._seen_heavy,
                required_tickets=int(cfg.min_tickets),
                required_heavy_tickets=heavy_required,
                deadline_ms=deadline,
                ad_hoc_signal=ad_hoc_signal,
            )

        if int(now_ms) >= deadline:
            if cfg.ad_hoc_deadline_ms is not None and deadline == int(cfg.ad_hoc_deadline_ms):
                reason = "ad_hoc_deadline"
            else:
                reason = "trial_deadline"
            return ActivationDecision(
                activate=True,
                reason=reason,
                at_ms=int(now_ms),
                elapsed_ms=elapsed,
                observed_tickets=self._seen_tickets,
                observed_heavy_tickets=self._seen_heavy,
                required_tickets=int(cfg.min_tickets),
                required_heavy_tickets=heavy_required,
                deadline_ms=deadline,
                ad_hoc_signal=ad_hoc_signal,
            )

        return ActivationDecision(
            activate=False,
            reason="awaiting_evidence",
            at_ms=int(now_ms),
            elapsed_ms=elapsed,
            observed_tickets=self._seen_tickets,
            observed_heavy_tickets=self._seen_heavy,
            required_tickets=int(cfg.min_tickets),
            required_heavy_tickets=heavy_required,
            deadline_ms=deadline,
            ad_hoc_signal=ad_hoc_signal,
        )

    def observe(self, observation: TrialObservation, policy: PolicyRuleSnapshot) -> ActivationDecision:
        if self._activated is not None:
            return self._activated
        self._seen_tickets += sum(1 for ticket in observation.tickets if not ticket.is_padding)
        self._seen_heavy += self.count_heavy_tickets(
            observation.tickets, self._heavy_threshold(policy)
        )
        decision = self._evaluate(observation.at_ms, observation.ad_hoc)
        self.history.append(decision)
        if decision.activate:
            self._activated = decision
        return decision

    def evaluate_now(self, now_ms: int, policy: PolicyRuleSnapshot, *, ad_hoc: bool = False) -> ActivationDecision:
        return self.observe(TrialObservation(at_ms=now_ms, tickets=(), ad_hoc=ad_hoc), policy)


class PolicySwitchOrchestrator:
    """Runs an isolated trial, asks the controller, then performs the ledger switch and returns."""

    def __init__(self, coordinator: Any, runner: PolicyTrialRunner | None = None) -> None:
        self.coordinator = coordinator
        self.runner = runner or PolicyTrialRunner()

    def classify_returns(
        self,
        old_tickets: Sequence[ExamSlotTicket],
        *,
        now_ms: int,
        window_end_ms: int | None = None,
        late_grace_ms: int = 0,
        batch_id: str = "-",
        from_policy_version: str = "-",
    ) -> tuple[ReturnedTicket, ...]:
        """Classify outstanding old tickets as expired-and-returnable at switch time."""
        returned: list[ReturnedTicket] = []
        for ticket in old_tickets:
            reason: str | None = None
            if window_end_ms is not None:
                if int(now_ms) > int(window_end_ms):
                    reason = "schedule_window_ended"
            elif ticket.event_ts_ms is not None:
                if int(now_ms) > int(ticket.event_ts_ms) + int(late_grace_ms):
                    reason = "expired_old_schedule"
            if reason is not None:
                returned.append(
                    ReturnedTicket(
                        slot_id=ticket.slot_id,
                        center_id=ticket.center_id,
                        booth_code=ticket.booth_code,
                        batch_id=batch_id,
                        reason=reason,
                        event_ts_ms=ticket.event_ts_ms,
                        from_policy_version=from_policy_version,
                    )
                )
        return tuple(returned)

    def decide_and_switch(
        self,
        candidate: PolicyRuleSnapshot,
        tickets: Sequence[ExamSlotTicket | dict[str, Any]],
        *,
        old_tickets: Sequence[ExamSlotTicket] = (),
        observations: Sequence[TrialObservation] | None = None,
        now_ms: int | None = None,
        window_end_ms: int | None = None,
        late_grace_ms: int = 0,
        old_batch_id: str = "-",
        config: TrialWindowConfig | None = None,
        force: bool = False,
        auto_activate: bool = True,
        reason: str = "policy_switch",
        weights: Sequence[str | Decimal] | None = None,
        step_index: int | None = None,
        micro_batch_size: int = 8,
        verify_parity: bool = True,
        parity_modes: Sequence[str] = PARITY_MODES_ALL,
    ) -> SwitchResult:
        state_before = self.coordinator.academy_state()
        anchor_weights = tuple(str(w) for w in (weights if weights is not None else state_before.weights))
        anchor_step = state_before.step_index if step_index is None else int(step_index)

        # 1) Ledger-free trial under the candidate rules.  This may run concurrently
        #    with any number of other trials or live submissions.
        trial = self.runner.run_trial(
            tickets,
            candidate,
            weights=anchor_weights,
            step_index=anchor_step,
            micro_batch_size=micro_batch_size,
            verify_parity=verify_parity,
            parity_modes=parity_modes,
        )

        # 2) System-side activation decision from the observed report waves.
        controller = TrialWindowController(config)
        decision: ActivationDecision | None = None
        if observations:
            for observation in observations:
                decision = controller.observe(observation, candidate)
        else:
            corpus = self.runner.coerce_tickets(tickets)
            if now_ms is None:
                now_ms = max((t.event_ts_ms for t in corpus if not t.is_padding), default=int(config.start_ms if config else 0))
            decision = controller.observe(
                TrialObservation(at_ms=int(now_ms), tickets=corpus), candidate
            )

        should_switch = bool(force or (auto_activate and decision is not None and decision.activate))

        # 3) Expired old tickets are always classified so the caller can audit them,
        #    even when the activation decision is not yet due.
        returned = self.classify_returns(
            old_tickets,
            now_ms=int(now_ms if now_ms is not None else (decision.at_ms if decision else 0)),
            window_end_ms=window_end_ms,
            late_grace_ms=late_grace_ms,
            batch_id=old_batch_id,
            from_policy_version=state_before.policy_version,
        )
        returned_ids = {item.slot_id for item in returned}
        carried_ids = tuple(ticket.slot_id for ticket in old_tickets if ticket.slot_id not in returned_ids)

        if not should_switch:
            return SwitchResult(
                switched=False,
                reason=f"activation_not_due:{decision.reason if decision else 'no_decision'}",
                decision=decision,
                trial=trial,
                state_before=state_before.to_dict(),
                state_after=None,
                returned_tickets=returned,
                carried_ticket_ids=carried_ids,
            )

        # 4) Barrier-protected publish + return ledger write.  The trial's
        #    projected weight step is deliberately NOT committed here: trials
        #    never mutate the official checkpoint; real batches apply steps.
        returns_payload = [
            {
                "slot_id": item.slot_id,
                "center_id": item.center_id,
                "booth_code": item.booth_code,
                "batch_id": item.batch_id,
                "from_policy_version": item.from_policy_version,
                "reason": item.reason,
                "event_ts_ms": item.event_ts_ms,
                "detail": {"activation_reason": decision.reason if decision else reason},
            }
            for item in returned
        ]
        switch_info = self.coordinator.switch_policy_with_returns(
            candidate, returns_payload, reason=reason
        )
        state_after = self.coordinator.academy_state()
        return SwitchResult(
            switched=True,
            reason=decision.reason if decision is not None and not force else reason,
            decision=decision,
            trial=trial,
            state_before=state_before.to_dict(),
            state_after=state_after.to_dict(),
            returned_tickets=returned,
            carried_ticket_ids=carried_ids,
            ledger_return_ids=tuple(switch_info.get("return_ids", ())),
            switch_info=switch_info,
        )
