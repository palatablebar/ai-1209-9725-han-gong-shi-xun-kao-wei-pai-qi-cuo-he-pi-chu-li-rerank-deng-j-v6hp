"""End-to-end welder bay scheduling coordinator and pre/post parity audit service."""

from __future__ import annotations

import functools
from decimal import Decimal
from pathlib import Path
import threading
from typing import Any, Iterable, Sequence

from welder_bay_match.academy_policy_wal import (
    AcademyPolicyStore,
    FrozenBatchError,
    PolicyConflictError,
    PolicyRuleSnapshot,
)
from welder_bay_match.booth_pad_norm import BoothNormalizer
from welder_bay_match.center_decimal_red import CenterDecimalReducer
from welder_bay_match.exam_slot_intake import ExamSlotTicket, SlotIntakeEngine, WindowPolicy
from welder_bay_match.safety_quota_gate import SafetyQuotaGate
from welder_bay_match.schedule_grad_step import ScheduleGradStepper

from .contracts import AcademyStateView, AuditReconciliationDiff


def _serialized(method):
    """Serialize coordinator read-compute-commit critical sections.

    The HTTP layer serves several center report threads on one coordinator.
    Holding this re-entrant lock across a whole batch (or policy switch) makes
    the optimistic revision check meaningful end-to-end and guarantees a
    client can never observe a half-switched policy: a batch that starts before
    a switch fully commits under the old snapshot, while every batch started
    afterwards reads the new active revision.
    """

    @functools.wraps(method)
    def wrapper(self: "WelderBayMatchCoordinator", *args: Any, **kwargs: Any) -> Any:
        with self.op_lock:
            return method(self, *args, **kwargs)

    return wrapper


class WelderBayMatchCoordinator:
    """Coordinates intake, normalization, Decimal reduction, gating, and WAL commits."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        store: AcademyPolicyStore | None = None,
    ) -> None:
        self.op_lock = threading.RLock()
        self.store = store or AcademyPolicyStore(db_path=db_path)
        self.intake = SlotIntakeEngine()
        self.normalizer = BoothNormalizer()
        self.reducer = CenterDecimalReducer()
        self.stepper = ScheduleGradStepper(self.reducer)
        self.gate = SafetyQuotaGate()

    def close(self) -> None:
        self.store.close()

    @_serialized
    def academy_state(self) -> AcademyStateView:
        policy = self.store.active_policy()
        ckpt = self.store.active_checkpoint()
        counts = self.store.batch_counts()
        return AcademyStateView(
            policy_version=policy.policy_version,
            revision=policy.revision,
            step_index=ckpt.step_index,
            weights=ckpt.weights,
            grad_digest=ckpt.grad_digest,
            committed_batches=counts.get("COMMITTED", 0),
            frozen_batches=counts.get("FROZEN", 0),
        )

    @_serialized
    def publish_policy(self, snapshot: PolicyRuleSnapshot) -> AcademyStateView:
        self.store.publish_policy(snapshot)
        return self.academy_state()

    @_serialized
    def process_batch(
        self,
        batch_id: str,
        tickets: Sequence[ExamSlotTicket],
        window: WindowPolicy,
        policy_version: str | None = None,
        base_revision: int | None = None,
        micro_batch_size: int = 8,
        pad_tail: bool = True,
    ) -> AuditReconciliationDiff:
        active_policy = self.store.active_policy()
        ckpt = self.store.active_checkpoint()
        frozen_ids = self.store.frozen_batch_ids()

        claimed_version = policy_version if policy_version is not None else active_policy.policy_version
        claimed_revision = base_revision if base_revision is not None else active_policy.revision

        envelope = self.intake.ingest_batch(
            batch_id=batch_id,
            tickets=tickets,
            window=window,
            policy_version=claimed_version,
            base_revision=claimed_revision,
        )

        existing = self.store.get_batch_record(batch_id)
        if existing is not None:
            if existing.status == "FROZEN":
                self.store.record_audit_event(
                    "COMMIT_BLOCKED",
                    batch_id,
                    active_policy.policy_version,
                    active_policy.revision,
                    {"reason": "batch_frozen_by_rollback_or_retraction"},
                )
                raise FrozenBatchError(f"Batch {batch_id} is frozen and cannot commit")
            if existing.payload_digest != envelope.payload_digest:
                raise PolicyConflictError(f"Batch {batch_id} already exists with different payload digest")
            saved = dict(existing.summary)
            return AuditReconciliationDiff(
                batch_id=batch_id,
                policy_version=existing.policy_version,
                base_revision=existing.base_revision,
                resulting_revision=existing.resulting_revision,
                active_count=int(saved.get("active_count", envelope.active_count)),
                padding_masked_count=int(saved.get("padding_masked_count", envelope.padding_count)),
                sentinel_filtered_count=int(saved.get("sentinel_filtered_count", 0)),
                quarantined_count=int(saved.get("quarantined_count", 0)),
                heavy_tail_preserved_count=int(saved.get("heavy_tail_preserved_count", 0)),
                step_applied=bool(saved.get("step_applied", False)),
                idempotent_replay=True,
                commit_allowed=True,
                block_reason=None,
                pre_weights=tuple(saved.get("pre_weights", ckpt.weights)),
                post_weights=tuple(saved.get("post_weights", ckpt.weights)),
                weight_deltas=tuple(saved.get("weight_deltas", ("0", "0", "0", "0"))),
                micro_full_parity_match=bool(saved.get("micro_full_parity_match", True)),
                reduction_digest=str(saved.get("reduction_digest", "")),
                top_ranked_slots=tuple(saved.get("top_ranked_slots", ())),
            )

        norm_result = self.normalizer.normalize_batch(envelope.tickets, active_policy)
        screen_result = self.gate.screen_samples(norm_result.samples, active_policy)

        full_shard = self.reducer.reduce_samples(screen_result.screened_samples, ckpt.weights, active_policy, shard_id="FULL")
        full_reduction = self.reducer.merge_shards([full_shard], active_policy)

        chunks = self.intake.partition_micro_batches(
            [s.ticket for s in screen_result.screened_samples if s.is_valid],
            batch_size=max(1, micro_batch_size),
            pad_tail=pad_tail,
            base_ts_ms=window.window_start_ms,
        )
        chunk_samples = [
            self.gate.screen_samples(self.normalizer.normalize_batch(chunk, active_policy).samples, active_policy).screened_samples
            for chunk in chunks
        ]
        outcome = self.stepper.accumulate_and_step(chunk_samples, ckpt.weights, ckpt.step_index, active_policy)
        parity_match = outcome.reduction_digest == full_reduction.reduction_digest

        decision = self.gate.evaluate_commit_gate(
            batch_id=batch_id,
            batch_policy_version=claimed_version,
            batch_base_revision=claimed_revision,
            active_policy=active_policy,
            frozen_batch_ids=frozen_ids,
            outcome=outcome,
            screen=screen_result,
            parity_verified=parity_match,
        )

        if not decision.commit_allowed:
            self.store.record_audit_event(
                "COMMIT_BLOCKED",
                batch_id,
                active_policy.policy_version,
                active_policy.revision,
                {
                    "reason": decision.block_reason,
                    "claimed_version": claimed_version,
                    "claimed_revision": claimed_revision,
                },
            )
            return AuditReconciliationDiff(
                batch_id=batch_id,
                policy_version=active_policy.policy_version,
                base_revision=active_policy.revision,
                resulting_revision=active_policy.revision,
                active_count=screen_result.active_count,
                padding_masked_count=norm_result.padding_masked_count,
                sentinel_filtered_count=norm_result.sentinel_filtered_count,
                quarantined_count=len(screen_result.quarantined_slots),
                heavy_tail_preserved_count=len(screen_result.downweighted_slots),
                step_applied=False,
                idempotent_replay=False,
                commit_allowed=False,
                block_reason=decision.block_reason,
                pre_weights=ckpt.weights,
                post_weights=ckpt.weights,
                weight_deltas=("0", "0", "0", "0"),
                micro_full_parity_match=parity_match,
                reduction_digest=outcome.reduction_digest,
                top_ranked_slots=(),
            )

        ranked = self.stepper.score_samples(screen_result.screened_samples, outcome.updated_weights, active_policy)
        top_ranked = tuple(
            {
                "slot_id": item.slot_id,
                "center_id": item.center_id,
                "booth_code": item.booth_code,
                "coupon_grade": item.coupon_grade,
                "score": str(round(float(item.score), 6)),
            }
            for item in ranked[:5]
        )
        deltas = tuple(
            str(Decimal(outcome.updated_weights[i]) - Decimal(ckpt.weights[i]))
            for i in range(4)
        )
        summary_payload: dict[str, Any] = {
            "active_count": screen_result.active_count,
            "padding_masked_count": norm_result.padding_masked_count,
            "sentinel_filtered_count": norm_result.sentinel_filtered_count,
            "quarantined_count": len(screen_result.quarantined_slots),
            "heavy_tail_preserved_count": len(screen_result.downweighted_slots),
            "step_applied": outcome.step_applied,
            "pre_weights": list(ckpt.weights),
            "post_weights": list(outcome.updated_weights),
            "weight_deltas": list(deltas),
            "micro_full_parity_match": parity_match,
            "reduction_digest": outcome.reduction_digest,
            "top_ranked_slots": list(top_ranked),
        }
        commit_rec = self.store.commit_batch(
            batch_id=batch_id,
            payload_digest=envelope.payload_digest,
            policy_version=claimed_version,
            base_revision=claimed_revision,
            new_weights=outcome.updated_weights,
            new_step_index=outcome.updated_step,
            grad_digest=outcome.reduction_digest,
            summary=summary_payload,
        )
        return AuditReconciliationDiff(
            batch_id=batch_id,
            policy_version=commit_rec.policy_version,
            base_revision=commit_rec.base_revision,
            resulting_revision=commit_rec.resulting_revision,
            active_count=screen_result.active_count,
            padding_masked_count=norm_result.padding_masked_count,
            sentinel_filtered_count=norm_result.sentinel_filtered_count,
            quarantined_count=len(screen_result.quarantined_slots),
            heavy_tail_preserved_count=len(screen_result.downweighted_slots),
            step_applied=outcome.step_applied,
            idempotent_replay=commit_rec.idempotent_replay,
            commit_allowed=True,
            block_reason=None,
            pre_weights=ckpt.weights,
            post_weights=outcome.updated_weights,
            weight_deltas=deltas,
            micro_full_parity_match=parity_match,
            reduction_digest=outcome.reduction_digest,
            top_ranked_slots=top_ranked,
        )

    @_serialized
    def rollback_policy(
        self,
        target_version: str,
        retract_batch_ids: Iterable[str] = (),
        reason: str = "operator_rollback",
    ) -> dict[str, Any]:
        return self.store.rollback_policy(target_version, retract_batch_ids=retract_batch_ids, reason=reason)

    @_serialized
    def retract_batch(self, batch_id: str, reason: str = "late_retraction") -> None:
        self.store.retract_batch(batch_id, reason=reason)

    @_serialized
    def switch_policy_with_returns(
        self,
        candidate: PolicyRuleSnapshot,
        returns: Sequence[dict[str, Any]],
        *,
        reason: str = "policy_switch",
    ) -> dict[str, Any]:
        """Atomically-ish publish the candidate and record expired-ticket returns.

        The coordinator lock makes the publish plus the return ledger write a
        single barrier against concurrent batch submissions.  Trial/dry-run
        computations never call this path and therefore never touch the ledger.
        """
        checkpoint = self.store.publish_policy(candidate)
        return_ids = self.store.record_ticket_returns(
            returns,
            to_policy_version=candidate.policy_version,
            revision=checkpoint.revision,
            reason=reason,
        )
        return {
            "checkpoint_id": checkpoint.checkpoint_id,
            "active_policy_version": checkpoint.policy_version,
            "new_revision": checkpoint.revision,
            "return_ids": return_ids,
            "returned_count": len(return_ids),
        }

    @_serialized
    def audit_report(self, limit: int = 50) -> dict[str, Any]:
        state = self.academy_state().to_dict()
        entries = [
            {
                "seq": entry.seq,
                "event_type": entry.event_type,
                "batch_id": entry.batch_id,
                "policy_version": entry.policy_version,
                "revision": entry.revision,
                "detail": entry.detail,
                "created_at": entry.created_at,
            }
            for entry in self.store.recent_audit(limit=limit)
        ]
        return {"state": state, "entries": entries}
