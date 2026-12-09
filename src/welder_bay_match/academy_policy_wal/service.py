"""SQLite WAL storage service for policy versions, checkpoints, and rollback freezing."""

from __future__ import annotations

from datetime import datetime, timezone
import functools
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterable, Sequence

from .contracts import (
    AuditJournalEntry,
    BatchCommitRecord,
    CheckpointRecord,
    FrozenBatchError,
    PolicyConflictError,
    PolicyRuleSnapshot,
    PolicyStoreError,
    StaleRevisionError,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _locked(method):
    """Serialize every use of the single shared SQLite connection.

    The store exposes one connection (also shared by the multi-threaded HTTP
    server).  sqlite3 connections are not safe for interleaved use from several
    threads, and the explicit ``BEGIN IMMEDIATE`` transactions must never
    overlap.  ``RLock`` keeps nested public calls (e.g. ``commit_batch`` reading
    the active policy) re-entrant on the same thread.
    """

    @functools.wraps(method)
    def wrapper(self: "AcademyPolicyStore", *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class AcademyPolicyStore:
    """Manages versioned scheduling rules and ranking checkpoints over SQLite WAL."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_policy: PolicyRuleSnapshot | None = None,
        initial_weights: tuple[str, ...] = ("0.25", "0.25", "-0.25", "-0.25"),
    ) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # Must be created before any decorated public method runs.
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_wal()
        self._init_schema()
        self._bootstrap_defaults(initial_policy or PolicyRuleSnapshot(), initial_weights)

    def _configure_wal(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA foreign_keys=ON;")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS policy_versions (
                policy_version TEXT PRIMARY KEY,
                revision INTEGER NOT NULL,
                params_json TEXT NOT NULL,
                is_active INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                policy_version TEXT NOT NULL,
                revision INTEGER NOT NULL,
                step_index INTEGER NOT NULL,
                weights_json TEXT NOT NULL,
                grad_digest TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batch_commits (
                batch_id TEXT PRIMARY KEY,
                payload_digest TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                base_revision INTEGER NOT NULL,
                resulting_revision INTEGER NOT NULL,
                status TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_journal (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                revision INTEGER NOT NULL,
                detail_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ticket_returns (
                return_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                slot_id TEXT NOT NULL,
                center_id TEXT NOT NULL,
                booth_code TEXT NOT NULL,
                from_policy_version TEXT NOT NULL,
                to_policy_version TEXT NOT NULL,
                reason TEXT NOT NULL,
                event_ts_ms INTEGER,
                detail_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_ticket_returns_slot
                ON ticket_returns(slot_id);
            CREATE INDEX IF NOT EXISTS idx_ticket_returns_created
                ON ticket_returns(created_at);
            """
        )

    def _bootstrap_defaults(self, policy: PolicyRuleSnapshot, initial_weights: tuple[str, ...]) -> None:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM policy_versions;").fetchone()
            if row["cnt"] == 0:
                now = _utc_now()
                self._conn.execute(
                    "INSERT INTO policy_versions(policy_version, revision, params_json, is_active, created_at) "
                    "VALUES (?, ?, ?, 1, ?);",
                    (policy.policy_version, policy.revision, json.dumps(policy.to_params_dict(), sort_keys=True), now),
                )
                ckpt_id = f"{policy.policy_version}-rev-{policy.revision}"
                self._conn.execute(
                    "INSERT INTO checkpoints(checkpoint_id, policy_version, revision, step_index, weights_json, grad_digest, created_at) "
                    "VALUES (?, ?, ?, 0, ?, 'genesis', ?);",
                    (ckpt_id, policy.policy_version, policy.revision, json.dumps(list(initial_weights)), now),
                )
                self._append_audit("POLICY_BOOTSTRAPPED", "-", policy.policy_version, policy.revision, {"step_index": 0}, now)
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_locked
    def close(self) -> None:
        self._conn.close()

    def _append_audit(
        self,
        event_type: str,
        batch_id: str,
        policy_version: str,
        revision: int,
        detail: dict[str, Any],
        created_at: str | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO audit_journal(event_type, batch_id, policy_version, revision, detail_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?);",
            (event_type, batch_id, policy_version, revision, json.dumps(detail, sort_keys=True), created_at or _utc_now()),
        )

    @_locked
    def active_policy(self) -> PolicyRuleSnapshot:
        row = self._conn.execute(
            "SELECT policy_version, revision, params_json, is_active FROM policy_versions WHERE is_active = 1 LIMIT 1;"
        ).fetchone()
        if row is None:
            raise PolicyStoreError("No active scheduling policy found")
        return PolicyRuleSnapshot.from_parts(
            row["policy_version"], row["revision"], json.loads(row["params_json"]), bool(row["is_active"])
        )

    @_locked
    def active_checkpoint(self) -> CheckpointRecord:
        policy = self.active_policy()
        row = self._conn.execute(
            "SELECT checkpoint_id, policy_version, revision, step_index, weights_json, grad_digest, created_at "
            "FROM checkpoints WHERE policy_version = ? ORDER BY revision DESC LIMIT 1;",
            (policy.policy_version,),
        ).fetchone()
        if row is None:
            raise PolicyStoreError(f"Missing checkpoint for active policy {policy.policy_version}")
        return CheckpointRecord(
            checkpoint_id=row["checkpoint_id"],
            policy_version=row["policy_version"],
            revision=int(row["revision"]),
            step_index=int(row["step_index"]),
            weights=tuple(str(w) for w in json.loads(row["weights_json"])),
            grad_digest=row["grad_digest"],
            created_at=row["created_at"],
        )

    @_locked
    def frozen_batch_ids(self) -> frozenset[str]:
        rows = self._conn.execute("SELECT batch_id FROM batch_commits WHERE status = 'FROZEN';").fetchall()
        return frozenset(row["batch_id"] for row in rows)

    @_locked
    def get_batch_record(self, batch_id: str) -> BatchCommitRecord | None:
        row = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?;", (batch_id,)).fetchone()
        if row is None:
            return None
        return BatchCommitRecord(
            batch_id=row["batch_id"],
            payload_digest=row["payload_digest"],
            policy_version=row["policy_version"],
            base_revision=int(row["base_revision"]),
            resulting_revision=int(row["resulting_revision"]),
            status=row["status"],
            summary=json.loads(row["summary_json"]),
        )

    @_locked
    def publish_policy(
        self,
        new_policy: PolicyRuleSnapshot,
        carry_weights: tuple[str, ...] | None = None,
    ) -> CheckpointRecord:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            current = self.active_policy()
            current_ckpt = self.active_checkpoint()
            next_rev = max(current.revision, current_ckpt.revision) + 1
            now = _utc_now()
            self._conn.execute("UPDATE policy_versions SET is_active = 0 WHERE is_active = 1;")
            existing = self._conn.execute(
                "SELECT policy_version FROM policy_versions WHERE policy_version = ?;",
                (new_policy.policy_version,),
            ).fetchone()
            params_json = json.dumps(new_policy.to_params_dict(), sort_keys=True)
            if existing is not None:
                self._conn.execute(
                    "UPDATE policy_versions SET revision = ?, params_json = ?, is_active = 1 WHERE policy_version = ?;",
                    (next_rev, params_json, new_policy.policy_version),
                )
            else:
                self._conn.execute(
                    "INSERT INTO policy_versions(policy_version, revision, params_json, is_active, created_at) "
                    "VALUES (?, ?, ?, 1, ?);",
                    (new_policy.policy_version, next_rev, params_json, now),
                )
            weights = carry_weights if carry_weights is not None else current_ckpt.weights
            ckpt_id = f"{new_policy.policy_version}-rev-{next_rev}"
            self._conn.execute(
                "INSERT INTO checkpoints(checkpoint_id, policy_version, revision, step_index, weights_json, grad_digest, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                (ckpt_id, new_policy.policy_version, next_rev, current_ckpt.step_index, json.dumps(list(weights)), "policy_promote", now),
            )
            self._append_audit(
                "POLICY_PUBLISHED",
                "-",
                new_policy.policy_version,
                next_rev,
                {"previous_version": current.policy_version, "previous_revision": current.revision},
                now,
            )
            self._conn.execute("COMMIT;")
            return CheckpointRecord(ckpt_id, new_policy.policy_version, next_rev, current_ckpt.step_index, weights, "policy_promote", now)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_locked
    def commit_batch(
        self,
        batch_id: str,
        payload_digest: str,
        policy_version: str,
        base_revision: int,
        new_weights: tuple[str, ...],
        new_step_index: int,
        grad_digest: str,
        summary: dict[str, Any],
    ) -> BatchCommitRecord:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?;", (batch_id,)).fetchone()
            if existing is not None:
                if existing["status"] == "FROZEN":
                    raise FrozenBatchError(f"Batch {batch_id} is frozen and cannot commit")
                if existing["payload_digest"] != payload_digest:
                    raise PolicyConflictError(f"Batch {batch_id} already committed with conflicting digest")
                self._conn.execute("COMMIT;")
                return BatchCommitRecord(
                    batch_id=existing["batch_id"],
                    payload_digest=existing["payload_digest"],
                    policy_version=existing["policy_version"],
                    base_revision=int(existing["base_revision"]),
                    resulting_revision=int(existing["resulting_revision"]),
                    status=existing["status"],
                    summary=json.loads(existing["summary_json"]),
                    idempotent_replay=True,
                )

            active = self.active_policy()
            if policy_version != active.policy_version or int(base_revision) != active.revision:
                raise StaleRevisionError(
                    f"Stale version/revision: batch=({policy_version}, {base_revision}) "
                    f"active=({active.policy_version}, {active.revision})"
                )

            next_rev = active.revision + 1
            now = _utc_now()
            self._conn.execute(
                "UPDATE policy_versions SET revision = ? WHERE policy_version = ?;",
                (next_rev, active.policy_version),
            )
            ckpt_id = f"{active.policy_version}-rev-{next_rev}"
            self._conn.execute(
                "INSERT INTO checkpoints(checkpoint_id, policy_version, revision, step_index, weights_json, grad_digest, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                (ckpt_id, active.policy_version, next_rev, int(new_step_index), json.dumps(list(new_weights)), grad_digest, now),
            )
            self._conn.execute(
                "INSERT INTO batch_commits(batch_id, payload_digest, policy_version, base_revision, resulting_revision, status, summary_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?);",
                (batch_id, payload_digest, policy_version, int(base_revision), next_rev, json.dumps(summary, sort_keys=True), now),
            )
            self._append_audit(
                "BATCH_COMMITTED",
                batch_id,
                policy_version,
                next_rev,
                {"base_revision": base_revision, "step_index": new_step_index, "grad_digest": grad_digest},
                now,
            )
            self._conn.execute("COMMIT;")
            return BatchCommitRecord(batch_id, payload_digest, policy_version, int(base_revision), next_rev, "COMMITTED", summary, False)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_locked
    def rollback_policy(
        self,
        target_version: str,
        retract_batch_ids: Iterable[str] = (),
        reason: str = "operator_rollback",
    ) -> dict[str, Any]:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            target_policy_row = self._conn.execute(
                "SELECT policy_version, params_json FROM policy_versions WHERE policy_version = ?;",
                (target_version,),
            ).fetchone()
            if target_policy_row is None:
                raise PolicyStoreError(f"Unknown target policy version: {target_version}")
            target_ckpt_row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE policy_version = ? ORDER BY revision ASC LIMIT 1;",
                (target_version,),
            ).fetchone()
            if target_ckpt_row is None:
                raise PolicyStoreError(f"No checkpoint found for policy version: {target_version}")

            current = self.active_policy()
            max_rev_row = self._conn.execute("SELECT COALESCE(MAX(revision), 0) AS mx FROM checkpoints;").fetchone()
            next_rev = max(current.revision, int(max_rev_row["mx"])) + 1
            now = _utc_now()

            self._conn.execute("UPDATE policy_versions SET is_active = 0 WHERE is_active = 1;")
            self._conn.execute(
                "UPDATE policy_versions SET revision = ?, is_active = 1 WHERE policy_version = ?;",
                (next_rev, target_version),
            )
            ckpt_id = f"{target_version}-rev-{next_rev}"
            self._conn.execute(
                "INSERT INTO checkpoints(checkpoint_id, policy_version, revision, step_index, weights_json, grad_digest, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                (
                    ckpt_id,
                    target_version,
                    next_rev,
                    int(target_ckpt_row["step_index"]),
                    target_ckpt_row["weights_json"],
                    f"rollback_from_{current.policy_version}_rev_{current.revision}",
                    now,
                ),
            )

            frozen_ids: list[str] = []
            superseded_rows = self._conn.execute(
                "SELECT batch_id FROM batch_commits WHERE policy_version != ? AND status != 'FROZEN';",
                (target_version,),
            ).fetchall()
            for row in superseded_rows:
                bid = row["batch_id"]
                self._conn.execute("UPDATE batch_commits SET status = 'FROZEN' WHERE batch_id = ?;", (bid,))
                frozen_ids.append(bid)

            for bid in retract_batch_ids:
                exists = self._conn.execute("SELECT batch_id FROM batch_commits WHERE batch_id = ?;", (bid,)).fetchone()
                if exists is not None:
                    self._conn.execute("UPDATE batch_commits SET status = 'FROZEN' WHERE batch_id = ?;", (bid,))
                else:
                    self._conn.execute(
                        "INSERT INTO batch_commits(batch_id, payload_digest, policy_version, base_revision, resulting_revision, status, summary_json, created_at) "
                        "VALUES (?, 'retracted', ?, ?, ?, 'FROZEN', ?, ?);",
                        (bid, current.policy_version, current.revision, next_rev, json.dumps({"reason": reason}), now),
                    )
                if bid not in frozen_ids:
                    frozen_ids.append(bid)

            self._append_audit(
                "POLICY_ROLLBACK",
                ",".join(frozen_ids) if frozen_ids else "-",
                target_version,
                next_rev,
                {"from_version": current.policy_version, "from_revision": current.revision, "reason": reason, "frozen_batches": frozen_ids},
                now,
            )
            self._conn.execute("COMMIT;")
            return {
                "active_policy_version": target_version,
                "new_revision": next_rev,
                "restored_step_index": int(target_ckpt_row["step_index"]),
                "restored_weights": [str(w) for w in json.loads(target_ckpt_row["weights_json"])],
                "frozen_batches": sorted(frozen_ids),
            }
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_locked
    def retract_batch(self, batch_id: str, reason: str = "late_retraction") -> None:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            active = self.active_policy()
            now = _utc_now()
            exists = self._conn.execute("SELECT batch_id FROM batch_commits WHERE batch_id = ?;", (batch_id,)).fetchone()
            if exists is not None:
                self._conn.execute("UPDATE batch_commits SET status = 'FROZEN' WHERE batch_id = ?;", (batch_id,))
            else:
                self._conn.execute(
                    "INSERT INTO batch_commits(batch_id, payload_digest, policy_version, base_revision, resulting_revision, status, summary_json, created_at) "
                    "VALUES (?, 'retracted', ?, ?, ?, 'FROZEN', ?, ?);",
                    (batch_id, active.policy_version, active.revision, active.revision, json.dumps({"reason": reason}), now),
                )
            self._append_audit("BATCH_FROZEN", batch_id, active.policy_version, active.revision, {"reason": reason}, now)
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_locked
    def record_audit_event(
        self,
        event_type: str,
        batch_id: str,
        policy_version: str,
        revision: int,
        detail: dict[str, Any],
    ) -> None:
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            self._append_audit(event_type, batch_id, policy_version, revision, detail)
            self._conn.execute("COMMIT;")
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_locked
    def recent_audit(self, limit: int = 50) -> list[AuditJournalEntry]:
        rows = self._conn.execute(
            "SELECT seq, event_type, batch_id, policy_version, revision, detail_json, created_at "
            "FROM audit_journal ORDER BY seq DESC LIMIT ?;",
            (int(limit),),
        ).fetchall()
        return [
            AuditJournalEntry(
                seq=int(row["seq"]),
                event_type=row["event_type"],
                batch_id=row["batch_id"],
                policy_version=row["policy_version"],
                revision=int(row["revision"]),
                detail=json.loads(row["detail_json"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    @_locked
    def batch_counts(self) -> dict[str, int]:
        rows = self._conn.execute("SELECT status, COUNT(*) AS cnt FROM batch_commits GROUP BY status;").fetchall()
        counts = {"COMMITTED": 0, "FROZEN": 0}
        for row in rows:
            counts[str(row["status"])] = int(row["cnt"])
        return counts

    @_locked
    def record_ticket_returns(
        self,
        returns: Sequence[dict[str, Any]],
        *,
        to_policy_version: str,
        revision: int,
        reason: str = "expired_after_switch",
    ) -> list[str]:
        """Persist tickets returned to their centers after a policy switch.

        Each return row is an auditable ledger fact; the call runs in one
        ``BEGIN IMMEDIATE`` transaction together with a ``TICKETS_RETURNED``
        journal entry.  Returns the generated ``return_id`` values.
        """
        import uuid

        if not returns:
            return []
        self._conn.execute("BEGIN IMMEDIATE;")
        return_ids: list[str] = []
        try:
            now = _utc_now()
            batch_ids: list[str] = []
            for item in returns:
                return_id = str(item.get("return_id") or f"RET-{uuid.uuid4().hex[:16]}")
                return_ids.append(return_id)
                batch_id = str(item.get("batch_id", "-") or "-")
                if batch_id != "-" and batch_id not in batch_ids:
                    batch_ids.append(batch_id)
                self._conn.execute(
                    "INSERT INTO ticket_returns("
                    "return_id, batch_id, slot_id, center_id, booth_code, "
                    "from_policy_version, to_policy_version, reason, event_ts_ms, "
                    "detail_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
                    (
                        return_id,
                        batch_id,
                        str(item["slot_id"]),
                        str(item.get("center_id", "")),
                        str(item.get("booth_code", "")),
                        str(item.get("from_policy_version", "-")),
                        to_policy_version,
                        str(item.get("reason", reason)),
                        int(item["event_ts_ms"]) if item.get("event_ts_ms") is not None else None,
                        json.dumps(item.get("detail", {}), sort_keys=True),
                        now,
                    ),
                )
            self._append_audit(
                "TICKETS_RETURNED",
                ",".join(batch_ids) if batch_ids else "-",
                to_policy_version,
                int(revision),
                {
                    "reason": reason,
                    "returned_count": len(returns),
                    "slot_ids": [str(item["slot_id"]) for item in returns],
                },
                now,
            )
            self._conn.execute("COMMIT;")
            return return_ids
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    @_locked
    def recent_ticket_returns(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT return_id, batch_id, slot_id, center_id, booth_code, "
            "from_policy_version, to_policy_version, reason, event_ts_ms, "
            "detail_json, created_at FROM ticket_returns ORDER BY rowid DESC LIMIT ?;",
            (max(1, min(1000, int(limit))),),
        ).fetchall()
        return [
            {
                "return_id": row["return_id"],
                "batch_id": row["batch_id"],
                "slot_id": row["slot_id"],
                "center_id": row["center_id"],
                "booth_code": row["booth_code"],
                "from_policy_version": row["from_policy_version"],
                "to_policy_version": row["to_policy_version"],
                "reason": row["reason"],
                "event_ts_ms": row["event_ts_ms"],
                "detail": json.loads(row["detail_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    @_locked
    def returned_slot_ids(self) -> frozenset[str]:
        rows = self._conn.execute("SELECT slot_id FROM ticket_returns;").fetchall()
        return frozenset(row["slot_id"] for row in rows)
