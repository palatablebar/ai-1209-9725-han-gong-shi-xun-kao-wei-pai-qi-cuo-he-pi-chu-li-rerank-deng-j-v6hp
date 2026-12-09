"""Standard-library ThreadingHTTPServer API and direct request dispatcher."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from welder_bay_match.academy_policy_wal import (
    FrozenBatchError,
    PolicyConflictError,
    PolicyStoreError,
    StaleRevisionError,
)
from welder_bay_match.exam_audit_diff import WelderBayMatchCoordinator
from welder_bay_match.exam_slot_intake import IntakeError, WindowPolicy
from welder_bay_match.policy_trial import (
    PolicySwitchOrchestrator,
    PolicyTrialRunner,
    TrialWindowConfig,
    policy_from_payload,
)

SUPPORTED_ROUTES = (
    "GET /healthz",
    "GET /routes",
    "GET /api/v1/academy/state",
    "POST /api/v1/academy/batches",
    "POST /api/v1/academy/policies/rollback",
    "POST /api/v1/academy/policies/trial",
    "POST /api/v1/academy/policies/switch",
    "GET /api/v1/academy/ticket-returns",
    "GET /api/v1/academy/audit",
)


class AcademyHttpRouter:
    """Routes HTTP requests directly to WelderBayMatchCoordinator operations."""

    def __init__(
        self,
        coordinator: WelderBayMatchCoordinator,
        trial_runner: PolicyTrialRunner | None = None,
        switch_orchestrator: PolicySwitchOrchestrator | None = None,
    ) -> None:
        self.coordinator = coordinator
        self.trial_runner = trial_runner or PolicyTrialRunner()
        self.switch_orchestrator = switch_orchestrator or PolicySwitchOrchestrator(
            coordinator, self.trial_runner
        )

    @staticmethod
    def _decode_json(raw_body: bytes | str | None) -> dict[str, Any]:
        if raw_body is None or raw_body == b"" or raw_body == "":
            return {}
        text = raw_body.decode("utf-8") if isinstance(raw_body, bytes) else raw_body
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def dispatch(
        self,
        method: str,
        raw_path: str,
        raw_body: bytes | str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        parsed_url = urlparse(raw_path)
        path = parsed_url.path
        query = parse_qs(parsed_url.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            state = self.coordinator.academy_state()
            return HTTPStatus.OK.value, {
                "status": "ok",
                "service": "welder_bay_match",
                "policy_version": state.policy_version,
                "revision": state.revision,
            }

        if upper_method == "GET" and path == "/routes":
            return HTTPStatus.OK.value, {"routes": list(SUPPORTED_ROUTES)}

        if upper_method == "GET" and path == "/api/v1/academy/state":
            return HTTPStatus.OK.value, self.coordinator.academy_state().to_dict()

        if upper_method == "GET" and path == "/api/v1/academy/audit":
            raw_limit = query.get("limit", ["50"])[0]
            try:
                limit = max(1, min(500, int(raw_limit)))
            except ValueError:
                return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_limit"}
            return HTTPStatus.OK.value, self.coordinator.audit_report(limit=limit)

        if upper_method == "GET" and path == "/api/v1/academy/ticket-returns":
            raw_limit = query.get("limit", ["100"])[0]
            try:
                limit = max(1, min(1000, int(raw_limit)))
            except ValueError:
                return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_limit"}
            return HTTPStatus.OK.value, {"returns": self.coordinator.store.recent_ticket_returns(limit=limit)}

        if upper_method == "POST" and path == "/api/v1/academy/batches":
            return self._handle_submit_batch(raw_body)

        if upper_method == "POST" and path == "/api/v1/academy/policies/rollback":
            return self._handle_rollback(raw_body)

        if upper_method == "POST" and path == "/api/v1/academy/policies/trial":
            return self._handle_policy_trial(raw_body)

        if upper_method == "POST" and path == "/api/v1/academy/policies/switch":
            return self._handle_policy_switch(raw_body)

        return HTTPStatus.NOT_FOUND.value, {"error": "not_found", "method": upper_method, "path": path}

    def _handle_submit_batch(self, raw_body: bytes | str | None) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._decode_json(raw_body)
        except (ValueError, UnicodeDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_json", "detail": str(exc)}

        batch_id = str(payload.get("batch_id", "")).strip()
        raw_tickets = payload.get("tickets")
        if not batch_id or not isinstance(raw_tickets, list):
            return HTTPStatus.BAD_REQUEST.value, {"error": "missing_batch_id_or_tickets"}

        try:
            tickets = self.coordinator.intake.parse_tickets(raw_tickets)
            active_policy = self.coordinator.store.active_policy()
            ts_values = [t.event_ts_ms for t in tickets if not t.is_padding]
            default_start = min(ts_values) if ts_values else 0
            default_end = max(ts_values) if ts_values else 0
            window = WindowPolicy(
                window_start_ms=int(payload.get("window_start_ms", default_start)),
                window_end_ms=int(payload.get("window_end_ms", default_end)),
                late_grace_ms=int(payload.get("late_grace_ms", active_policy.late_grace_ms)),
            )
            diff = self.coordinator.process_batch(
                batch_id=batch_id,
                tickets=tickets,
                window=window,
                policy_version=payload.get("policy_version"),
                base_revision=payload.get("base_revision"),
                micro_batch_size=int(payload.get("micro_batch_size", 8)),
                pad_tail=bool(payload.get("pad_tail", True)),
            )
        except IntakeError as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY.value, {"error": "intake_validation_failed", "detail": str(exc)}
        except (FrozenBatchError, PolicyConflictError, StaleRevisionError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": "policy_or_batch_conflict", "detail": str(exc)}

        status_code = HTTPStatus.OK.value if diff.commit_allowed else HTTPStatus.CONFLICT.value
        return status_code, diff.to_dict()

    def _handle_rollback(self, raw_body: bytes | str | None) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._decode_json(raw_body)
        except (ValueError, UnicodeDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_json", "detail": str(exc)}

        target_version = str(payload.get("target_version", "")).strip()
        if not target_version:
            return HTTPStatus.BAD_REQUEST.value, {"error": "missing_target_version"}
        retract_ids = payload.get("retract_batch_ids", [])
        if not isinstance(retract_ids, list):
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_retract_batch_ids"}
        reason = str(payload.get("reason", "api_rollback"))
        try:
            result = self.coordinator.rollback_policy(
                target_version=target_version,
                retract_batch_ids=[str(item) for item in retract_ids],
                reason=reason,
            )
            return HTTPStatus.OK.value, result
        except PolicyStoreError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": "rollback_failed", "detail": str(exc)}

    def _decode_ticket_list(self, payload: dict[str, Any], key: str) -> list[Any]:
        raw_tickets = payload.get(key)
        if raw_tickets is None:
            return []
        if not isinstance(raw_tickets, list):
            raise ValueError(f"{key} must be a list")
        return self.coordinator.intake.parse_tickets(raw_tickets)

    def _handle_policy_trial(self, raw_body: bytes | str | None) -> tuple[int, dict[str, Any]]:
        """Ledger-free candidate-policy dry run with full board and rank parity."""
        try:
            payload = self._decode_json(raw_body)
        except (ValueError, UnicodeDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_json", "detail": str(exc)}
        try:
            if isinstance(payload.get("policy"), dict):
                candidate = policy_from_payload(payload["policy"], default_version="v2-trial", default_revision=2)
            else:
                candidate = self.coordinator.store.active_policy()
            tickets = self._decode_ticket_list(payload, "tickets")
            weights = payload.get("weights")
            if weights is not None:
                if not isinstance(weights, list) or len(weights) != 4:
                    return HTTPStatus.BAD_REQUEST.value, {"error": "weights_must_be_four"}
                weights = [str(w) for w in weights]
            step_index = int(payload.get("step_index", self.coordinator.academy_state().step_index))
            report = self.trial_runner.run_trial(
                tickets,
                candidate,
                weights=weights,
                step_index=step_index,
                micro_batch_size=int(payload.get("micro_batch_size", 8)),
                verify_parity=bool(payload.get("verify_parity", True)),
            )
        except IntakeError as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY.value, {"error": "intake_validation_failed", "detail": str(exc)}
        except (ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "trial_request_invalid", "detail": str(exc)}

        # A trial must never advance the ledger revision.
        state = self.coordinator.academy_state()
        body = report.to_dict()
        body["ledger_state_after_trial"] = {
            "policy_version": state.policy_version,
            "revision": state.revision,
            "committed_batches": state.committed_batches,
            "frozen_batches": state.frozen_batches,
        }
        return HTTPStatus.OK.value, body

    def _handle_policy_switch(self, raw_body: bytes | str | None) -> tuple[int, dict[str, Any]]:
        """Trial -> adaptive decision -> serialized publish -> expired ticket returns."""
        try:
            payload = self._decode_json(raw_body)
        except (ValueError, UnicodeDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "invalid_json", "detail": str(exc)}
        try:
            policy_fragment = payload.get("policy")
            if not isinstance(policy_fragment, dict):
                return HTTPStatus.BAD_REQUEST.value, {"error": "missing_policy_object"}
            candidate = policy_from_payload(policy_fragment, default_version="v2-trial", default_revision=2)
            tickets = self._decode_ticket_list(payload, "tickets")
            old_tickets = self._decode_ticket_list(payload, "old_tickets")
            window_cfg_payload = payload.get("trial_window", {})
            if not isinstance(window_cfg_payload, dict):
                return HTTPStatus.BAD_REQUEST.value, {"error": "trial_window_must_be_object"}
            config = TrialWindowConfig(
                start_ms=int(window_cfg_payload.get("start_ms", 0)),
                max_wait_ms=int(window_cfg_payload.get("max_wait_ms", 60_000)),
                min_tickets=int(window_cfg_payload.get("min_tickets", 32)),
                min_heavy_tickets=int(window_cfg_payload.get("min_heavy_tickets", 1)),
                heavy_threshold_mm=(
                    float(window_cfg_payload["heavy_threshold_mm"])
                    if window_cfg_payload.get("heavy_threshold_mm") is not None
                    else None
                ),
                ad_hoc_deadline_ms=(
                    int(window_cfg_payload["ad_hoc_deadline_ms"])
                    if window_cfg_payload.get("ad_hoc_deadline_ms") is not None
                    else None
                ),
                ad_hoc_min_tickets=int(window_cfg_payload.get("ad_hoc_min_tickets", 1)),
            )
            now_ms = payload.get("now_ms")
            result = self.switch_orchestrator.decide_and_switch(
                candidate,
                tickets,
                old_tickets=old_tickets,
                now_ms=int(now_ms) if now_ms is not None else None,
                window_end_ms=int(payload["window_end_ms"]) if payload.get("window_end_ms") is not None else None,
                late_grace_ms=int(payload.get("late_grace_ms", candidate.late_grace_ms)),
                old_batch_id=str(payload.get("old_batch_id", "-")),
                config=config,
                force=bool(payload.get("force", False)),
                auto_activate=bool(payload.get("auto_activate", True)),
                reason=str(payload.get("reason", "api_policy_switch")),
                micro_batch_size=int(payload.get("micro_batch_size", 8)),
                verify_parity=bool(payload.get("verify_parity", True)),
            )
        except IntakeError as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY.value, {"error": "intake_validation_failed", "detail": str(exc)}
        except (ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": "switch_request_invalid", "detail": str(exc)}

        status_code = HTTPStatus.OK.value if result.switched else HTTPStatus.CONFLICT.value
        return status_code, result.to_dict()


class _AcademyRequestHandler(BaseHTTPRequestHandler):
    router: AcademyHttpRouter

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        status_code, payload = self.router.dispatch("GET", self.path)
        self._send_json(status_code, payload)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        status_code, payload = self.router.dispatch("POST", self.path, body)
        self._send_json(status_code, payload)


class AcademyHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to an AcademyHttpRouter and managed coordinator."""

    def __init__(
        self,
        server_address: tuple[str, int],
        coordinator: WelderBayMatchCoordinator,
    ) -> None:
        self.coordinator = coordinator
        router = AcademyHttpRouter(coordinator)

        class BoundHandler(_AcademyRequestHandler):
            pass

        BoundHandler.router = router
        super().__init__(server_address, BoundHandler)


def create_http_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path | None = None,
) -> AcademyHTTPServer:
    resolved_db = db_path if db_path is not None else os.environ.get("WELDER_DB_PATH", "/data/welder_academy.db")
    coordinator = WelderBayMatchCoordinator(db_path=resolved_db)
    return AcademyHTTPServer((host, port), coordinator)
