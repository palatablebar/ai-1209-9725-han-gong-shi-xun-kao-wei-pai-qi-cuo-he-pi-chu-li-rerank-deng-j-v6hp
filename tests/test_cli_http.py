"""Unit tests for CLI commands and standard-library HTTP API."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from welder_bay_match.cli import main as cli_main
from welder_bay_match.exam_audit_diff import WelderBayMatchCoordinator
from welder_bay_match.http_api import AcademyHTTPServer, AcademyHttpRouter


class TestCliAndHttp(unittest.TestCase):
    def test_http_healthz_routes_and_unknown_404(self) -> None:
        coord = WelderBayMatchCoordinator(db_path=":memory:")
        try:
            router = AcademyHttpRouter(coord)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")

            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            self.assertIn("POST /api/v1/academy/batches", routes["routes"])

            code_404, err = router.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(code_404, 404)
            self.assertEqual(err["error"], "not_found")
        finally:
            coord.close()

    def test_http_batch_submit_state_rollback_and_audit(self) -> None:
        coord = WelderBayMatchCoordinator(db_path=":memory:")
        try:
            router = AcademyHttpRouter(coord)
            body = json.dumps(
                {
                    "batch_id": "HTTP-B1",
                    "window_start_ms": 10000,
                    "window_end_ms": 20000,
                    "policy_version": "v1",
                    "base_revision": 1,
                    "tickets": [
                        {
                            "slot_id": "S-1",
                            "center_id": "CTR-EAST",
                            "booth_code": "BAY-01",
                            "coupon_grade": "Q235-12MM",
                            "examiner_id": "EXM-1",
                            "event_ts_ms": 12000,
                            "bay_capacity": 62.0,
                            "coupon_thickness_mm": 12.0,
                            "wait_elapsed_sec": 150.0,
                            "examiner_load_ratio": 0.5,
                            "match_affinity": 0.8,
                        }
                    ],
                }
            )
            code, res = router.dispatch("POST", "/api/v1/academy/batches", body)
            self.assertEqual(code, 200)
            self.assertTrue(res["commit_allowed"])

            code_s, state = router.dispatch("GET", "/api/v1/academy/state")
            self.assertEqual(code_s, 200)
            self.assertEqual(state["revision"], 2)

            rb_body = json.dumps({"target_version": "v1", "retract_batch_ids": ["HTTP-B1"], "reason": "api_test"})
            code_rb, rb = router.dispatch("POST", "/api/v1/academy/policies/rollback", rb_body)
            self.assertEqual(code_rb, 200)
            self.assertIn("HTTP-B1", rb["frozen_batches"])

            code_a, audit = router.dispatch("GET", "/api/v1/academy/audit?limit=10")
            self.assertEqual(code_a, 200)
            self.assertTrue(len(audit["entries"]) >= 2)
        finally:
            coord.close()

    def test_http_ephemeral_port_smoke(self) -> None:
        coord = WelderBayMatchCoordinator(db_path=":memory:")
        server = AcademyHTTPServer(("127.0.0.1", 0), coord)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "welder_bay_match")
        finally:
            server.shutdown()
            server.server_close()
            coord.close()
            thread.join(timeout=2)

    def test_cli_demo_and_fault_replay_and_fuzz_alias(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["five_way_parity"]["all_matched"])
        self.assertTrue(demo_out["frozen_replay_blocked"])

        buf_fuzz = io.StringIO()
        with contextlib.redirect_stdout(buf_fuzz):
            rc_fuzz = cli_main(["fuzz"])
        self.assertEqual(rc_fuzz, 0)
        fuzz_out = json.loads(buf_fuzz.getvalue())
        self.assertTrue(fuzz_out["all_passed"])

    def test_cli_bench_outputs_metrics(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "100", "--batch-size", "25"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["items"], 100)
        self.assertEqual(out["batches"], 4)
