"""Command-line entrypoint for demo, linear bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Sequence

from welder_bay_match.academy_policy_wal import FrozenBatchError, PolicyRuleSnapshot
from welder_bay_match.booth_bench_suite import BoothBenchRunner
from welder_bay_match.exam_audit_diff import WelderBayMatchCoordinator
from welder_bay_match.exam_slot_intake import WindowPolicy
from welder_bay_match.http_api import create_http_server
from welder_bay_match.policy_trial import PARITY_MODES_ALL, PARITY_MODES_CHUNKED
from welder_bay_match.policy_trial.scenario import run_deterministic_trial_scenario


def resolve_serve_db_path(raw_path: str) -> str:
    """Use the configured DB path when its directory is writable.

    The container/compose deployment provides ``WELDER_DB_PATH=/data/...`` with
    a writable volume.  A bare local run (for example the documented command
    without Docker) may lack ``/data``; fall back to a per-user temp location
    instead of crashing at startup.
    """
    candidate = Path(raw_path)
    try:
        candidate.parent.mkdir(parents=True, exist_ok=True)
        probe = candidate.parent / ".welder-write-probe"
        probe.touch()
        probe.unlink()
        return str(candidate)
    except OSError:
        fallback_dir = Path(tempfile.gettempdir()) / "welder_bay_match"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return str(fallback_dir / "welder_academy.db")


def run_demo() -> dict[str, object]:
    runner = BoothBenchRunner()
    coord = WelderBayMatchCoordinator(db_path=":memory:")
    try:
        tickets = runner.build_sample_tickets(20)
        window = WindowPolicy(1_730_000_000_000, 1_730_000_100_000, 60_000)

        v1_diff = coord.process_batch(
            "DEMO-V1-001",
            tickets[:10],
            window,
            policy_version="v1",
            base_revision=1,
            micro_batch_size=4,
            pad_tail=True,
        )
        coord.publish_policy(PolicyRuleSnapshot(policy_version="v2", base_lr=0.08, prior_strength=6.0))
        v2_state = coord.academy_state()
        v2_diff = coord.process_batch(
            "DEMO-V2-001",
            tickets[10:20],
            window,
            policy_version=v2_state.policy_version,
            base_revision=v2_state.revision,
            micro_batch_size=3,
            pad_tail=True,
        )
        rollback_info = coord.rollback_policy("v1", retract_batch_ids=("DEMO-V2-001",), reason="demo_verification")
        frozen_blocked = False
        try:
            coord.process_batch("DEMO-V2-001", tickets[10:20], window, policy_version="v2", base_revision=v2_state.revision)
        except FrozenBatchError:
            frozen_blocked = True

        parity = runner.verify_five_way_parity(tickets[:12], micro_batch_size=4)
        final_state = coord.academy_state()
        return {
            "v1_batch": v1_diff.to_dict(),
            "v2_batch": v2_diff.to_dict(),
            "rollback": rollback_info,
            "frozen_replay_blocked": frozen_blocked,
            "five_way_parity": parity.to_dict(),
            "final_state": final_state.to_dict(),
        }
    finally:
        coord.close()


def run_trial_command(args: argparse.Namespace) -> dict[str, object]:
    """Run the adaptive trial/switch scenario with the 1s / 4MiB budget gates."""
    if args.parity_modes == "all":
        parity_modes = PARITY_MODES_ALL
    elif args.parity_modes == "chunked":
        parity_modes = PARITY_MODES_CHUNKED
    else:
        parity_modes = tuple(mode.strip() for mode in args.parity_modes.split(",") if mode.strip())

    outcome = run_deterministic_trial_scenario(
        items=args.items,
        batch_size=args.batch_size,
        seed=args.seed,
        time_limit_ms=float(args.time_limit_ms),
        memory_limit_kib=float(args.memory_limit_kib),
        parity_modes=parity_modes,
    )
    candidate = outcome["candidate"]
    return {
        "command": "policy-trial-switch",
        "candidate_policy": {
            "policy_version": candidate.policy_version,
            "revision": candidate.revision,
            "heavy_coupon_mm": candidate.heavy_coupon_mm,
            "soft_examiner_quota": candidate.soft_examiner_quota,
            "hard_examiner_quota": candidate.hard_examiner_quota,
            "base_lr": candidate.base_lr,
        },
        "corpus_size": outcome["corpus_size"],
        "rare_heavy_ids": outcome["rare_heavy_ids"],
        "activation_timeline": outcome["timeline"],
        "alternative_activation_paths": outcome["alternative_paths"],
        "budget": outcome["budget"],
        "budget_trial": outcome["budget_trial"].to_dict(compact=True),
        "switch": outcome["switch"].to_dict(compact=True),
        "checks": outcome["checks"],
        "all_passed": outcome["all_passed"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="welder_bay_match",
        description="Welding practical exam bay matching, Decimal exact reduction, and versioned ranking CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end scheduling, rollback, and 5-way parity demonstration")

    bench_p = sub.add_parser("bench", help="Run O(N) linear latency and tracemalloc memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Total synthetic exam slot tickets")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size for reduction")

    sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Replay large-offset, sentinel, time-window, and rollback freeze fault scenarios",
    )

    trial_p = sub.add_parser(
        "trial",
        help="Run ledger-isolated 1000-ticket policy trial, adaptive activation, and switch-return scenario",
    )
    trial_p.add_argument("--items", type=int, default=1000, help="Total trial tickets (budget target: 1000)")
    trial_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size for parity modes")
    trial_p.add_argument("--seed", type=int, default=2611, help="Deterministic scenario seed")
    trial_p.add_argument("--time-limit-ms", type=float, default=1000.0, help="Wall-clock trial budget in milliseconds")
    trial_p.add_argument("--memory-limit-kib", type=float, default=4096.0, help="tracemalloc peak budget in KiB (4 MiB)")
    trial_p.add_argument(
        "--parity-modes",
        default="all",
        help="Comma-separated parity modes, or 'all' (five-way) / 'chunked' (no single-item mode)",
    )

    serve_p = sub.add_parser("serve", help="Start the ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--db", default=os.environ.get("WELDER_DB_PATH", "/data/welder_academy.db"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        report = BoothBenchRunner().run_linear_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command in {"fault-replay", "fuzz"}:
        report = BoothBenchRunner().run_fault_replay()
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command == "trial":
        payload = run_trial_command(args)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["all_passed"] else 1

    if args.command == "serve":
        db_path = resolve_serve_db_path(args.db)
        server = create_http_server(host=args.host, port=args.port, db_path=db_path)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.coordinator.close()
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
