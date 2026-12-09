"""Command-line entrypoint for demo, linear bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

from welder_bay_match.academy_policy_wal import FrozenBatchError, PolicyRuleSnapshot
from welder_bay_match.booth_bench_suite import BoothBenchRunner
from welder_bay_match.exam_audit_diff import WelderBayMatchCoordinator
from welder_bay_match.exam_slot_intake import WindowPolicy
from welder_bay_match.http_api import create_http_server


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

    if args.command == "serve":
        server = create_http_server(host=args.host, port=args.port, db_path=args.db)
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
