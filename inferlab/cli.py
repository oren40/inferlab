"""inferlab command line interface.

    inferlab bench       -- measure throughput/latency/VRAM of a running server
    inferlab quality     -- measure what a quantization config cost in quality
    inferlab report      -- regenerate docs/RESULTS.md from results/*.json
    inferlab compare     -- compare baseline/candidate results without gating
    inferlab gate        -- enforce a deployment qualification policy
    inferlab ci          -- gate a PR: sticky comment, exit code, registry row
    inferlab self-test   -- validate the whole pipeline against a synthetic server
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inferlab",
        description="Reproducible LLM inference benchmarking & optimization lab.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    from . import ci as _ci
    from . import gate as _gate
    from . import harness as _bench
    from . import quality as _quality
    from . import report as _report
    from . import testing as _testing

    sub.add_parser("bench", help="benchmark a running OpenAI-compatible server")
    sub.add_parser("quality", help="measure the quality cost of a config")
    sub.add_parser("report", help="regenerate docs/RESULTS.md from results/*.json")
    sub.add_parser("compare", help="compare two result sets without gating")
    sub.add_parser("gate", help="enforce a deployment qualification policy")
    sub.add_parser("ci", help="gate a PR: sticky comment, exit code, registry row")
    sub.add_parser(
        "self-test",
        help="validate the pipeline against a synthetic server (no GPU needed)",
    )

    return parser, _bench, _quality, _report, _gate, _testing, _ci


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser, bench, quality, report, gate, testing, ci = build_parser()

    # Parse only the first token to pick a subcommand, then hand the rest to the module's
    # own parser. This keeps each subcommand's --help self-contained.
    if not argv:
        parser.print_help()
        return 2

    command, rest = argv[0], argv[1:]
    if command in ("-h", "--help"):
        parser.print_help()
        return 0

    if command == "bench":
        return bench.main(rest)
    if command == "quality":
        return quality.main(rest)
    if command == "report":
        return report.main(rest)
    if command in ("compare", "gate"):
        return gate.main(rest, command=command)
    if command == "ci":
        return ci.main(rest)
    if command == "self-test":
        return testing.self_test_main(rest)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
