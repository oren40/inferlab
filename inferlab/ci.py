"""PR gate on top of `inferlab gate`: one-line verdict, sticky comment, registry row.

`inferlab ci` does not run servers or invent numbers. It consumes the same
`inferlab.bench/1` and `inferlab.quality/1` artifacts as `inferlab gate`, applies an
explicit policy, and turns the decision into three CI-shaped outputs:

- a process exit code (0 pass, 1 policy failure, 2 bad input)
- a Markdown PR comment with a sticky marker; missing or incomparable values render as n/a
- optionally, one append-only JSON line in a registry

The registry is where model x engine x quant x GPU x workload observations accrue.
Synthetic pipeline data is never appended to it.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__, gate

COMMENT_MARKER = "<!-- inferlab-ci:sticky -->"
REGISTRY_SCHEMA = "inferlab.ci-run/1"
_MD_SPECIALS = "\\`*_[]|"


# --------------------------------------------------------------------------------------
# quality deltas that are safe to summarize
# --------------------------------------------------------------------------------------


def _count(block: dict[str, Any], name: str) -> int | None:
    value = block.get(name)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _accuracy_metrics(
    baseline_quality: dict[str, Any] | None,
    candidate_quality: dict[str, Any] | None,
) -> dict[str, Any]:
    base = (baseline_quality or {}).get("accuracy") or {}
    cand = (candidate_quality or {}).get("accuracy") or {}
    base_value = base.get("accuracy") if gate._is_number(base.get("accuracy")) else None
    cand_value = cand.get("accuracy") if gate._is_number(cand.get("accuracy")) else None
    out: dict[str, Any] = {
        "baseline": base_value,
        "candidate": cand_value,
        "baseline_correct": _count(base, "correct"),
        "baseline_total": _count(base, "total"),
        "candidate_correct": _count(cand, "correct"),
        "candidate_total": _count(cand, "total"),
        "comparable": False,
        "reason": "",
        "delta_pp": None,
    }
    if baseline_quality is None or candidate_quality is None or base_value is None or cand_value is None:
        out["reason"] = "needs accuracy artifacts on both sides"
        return out
    base_hash = gate._evaluation_hash(baseline_quality, "tasks")
    cand_hash = gate._evaluation_hash(candidate_quality, "tasks")
    base_complete, _ = gate._accuracy_completeness(baseline_quality)
    cand_complete, _ = gate._accuracy_completeness(candidate_quality)
    if not (gate._valid_sha256(base_hash) and gate._valid_sha256(cand_hash)):
        out["reason"] = "task-set fingerprint missing"
    elif base_hash != cand_hash:
        out["reason"] = "task sets differ"
    elif not (base_complete and cand_complete):
        out["reason"] = "scoring incomplete"
    else:
        out["comparable"] = True
        out["reason"] = "matched task set; complete scoring"
        out["delta_pp"] = (float(cand_value) - float(base_value)) * 100.0
    return out


def _perplexity_metrics(
    baseline_quality: dict[str, Any] | None,
    candidate_quality: dict[str, Any] | None,
) -> dict[str, Any]:
    base = (baseline_quality or {}).get("perplexity") or {}
    cand = (candidate_quality or {}).get("perplexity") or {}
    base_value = base.get("perplexity") if gate._is_number(base.get("perplexity")) else None
    cand_value = cand.get("perplexity") if gate._is_number(cand.get("perplexity")) else None
    out: dict[str, Any] = {
        "baseline": base_value,
        "candidate": cand_value,
        "comparable": False,
        "reason": "",
        "delta": None,
    }
    if baseline_quality is None or candidate_quality is None or base_value is None or cand_value is None:
        out["reason"] = "needs perplexity artifacts on both sides"
        return out
    base_hash = gate._evaluation_hash(baseline_quality, "perplexity")
    cand_hash = gate._evaluation_hash(candidate_quality, "perplexity")
    base_ev = (baseline_quality.get("evaluation") or {}).get("perplexity") or {}
    cand_ev = (candidate_quality.get("evaluation") or {}).get("perplexity") or {}
    base_window = base_ev.get("window_chars")
    cand_window = cand_ev.get("window_chars")
    base_complete = base.get("complete") is True
    cand_complete = cand.get("complete") is True
    if not (gate._valid_sha256(base_hash) and gate._valid_sha256(cand_hash)):
        out["reason"] = "corpus fingerprint missing"
    elif base_hash != cand_hash:
        out["reason"] = "corpus differs"
    elif not (
        gate._positive_int(base_window)
        and gate._positive_int(cand_window)
        and base_window == cand_window
    ):
        out["reason"] = "window sizes missing or different"
    elif not (base_complete and cand_complete):
        out["reason"] = "scoring incomplete"
    else:
        out["comparable"] = True
        out["reason"] = "matched corpus and window; complete scoring"
        out["delta"] = float(cand_value) - float(base_value)
    return out


def quality_metrics(
    baseline_quality: dict[str, Any] | None,
    candidate_quality: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Return quality values plus deltas only where matching evidence makes them comparable."""
    return {
        "accuracy": _accuracy_metrics(baseline_quality, candidate_quality),
        "perplexity": _perplexity_metrics(baseline_quality, candidate_quality),
    }


# --------------------------------------------------------------------------------------
# headline metrics
# --------------------------------------------------------------------------------------


def _pick_comparison(
    comparisons: Sequence[dict[str, Any]], wanted: str | None
) -> dict[str, Any] | None:
    if wanted:
        workload, separator, concurrency_text = wanted.rpartition("@")
        if (
            not separator
            or not workload
            or not concurrency_text.isdigit()
            or int(concurrency_text) <= 0
        ):
            raise gate.GateInputError(
                "--headline must be WORKLOAD@CONCURRENCY with a positive concurrency, "
                f"got {wanted!r}"
            )
        concurrency = int(concurrency_text)
        for comparison in comparisons:
            if comparison["workload"] == workload and comparison["concurrency"] == concurrency:
                return comparison
        raise gate.GateInputError(f"headline row {wanted!r} is not present in the comparison")
    for comparison in comparisons:
        if comparison.get("baseline") and comparison.get("candidate"):
            return comparison
    return comparisons[0] if comparisons else None


def _peak_vram_gib(bench: dict[str, Any]) -> float | None:
    vram = bench.get("vram") or {}
    peak_mb = vram.get("peak_mb")
    if gate._positive_int(vram.get("samples")) and gate._is_number(peak_mb) and peak_mb > 0:
        return float(peak_mb) / 1024.0
    return None


def cost_per_million_output_tokens(
    hourly_usd: float | None, decode_tps: float | None
) -> float | None:
    """Arithmetic only: price per hour / (measured decode tok/s * 3600) * 1e6."""
    if not gate._is_number(hourly_usd) or not gate._is_number(decode_tps):
        return None
    if float(hourly_usd) <= 0 or float(decode_tps) <= 0:
        return None
    return float(hourly_usd) / (float(decode_tps) * 3600.0) * 1_000_000.0


def headline_metrics(
    result: dict[str, Any],
    quality: dict[str, dict[str, Any]],
    *,
    candidate_bench: dict[str, Any],
    headline: str | None = None,
    gpu_hourly_usd: float | None = None,
    baseline_hourly_usd: float | None = None,
) -> dict[str, Any]:
    comparison = _pick_comparison(result.get("comparisons") or [], headline)
    base_row = (comparison or {}).get("baseline") or {}
    cand_row = (comparison or {}).get("candidate") or {}
    decode_delta = ((comparison or {}).get("delta_pct") or {}).get("decode_p50_tps")

    base_cost = cost_per_million_output_tokens(
        baseline_hourly_usd, base_row.get("decode_p50_tps")
    )
    cand_cost = cost_per_million_output_tokens(gpu_hourly_usd, cand_row.get("decode_p50_tps"))
    cost_delta = None
    if base_cost is not None and cand_cost is not None and base_cost > 0:
        cost_delta = (cand_cost - base_cost) / base_cost * 100.0

    return {
        "row": (
            f"{comparison['workload']}@{comparison['concurrency']}" if comparison else None
        ),
        "ppl_delta": quality["perplexity"]["delta"],
        "accuracy_delta_pp": quality["accuracy"]["delta_pp"],
        "decode_delta_pct": float(decode_delta) if gate._is_number(decode_delta) else None,
        "peak_vram_gib": _peak_vram_gib(candidate_bench),
        "gpu_hourly_usd": gpu_hourly_usd,
        "baseline_hourly_usd": baseline_hourly_usd,
        "baseline_usd_per_1m_output": base_cost,
        "candidate_usd_per_1m_output": cand_cost,
        "cost_delta_pct": cost_delta,
    }


def _signed(value: Any, digits: int, suffix: str = "") -> str:
    if not gate._is_number(value):
        return "n/a"
    number = float(value)
    if abs(number) < 0.5 * 10 ** (-digits):
        return f"±{0.0:.{digits}f}{suffix}"
    return f"{number:+.{digits}f}{suffix}"


def format_headline(metrics: dict[str, Any]) -> str:
    row = _one_line(metrics.get("row") or "n/a")
    ppl = _signed(metrics.get("ppl_delta"), 3)
    accuracy = _signed(metrics.get("accuracy_delta_pp"), 1, " pp")
    decode = _signed(metrics.get("decode_delta_pct"), 1, "%")
    cost = _signed(metrics.get("cost_delta_pct"), 1, "%")
    vram = metrics.get("peak_vram_gib")
    vram_text = f"{float(vram):.1f} GiB" if gate._is_number(vram) else "n/a"
    return (
        f"PPL {ppl} · accuracy {accuracy} · {row} decode {decode} · "
        f"$/1M out {cost} · peak VRAM {vram_text}"
    )


# --------------------------------------------------------------------------------------
# Markdown rendering
# --------------------------------------------------------------------------------------


def _one_line(value: Any) -> str:
    text = " ".join(str(value).replace("\r", " ").replace("\n", " ").split())
    return text.replace(COMMENT_MARKER, "inferlab-ci (marker removed)")


def _md_text(value: Any) -> str:
    text = html.escape(_one_line(value), quote=False)
    for char in _MD_SPECIALS:
        text = text.replace(char, "\\" + char)
    return text


def _code(value: Any, *, table: bool = False) -> str:
    text = _one_line(value).replace("`", "'") or "n/a"
    if table:
        text = text.replace("|", "\\|")
    return f"`{text}`"


def _fmt(value: Any, digits: int) -> str:
    if not gate._is_number(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _count_cell(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return str(value)
    return "n/a"


def _pair_text(base: Any, candidate: Any, digits: int) -> str:
    if not gate._is_number(base) or not gate._is_number(candidate):
        return "n/a"
    return f"{float(base):.{digits}f} → {float(candidate):.{digits}f}"


def _check_actual(check: dict[str, Any]) -> str:
    actual = check.get("actual")
    if actual is None:
        return "n/a"
    if isinstance(actual, bool):
        return str(actual).lower()
    if gate._is_number(actual):
        unit = str(check.get("unit") or "").strip()
        text = f"{float(actual):.4g}"
        return f"{text} {unit}".strip()
    return _md_text(actual)


def _requirement(check: dict[str, Any]) -> str:
    threshold = check.get("threshold")
    operator = str(check.get("operator") or "").strip()
    unit = str(check.get("unit") or "").strip()
    if gate._is_number(threshold):
        return f"{operator} {float(threshold):.4g} {unit}".strip()
    return f"{operator} {_md_text(threshold)} {unit}".strip()


def _accuracy_cell(quality: dict[str, Any], side: str) -> str:
    value = quality.get(side)
    if not gate._is_number(value):
        return "n/a"
    text = f"{float(value) * 100.0:.1f}%"
    correct = quality.get(f"{side}_correct")
    total = quality.get(f"{side}_total")
    if isinstance(correct, int) and isinstance(total, int) and total > 0:
        text += f" ({correct}/{total})"
    return text


def _comparability_cell(metrics: dict[str, Any]) -> str:
    if metrics.get("comparable"):
        return "yes"
    return _md_text(f"no — {metrics.get('reason') or 'incomparable'}")


def render_comment(
    result: dict[str, Any],
    metrics: dict[str, Any],
    quality: dict[str, dict[str, Any]],
    *,
    title: str = "inferlab CI",
) -> str:
    """Render the sticky PR comment. Missing or incomparable evidence is shown as n/a."""
    status = result["status"]
    summary = result["summary"]
    lines = [
        COMMENT_MARKER,
        f"## {_md_text(title)}: **{status}** — {summary['passed']}/{summary['total']} checks passed",
        "",
        _code(format_headline(metrics)),
    ]
    if result.get("synthetic"):
        lines += [
            "",
            (
                "> **Synthetic pipeline data.** This comment validates the pipeline only; it is "
                "not a hardware measurement and not a deployment approval."
            ),
        ]

    baseline = result["baseline"]
    candidate = result["candidate"]
    lines += [
        "",
        (
            f"**Baseline:** {_md_text(baseline.get('backend'))} · engine "
            f"{_md_text(baseline.get('engine'))} · model {_md_text(baseline.get('model'))}"
        ),
        (
            f"**Candidate:** {_md_text(candidate.get('backend'))} · engine "
            f"{_md_text(candidate.get('engine'))} · model {_md_text(candidate.get('model'))}"
        ),
        "",
        "### Performance",
        "",
        "| Workload | Conc. | Decode tok/s | Δ | TTFT p95 ms | Δ | E2E tok/s | Δ | Failed | Truncated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for comparison in result.get("comparisons") or []:
        base = comparison.get("baseline") or {}
        cand = comparison.get("candidate") or {}
        delta = comparison.get("delta_pct") or {}
        lines.append(
            "| {workload} | {concurrency} | {decode} | {decode_delta} | {ttft} | {ttft_delta} "
            "| {e2e} | {e2e_delta} | {failed} | {truncated} |".format(
                workload=_code(comparison.get("workload"), table=True),
                concurrency=_count_cell(comparison.get("concurrency")),
                decode=_pair_text(
                    base.get("decode_p50_tps"), cand.get("decode_p50_tps"), 1
                ),
                decode_delta=_signed(delta.get("decode_p50_tps"), 1, "%"),
                ttft=_pair_text(base.get("ttft_p95_ms"), cand.get("ttft_p95_ms"), 1),
                ttft_delta=_signed(delta.get("ttft_p95_ms"), 1, "%"),
                e2e=_pair_text(base.get("e2e_p50_tps"), cand.get("e2e_p50_tps"), 1),
                e2e_delta=_signed(delta.get("e2e_p50_tps"), 1, "%"),
                failed=_count_cell(cand.get("failed")),
                truncated=_count_cell(cand.get("truncated")),
            )
        )
    lines += [
        "",
        (
            "_Decode and E2E are medians over successful runs; TTFT is p95. Δ is "
            "(candidate − baseline) / baseline._"
        ),
    ]

    accuracy = quality["accuracy"]
    perplexity = quality["perplexity"]
    ppl_change = _signed(perplexity["delta"], 4) if perplexity["comparable"] else "n/a"
    acc_change = _signed(accuracy["delta_pp"], 1, " pp") if accuracy["comparable"] else "n/a"
    lines += [
        "",
        "### Quality",
        "",
        "| Metric | Baseline | Candidate | Change (cand − base) | Comparable |",
        "|---|---:|---:|---:|---|",
        (
            f"| Perplexity | {_fmt(perplexity['baseline'], 4)} | "
            f"{_fmt(perplexity['candidate'], 4)} | {ppl_change} | "
            f"{_comparability_cell(perplexity)} |"
        ),
        (
            f"| Accuracy | {_accuracy_cell(accuracy, 'baseline')} | "
            f"{_accuracy_cell(accuracy, 'candidate')} | {acc_change} | "
            f"{_comparability_cell(accuracy)} |"
        ),
        "",
        (
            "_Perplexity change is candidate − baseline (lower is better); accuracy change is in "
            "percentage points (higher is better). Deltas are shown only when both sides are "
            "complete and share the same corpus/task-set fingerprint._"
        ),
    ]

    failed_checks = [check for check in result.get("checks") or [] if not check["passed"]]
    if failed_checks:
        lines += [
            "",
            f"### Failed checks ({len(failed_checks)})",
            "",
            "| Check | Scope | Actual | Requirement | Detail |",
            "|---|---|---|---|---|",
        ]
        for check in failed_checks:
            lines.append(
                f"| {_code(check['id'], table=True)} | {_code(check['scope'], table=True)} "
                f"| {_check_actual(check)} | {_requirement(check)} "
                f"| {_md_text(check.get('message') or '')} |"
            )
    else:
        lines += ["", f"All {summary['total']} checks passed."]

    lines += [
        "",
        (
            f"<details><summary>All checks ({summary['passed']}/{summary['total']} passed)"
            "</summary>"
        ),
        "",
        "| Status | Check | Scope | Actual | Requirement |",
        "|---|---|---|---|---|",
    ]
    for check in result.get("checks") or []:
        flag = "PASS" if check["passed"] else "FAIL"
        lines.append(
            f"| {flag} | {_code(check['id'], table=True)} | {_code(check['scope'], table=True)} "
            f"| {_check_actual(check)} | {_requirement(check)} |"
        )
    lines += ["", "</details>"]

    evidence = result.get("evidence") or {}
    if evidence:
        lines += ["", "### Evidence", "", "| Role | Path | SHA-256 |", "|---|---|---|"]
        for role, item in evidence.items():
            lines.append(
                f"| {_md_text(role)} | {_code(item.get('path'), table=True)} "
                f"| {_code(item.get('sha256'), table=True)} |"
            )

    lines += [
        "",
        "---",
        (
            f"<sub>inferlab ci {_md_text(__version__)} · "
            f"{_md_text(result.get('created_at', ''))} · "
            "PASS/FAIL applies only to the supplied evidence and policy; missing required "
            "evidence fails the gate.</sub>"
        ),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------


def build_registry_row(
    result: dict[str, Any],
    metrics: dict[str, Any],
    quality: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    evidence = result.get("evidence") or {}
    baseline = {
        **result["baseline"],
        "sha256": (evidence.get("baseline") or {}).get("sha256"),
    }
    candidate = {
        **result["candidate"],
        "sha256": (evidence.get("candidate") or {}).get("sha256"),
    }
    failed_ids = [check["id"] for check in result.get("checks") or [] if not check["passed"]]
    return {
        "schema": REGISTRY_SCHEMA,
        "created_at": result.get("created_at"),
        "inferlab_version": __version__,
        "status": result["status"],
        "synthetic": bool(result.get("synthetic")),
        "headline": format_headline(metrics),
        "row": metrics["row"],
        "baseline": baseline,
        "candidate": candidate,
        "metrics": {
            "ppl_delta": metrics["ppl_delta"],
            "accuracy_delta_pp": metrics["accuracy_delta_pp"],
            "decode_delta_pct": metrics["decode_delta_pct"],
            "cost_delta_pct": metrics["cost_delta_pct"],
            "peak_vram_gib": metrics["peak_vram_gib"],
        },
        "cost": {
            "gpu_hourly_usd": metrics["gpu_hourly_usd"],
            "baseline_hourly_usd": metrics["baseline_hourly_usd"],
            "baseline_usd_per_1m_output": metrics["baseline_usd_per_1m_output"],
            "candidate_usd_per_1m_output": metrics["candidate_usd_per_1m_output"],
            "delta_pct": metrics["cost_delta_pct"],
        },
        "quality": quality,
        "performance": result.get("comparisons") or [],
        "policy": result.get("policy"),
        "checks": {
            "total": result["summary"]["total"],
            "passed": result["summary"]["passed"],
            "failed": result["summary"]["failed"],
            "failed_ids": failed_ids,
        },
        "evidence": evidence,
    }


def append_registry_row(path: str | Path, row: dict[str, Any]) -> Path:
    """Append one JSON line. Never rewrites earlier rows."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return target


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inferlab ci",
        description=(
            "Qualify a candidate inference config against a baseline, emit a sticky PR "
            "comment and optionally append one row to a run registry."
        ),
    )
    parser.add_argument("--baseline", required=True, help="baseline inferlab.bench/1 JSON")
    parser.add_argument("--candidate", required=True, help="candidate inferlab.bench/1 JSON")
    parser.add_argument("--baseline-quality", default=None, help="baseline inferlab.quality/1 JSON")
    parser.add_argument("--candidate-quality", default=None, help="candidate inferlab.quality/1 JSON")
    parser.add_argument("--policy", required=True, help="qualification policy YAML (required)")
    parser.add_argument(
        "--headline",
        default=None,
        metavar="WORKLOAD@CONC",
        help="row used for the one-line summary (default: first row measured on both sides)",
    )
    parser.add_argument(
        "--gpu-hourly-usd",
        type=float,
        default=None,
        help="candidate GPU price in USD/hour; enables $/1M output token arithmetic",
    )
    parser.add_argument(
        "--baseline-hourly-usd",
        type=float,
        default=None,
        help="baseline GPU price in USD/hour (default: same as --gpu-hourly-usd)",
    )
    parser.add_argument(
        "--json", dest="json_out", default=None, help="write decision JSON with input hashes"
    )
    parser.add_argument(
        "--comment-out", default=None, help="write the Markdown PR comment to this path"
    )
    parser.add_argument(
        "--registry",
        default=None,
        help="append one JSON line per PASS/FAIL run to this JSONL file (never synthetic)",
    )
    parser.add_argument("--title", default="inferlab CI", help="comment heading")
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="allow synthetic pipeline-test inputs; report remains loudly marked synthetic",
    )
    return parser


def _valid_price(value: float | None) -> bool:
    return value is None or (math.isfinite(value) and value > 0)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not _valid_price(args.gpu_hourly_usd):
        print("error: --gpu-hourly-usd must be a positive finite number", file=sys.stderr)
        return 2
    if args.baseline_hourly_usd is not None and args.gpu_hourly_usd is None:
        print("error: --baseline-hourly-usd requires --gpu-hourly-usd", file=sys.stderr)
        return 2
    if not _valid_price(args.baseline_hourly_usd):
        print("error: --baseline-hourly-usd must be a positive finite number", file=sys.stderr)
        return 2
    baseline_hourly_usd = (
        args.baseline_hourly_usd if args.baseline_hourly_usd is not None else args.gpu_hourly_usd
    )

    try:
        baseline, baseline_evidence = gate._load_json(args.baseline, "inferlab.bench/1")
        candidate, candidate_evidence = gate._load_json(args.candidate, "inferlab.bench/1")
        baseline_quality = baseline_quality_evidence = None
        candidate_quality = candidate_quality_evidence = None
        if args.baseline_quality:
            baseline_quality, baseline_quality_evidence = gate._load_json(
                args.baseline_quality, "inferlab.quality/1"
            )
        if args.candidate_quality:
            candidate_quality, candidate_quality_evidence = gate._load_json(
                args.candidate_quality, "inferlab.quality/1"
            )
        policy, policy_evidence = gate.load_policy(args.policy)

        result = gate.compare_results(
            baseline,
            candidate,
            baseline_quality=baseline_quality,
            candidate_quality=candidate_quality,
            policy=policy,
            allow_synthetic=args.allow_synthetic,
            mode="gate",
        )
        evidence: dict[str, dict[str, str]] = {
            "baseline": baseline_evidence,
            "candidate": candidate_evidence,
        }
        if baseline_quality_evidence is not None:
            evidence["baseline_quality"] = baseline_quality_evidence
        if candidate_quality_evidence is not None:
            evidence["candidate_quality"] = candidate_quality_evidence
        evidence["policy"] = policy_evidence
        result["evidence"] = evidence

        quality = quality_metrics(baseline_quality, candidate_quality)
        metrics = headline_metrics(
            result,
            quality,
            candidate_bench=candidate,
            headline=args.headline,
            gpu_hourly_usd=args.gpu_hourly_usd,
            baseline_hourly_usd=baseline_hourly_usd,
        )
        comment = render_comment(result, metrics, quality, title=args.title)
    except (gate.GateInputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        print(f"error: malformed input evidence: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    try:
        if args.json_out:
            out = Path(args.json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if args.comment_out:
            out = Path(args.comment_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(comment, encoding="utf-8")
        registry_written: Path | None = None
        if args.registry:
            if result["synthetic"]:
                print(
                    "note: synthetic pipeline data was not appended to the registry",
                    file=sys.stderr,
                )
            else:
                registry_written = append_registry_row(
                    args.registry, build_registry_row(result, metrics, quality)
                )
    except OSError as exc:
        print(f"error: cannot write output: {exc}", file=sys.stderr)
        return 2

    print(
        f"inferlab CI: {result['status']} "
        f"({result['summary']['passed']}/{result['summary']['total']} checks passed)"
    )
    print(format_headline(metrics))
    for check in result["checks"]:
        if not check["passed"]:
            detail = f" — {_one_line(check['message'])}" if check.get("message") else ""
            print(
                f"  [FAIL] {check['id']}: {_check_actual(check)} vs "
                f"{_requirement(check)}{detail}"
            )
    if args.json_out:
        print(f"Decision JSON: {args.json_out}")
    if args.comment_out:
        print(f"PR comment   : {args.comment_out}")
    if registry_written is not None:
        print(f"Registry     : {registry_written} (+1 row)")
    return 1 if result["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
