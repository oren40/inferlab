"""Compare two inference results and enforce a deployment qualification policy.

The gate deliberately fails closed: a required metric that is missing is a failed check,
not a check that quietly disappears. Synthetic results are rejected unless the caller
explicitly opts into a pipeline test, and every CLI artifact carries input-file hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .report import _aggregate, is_synthetic

POLICY_SCHEMA = "inferlab.policy/1"
GATE_SCHEMA = "inferlab.gate/1"

PERFORMANCE_RULES = {
    "max_ttft_p50_ms",
    "max_ttft_p95_ms",
    "min_decode_p50_tps",
    "min_e2e_p50_tps",
    "max_ttft_p95_regression_pct",
    "max_decode_p50_regression_pct",
    "max_e2e_p50_regression_pct",
    "max_failed_requests",
    "max_truncated_requests",
}
QUALITY_RULES = {
    "min_accuracy",
    "max_accuracy_drop",
    "max_mean_nll_delta",
    "max_perplexity_delta",
}
RESOURCE_RULES = {"max_peak_vram_gib"}
COUNT_RULES = {"max_failed_requests", "max_truncated_requests"}
REGRESSION_RULES = {
    "max_ttft_p95_regression_pct",
    "max_decode_p50_regression_pct",
    "max_e2e_p50_regression_pct",
}


class GateInputError(ValueError):
    """Invalid, incompatible, or untrustworthy input evidence."""


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _load_json(path: str, expected_schema: str) -> tuple[dict[str, Any], dict[str, str]]:
    source = Path(path)
    try:
        raw = source.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise GateInputError(f"cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != expected_schema:
        schema = data.get("schema") if isinstance(data, dict) else type(data).__name__
        raise GateInputError(f"{path} has schema {schema!r}; expected {expected_schema!r}")
    return data, {"path": str(source), "sha256": _sha256(raw)}


def load_policy(path: str) -> tuple[dict[str, Any], dict[str, str]]:
    source = Path(path)
    try:
        raw = source.read_bytes()
        data = yaml.safe_load(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise GateInputError(f"cannot read policy {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise GateInputError(f"policy {path} must contain a YAML mapping")
    validate_policy(data)
    return data, {"path": str(source), "sha256": _sha256(raw)}


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_policy(policy: dict[str, Any]) -> None:
    """Reject unknown keys and invalid limits so a typo cannot disable a gate."""
    if policy.get("schema") != POLICY_SCHEMA:
        raise GateInputError(f"policy schema must be {POLICY_SCHEMA!r}")
    unknown_sections = set(policy) - {"schema", "performance", "quality", "resources"}
    if unknown_sections:
        raise GateInputError(f"unknown policy section(s): {', '.join(sorted(unknown_sections))}")

    allowed = {
        "performance": PERFORMANCE_RULES,
        "quality": QUALITY_RULES,
        "resources": RESOURCE_RULES,
    }
    rule_count = 0
    for section, allowed_rules in allowed.items():
        rules = policy.get(section, {})
        if not isinstance(rules, dict):
            raise GateInputError(f"policy section {section!r} must be a mapping")
        unknown = set(rules) - allowed_rules
        if unknown:
            raise GateInputError(
                f"unknown {section} rule(s): {', '.join(sorted(unknown))}; "
                f"allowed: {', '.join(sorted(allowed_rules))}"
            )
        for name, value in rules.items():
            rule_count += 1
            if not _is_number(value):
                raise GateInputError(f"{section}.{name} must be a finite number")
            if name in COUNT_RULES and (not isinstance(value, int) or value < 0):
                raise GateInputError(f"{section}.{name} must be a non-negative integer")
            elif name not in COUNT_RULES and value < 0:
                raise GateInputError(f"{section}.{name} must be non-negative")
            if name in {"min_accuracy", "max_accuracy_drop"} and value > 1:
                raise GateInputError(f"{section}.{name} is a fraction and must be <= 1")
    if rule_count == 0:
        raise GateInputError("policy contains no rules")


def _non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdefABCDEF" for char in value)
    )


def _validate_benchmark(result: dict[str, Any], role: str) -> None:
    if not isinstance(result, dict) or result.get("schema") != "inferlab.bench/1":
        raise GateInputError(f"{role} input must use schema inferlab.bench/1")
    config = result.get("config")
    if not isinstance(config, dict):
        raise GateInputError(f"{role} benchmark config must be an object")
    for field in ("backend_label", "model"):
        if not _non_empty_string(config.get(field)):
            raise GateInputError(f"{role} benchmark config.{field} must be a non-empty string")
    if "temperature" not in config or not _is_number(config["temperature"]):
        raise GateInputError(f"{role} benchmark must record a finite temperature")
    if "max_tokens_override" not in config:
        raise GateInputError(f"{role} benchmark must record max_tokens_override (null is valid)")
    override = config["max_tokens_override"]
    if override is not None and not _positive_int(override):
        raise GateInputError(f"{role} max_tokens_override must be null or a positive integer")

    specs = config.get("workload_specs")
    if specs is not None:
        if not isinstance(specs, list):
            raise GateInputError(f"{role} workload_specs must be a list")
        names: set[str] = set()
        for spec in specs:
            if not isinstance(spec, dict) or not _non_empty_string(spec.get("name")):
                raise GateInputError(f"{role} contains an invalid workload spec")
            name = spec["name"]
            if name in names:
                raise GateInputError(f"{role} contains duplicate workload spec {name!r}")
            names.add(name)
            if not _valid_sha256(spec.get("sha256")) or not _positive_int(spec.get("max_tokens")):
                raise GateInputError(f"{role} workload spec {name!r} lacks valid hash/token cap")

    samples = result.get("samples")
    if not isinstance(samples, list):
        raise GateInputError(f"{role} benchmark must contain its raw samples list")
    for index, sample in enumerate(samples):
        location = f"{role} sample {index}"
        if not isinstance(sample, dict):
            raise GateInputError(f"{location} must be an object")
        if not _non_empty_string(sample.get("workload")):
            raise GateInputError(f"{location} has no valid workload name")
        if not _positive_int(sample.get("concurrency")):
            raise GateInputError(f"{location} has no valid positive concurrency")
        for field in ("prompt_tokens", "completion_tokens"):
            value = sample.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise GateInputError(f"{location}.{field} must be a non-negative integer")
        error = sample.get("error")
        if error is not None and not _non_empty_string(error):
            raise GateInputError(f"{location}.error must be null or a non-empty string")
        if error is not None and sample["completion_tokens"] > 0:
            raise GateInputError(f"{location} cannot be failed and contain completion tokens")
        finish_reason = sample.get("finish_reason")
        if finish_reason is not None and not _non_empty_string(finish_reason):
            raise GateInputError(f"{location}.finish_reason must be null or a string")
        if error is None and sample["completion_tokens"] > 0:
            for field in ("ttft_ms", "total_ms", "decode_tps", "e2e_tps"):
                value = sample.get(field)
                if not _is_number(value) or value < 0:
                    raise GateInputError(f"{location}.{field} must be finite and non-negative")
            if sample["total_ms"] <= 0 or sample["ttft_ms"] > sample["total_ms"]:
                raise GateInputError(f"{location} has inconsistent TTFT/total latency")
            if sample.get("token_source") not in {"usage", "chunk-count"}:
                raise GateInputError(f"{location} has an unknown token_source")
            expected_e2e = sample["completion_tokens"] / (sample["total_ms"] / 1000.0)
            decode_ms = max(sample["total_ms"] - sample["ttft_ms"], 0.001)
            expected_decode = sample["completion_tokens"] / (decode_ms / 1000.0)
            if not math.isclose(sample["e2e_tps"], expected_e2e, rel_tol=1e-6):
                raise GateInputError(f"{location}.e2e_tps disagrees with latency/token counts")
            if not math.isclose(sample["decode_tps"], expected_decode, rel_tol=1e-6):
                raise GateInputError(f"{location}.decode_tps disagrees with latency/token counts")

    vram = result.get("vram", {})
    if not isinstance(vram, dict):
        raise GateInputError(f"{role} vram must be an object")
    peak = vram.get("peak_mb")
    if peak is not None and (not _is_number(peak) or peak < 0):
        raise GateInputError(f"{role} vram.peak_mb must be finite and non-negative")


def _performance_rows(result: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    """Flatten aggregates and retain failure/truncation evidence per workload row."""
    samples = result["samples"]
    aggregate_rows = _aggregate(result)
    specs = {
        spec["name"]: spec
        for spec in (result.get("config", {}).get("workload_specs") or [])
    }

    by_key = {
        (str(row["workload"]), int(row["concurrency"])): row for row in aggregate_rows
    }
    sample_groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for sample in samples:
        try:
            key = (str(sample["workload"]), int(sample["concurrency"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise GateInputError("benchmark contains a sample without valid workload/concurrency") from exc
        sample_groups.setdefault(key, []).append(sample)

    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for key in sorted(set(by_key) | set(sample_groups)):
        aggregate = by_key.get(key, {})
        group = sample_groups.get(key, [])
        successful = [
            s for s in group if s.get("error") is None and s["completion_tokens"] > 0
        ]
        failed = sum(
            1 for s in group if s.get("error") is not None or s["completion_tokens"] == 0
        )
        truncated = sum(1 for s in group if s.get("finish_reason") == "length")
        token_sources = sorted({str(s.get("token_source")) for s in successful if s.get("token_source")})

        def metric(
            name: str, statistic: str, source: dict[str, Any] = aggregate
        ) -> float | None:
            value = (source.get(name) or {}).get(statistic)
            return float(value) if _is_number(value) else None

        rows[key] = {
            "workload": key[0],
            "concurrency": key[1],
            "n": int(aggregate.get("n", len(successful))),
            "failed": failed if group else aggregate.get("failed"),
            "truncated": truncated if group else None,
            "token_sources": token_sources,
            "workload_sha256": (specs.get(key[0]) or {}).get("sha256"),
            "effective_max_tokens": (specs.get(key[0]) or {}).get("max_tokens"),
            "ttft_p50_ms": metric("ttft_ms", "median"),
            "ttft_p95_ms": metric("ttft_ms", "p95"),
            "decode_p50_tps": metric("decode_tps", "median"),
            "e2e_p50_tps": metric("e2e_tps", "median"),
        }
    return rows


def _metadata(result: dict[str, Any]) -> dict[str, Any]:
    config = result.get("config") or {}
    return {
        "backend": config.get("backend_label", "?"),
        "model": config.get("model", "?"),
        "engine": config.get("engine", "unknown"),
        "harness_commit": result.get("harness_commit"),
        "temperature": config.get("temperature"),
        "max_tokens_override": config.get("max_tokens_override"),
    }


def _quality_metadata(result: dict[str, Any] | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "backend": result.get("backend", "?"),
        "model": result.get("model", "?"),
        "evaluation": result.get("evaluation") or {},
    }


def _pct_change(baseline: float | None, candidate: float | None) -> float | None:
    if baseline is None or candidate is None or baseline == 0:
        return None
    return (candidate - baseline) / baseline * 100.0


def _check(
    checks: list[dict[str, Any]],
    *,
    check_id: str,
    category: str,
    scope: str,
    metric: str,
    passed: bool,
    actual: Any,
    threshold: Any,
    operator: str,
    unit: str = "",
    message: str = "",
) -> None:
    checks.append(
        {
            "id": check_id,
            "category": category,
            "scope": scope,
            "metric": metric,
            "passed": bool(passed),
            "actual": actual,
            "threshold": threshold,
            "operator": operator,
            "unit": unit,
            "message": message,
        }
    )


def _rule_check(
    checks: list[dict[str, Any]],
    *,
    rule: str,
    category: str,
    scope: str,
    actual: float | None,
    threshold: float,
    operator: str,
    unit: str = "",
) -> None:
    passed = actual is not None
    if passed and operator == "<=":
        passed = actual <= threshold
    elif passed and operator == ">=":
        passed = actual >= threshold
    message = "" if passed else "required evidence is missing" if actual is None else "limit exceeded"
    _check(
        checks,
        check_id=f"{category}.{scope}.{rule}",
        category=category,
        scope=scope,
        metric=rule,
        passed=passed,
        actual=actual,
        threshold=threshold,
        operator=operator,
        unit=unit,
        message=message,
    )


def _validate_quality_result(quality: dict[str, Any], role: str) -> None:
    if quality.get("schema") != "inferlab.quality/1":
        raise GateInputError(f"{role} quality input must use schema inferlab.quality/1")
    for field in ("backend", "model"):
        if not _non_empty_string(quality.get(field)):
            raise GateInputError(f"{role} quality {field} must be a non-empty string")

    evaluation = quality.get("evaluation", {})
    if not isinstance(evaluation, dict):
        raise GateInputError(f"{role} quality evaluation must be an object")
    task_evaluation = evaluation.get("tasks")
    if task_evaluation is not None and (
        not isinstance(task_evaluation, dict)
        or not _valid_sha256(task_evaluation.get("sha256"))
        or not _positive_int(task_evaluation.get("count"))
    ):
        raise GateInputError(f"{role} task evaluation provenance is invalid")
    ppl_evaluation = evaluation.get("perplexity")
    if ppl_evaluation is not None and (
        not isinstance(ppl_evaluation, dict)
        or not _valid_sha256(ppl_evaluation.get("sha256"))
        or not _positive_int(ppl_evaluation.get("window_chars"))
    ):
        raise GateInputError(f"{role} perplexity evaluation provenance is invalid")

    accuracy = quality.get("accuracy")
    if accuracy is not None:
        if not isinstance(accuracy, dict):
            raise GateInputError(f"{role} accuracy must be an object")
        value = accuracy.get("accuracy")
        total = accuracy.get("total")
        correct = accuracy.get("correct")
        if not _is_number(value) or not 0 <= value <= 1:
            raise GateInputError(f"{role} accuracy.accuracy must be within [0, 1]")
        for name, count in (("total", total), ("correct", correct)):
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise GateInputError(f"{role} accuracy.{name} must be a non-negative integer")
        if correct > total:
            raise GateInputError(f"{role} accuracy.correct cannot exceed total")
        expected_value = correct / total if total else 0.0
        if not math.isclose(value, expected_value, rel_tol=0, abs_tol=1e-9):
            raise GateInputError(f"{role} accuracy does not agree with correct/total")
        expected = accuracy.get("expected")
        failed = accuracy.get("failed")
        for name, count in (("expected", expected), ("failed", failed)):
            if count is not None and (
                not isinstance(count, int) or isinstance(count, bool) or count < 0
            ):
                raise GateInputError(f"{role} accuracy.{name} must be a non-negative integer")
        if expected is not None and expected <= 0:
            raise GateInputError(f"{role} accuracy.expected must be positive")
        if expected is not None and failed is not None and (
            failed > expected or total + failed != expected
        ):
            raise GateInputError(f"{role} accuracy counts do not cover expected tasks")
        if (
            expected is not None
            and task_evaluation is not None
            and task_evaluation["count"] != expected
        ):
            raise GateInputError(f"{role} accuracy and task provenance counts differ")

    perplexity = quality.get("perplexity")
    if perplexity is not None:
        if not isinstance(perplexity, dict):
            raise GateInputError(f"{role} perplexity must be an object")
        mean_nll = perplexity.get("mean_nll")
        ppl = perplexity.get("perplexity")
        if not _is_number(mean_nll) or mean_nll < 0:
            raise GateInputError(f"{role} mean_nll must be finite and non-negative")
        if not _is_number(ppl) or ppl <= 0:
            raise GateInputError(f"{role} perplexity must be finite and positive")
        if not math.isclose(ppl, math.exp(min(mean_nll, 700.0)), rel_tol=1e-6):
            raise GateInputError(f"{role} perplexity does not agree with mean_nll")
        for field in ("windows", "tokens"):
            if not _positive_int(perplexity.get(field)):
                raise GateInputError(f"{role} perplexity.{field} must be a positive integer")
        if "complete" in perplexity and not isinstance(perplexity["complete"], bool):
            raise GateInputError(f"{role} perplexity.complete must be boolean")


def _validate_quality_binding(
    bench: dict[str, Any], quality: dict[str, Any] | None, role: str
) -> None:
    if quality is None:
        return
    _validate_quality_result(quality, role)
    config = bench.get("config") or {}
    if quality.get("backend") != config.get("backend_label"):
        raise GateInputError(
            f"{role} quality backend {quality.get('backend')!r} does not match "
            f"benchmark backend {config.get('backend_label')!r}"
        )
    if quality.get("model") != config.get("model"):
        raise GateInputError(
            f"{role} quality model {quality.get('model')!r} does not match "
            f"benchmark model {config.get('model')!r}"
        )


def _evaluation_hash(quality: dict[str, Any], kind: str) -> str | None:
    value = (quality.get("evaluation") or {}).get(kind) or {}
    digest = value.get("sha256")
    return str(digest) if digest else None


def _accuracy_completeness(quality: dict[str, Any]) -> tuple[bool, str]:
    accuracy = quality.get("accuracy") or {}
    expected = accuracy.get("expected")
    failed = accuracy.get("failed")
    total = accuracy.get("total")
    task_count = ((quality.get("evaluation") or {}).get("tasks") or {}).get("count")
    complete = (
        _positive_int(expected)
        and failed == 0
        and total == expected
        and task_count == expected
    )
    actual = (
        f"{total if total is not None else '?'} scored / "
        f"{expected if expected is not None else '?'} expected; "
        f"{failed if failed is not None else '?'} failed"
    )
    return complete, actual


def _perplexity_completeness(quality: dict[str, Any]) -> tuple[bool, str]:
    perplexity = quality.get("perplexity") or {}
    complete = perplexity.get("complete") is True
    return complete, "complete" if complete else "missing or partial scoring marker"


def compare_results(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    baseline_quality: dict[str, Any] | None = None,
    candidate_quality: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
    allow_synthetic: bool = False,
    mode: str = "gate",
) -> dict[str, Any]:
    """Build a JSON-serializable comparison and evaluate every configured rule."""
    if mode == "gate" and policy is None:
        raise GateInputError("gate mode requires an explicit policy")
    for role, result in (("baseline", baseline), ("candidate", candidate)):
        _validate_benchmark(result, role)
        if not allow_synthetic and is_synthetic(result):
            raise GateInputError(
                f"{role} input is synthetic; refusing to qualify it as hardware evidence"
            )
    for role, quality in (
        ("baseline", baseline_quality),
        ("candidate", candidate_quality),
    ):
        if quality is not None and not allow_synthetic and is_synthetic(quality):
            raise GateInputError(f"{role} quality input is synthetic")

    _validate_quality_binding(baseline, baseline_quality, "baseline")
    _validate_quality_binding(candidate, candidate_quality, "candidate")
    if policy is not None:
        validate_policy(policy)
    rules = policy or {}

    baseline_rows = _performance_rows(baseline)
    candidate_rows = _performance_rows(candidate)
    keys = sorted(set(baseline_rows) | set(candidate_rows))
    checks: list[dict[str, Any]] = []
    notes: list[str] = []
    synthetic = any(
        is_synthetic(r)
        for r in (baseline, candidate, baseline_quality, candidate_quality)
        if r is not None
    )
    if synthetic:
        notes.append("Synthetic pipeline data only; this is not hardware qualification evidence.")
    if policy is None:
        notes.append("No policy supplied: performance and quality values are informational only.")

    missing_candidate = sorted(set(baseline_rows) - set(candidate_rows))
    missing_baseline = sorted(set(candidate_rows) - set(baseline_rows))
    coverage_ok = bool(keys) and not missing_candidate and not missing_baseline
    coverage_parts = [f"{len(set(baseline_rows) & set(candidate_rows))} matched row(s)"]
    if missing_candidate:
        coverage_parts.append("missing candidate: " + ", ".join(f"{w}@{c}" for w, c in missing_candidate))
    if missing_baseline:
        coverage_parts.append("missing baseline: " + ", ".join(f"{w}@{c}" for w, c in missing_baseline))
    if not keys:
        coverage_parts.append("no workload rows found")
    _check(
        checks,
        check_id="evidence.workload_coverage",
        category="evidence",
        scope="all workloads",
        metric="workload_coverage",
        passed=coverage_ok,
        actual="; ".join(coverage_parts),
        threshold="identical non-empty coverage",
        operator="=",
        message="" if coverage_ok else "comparison coverage is incomplete",
    )

    baseline_meta = _metadata(baseline)
    candidate_meta = _metadata(candidate)
    setting_differences = [
        key
        for key in ("temperature", "max_tokens_override")
        if baseline_meta.get(key) != candidate_meta.get(key)
    ]
    _check(
        checks,
        check_id="evidence.sampling_settings",
        category="evidence",
        scope="run configuration",
        metric="sampling_settings",
        passed=not setting_differences,
        actual=", ".join(setting_differences) or "matched",
        threshold="matched temperature and max_tokens_override",
        operator="=",
        message="" if not setting_differences else "runs used different generation settings",
    )

    model_ok = baseline_meta.get("model") == candidate_meta.get("model")
    _check(
        checks,
        check_id="evidence.model",
        category="evidence",
        scope="run configuration",
        metric="model",
        passed=model_ok,
        actual=f"{baseline_meta.get('model')} -> {candidate_meta.get('model')}",
        threshold="identical served model",
        operator="=",
        message="" if model_ok else "baseline and candidate are different models",
    )

    comparisons: list[dict[str, Any]] = []
    performance = rules.get("performance", {})
    for workload, concurrency in keys:
        scope = f"{workload}@{concurrency}"
        base = baseline_rows.get((workload, concurrency))
        cand = candidate_rows.get((workload, concurrency))
        row: dict[str, Any] = {
            "workload": workload,
            "concurrency": concurrency,
            "baseline": base,
            "candidate": cand,
            "delta_pct": {},
        }
        for metric in ("ttft_p50_ms", "ttft_p95_ms", "decode_p50_tps", "e2e_p50_tps"):
            row["delta_pct"][metric] = _pct_change(
                base.get(metric) if base else None,
                cand.get(metric) if cand else None,
            )
        comparisons.append(row)

        if base is not None and cand is not None:
            base_workload_hash = base.get("workload_sha256")
            cand_workload_hash = cand.get("workload_sha256")
            workload_ok = (
                _valid_sha256(base_workload_hash) and base_workload_hash == cand_workload_hash
            )
            _check(
                checks,
                check_id=f"evidence.{scope}.workload_fingerprint",
                category="evidence",
                scope=scope,
                metric="workload_fingerprint",
                passed=workload_ok,
                actual=(
                    "matched" if workload_ok else "missing or different prompt/token-cap hashes"
                ),
                threshold="identical prompt and effective max_tokens SHA-256",
                operator="=",
                message="" if workload_ok else "same workload name does not prove same content",
            )
            base_sources = base.get("token_sources") or []
            cand_sources = cand.get("token_sources") or []
            sources_ok = len(base_sources) == 1 and base_sources == cand_sources
            _check(
                checks,
                check_id=f"evidence.{scope}.token_source",
                category="evidence",
                scope=scope,
                metric="token_source",
                passed=sources_ok,
                actual=f"{','.join(base_sources) or 'unknown'} -> {','.join(cand_sources) or 'unknown'}",
                threshold="one identical recorded token source per row",
                operator="=",
                message="" if sources_ok else "token counting methods are missing, mixed, or different",
            )

        absolute_rules = {
            "max_ttft_p50_ms": ("ttft_p50_ms", "<=", "ms"),
            "max_ttft_p95_ms": ("ttft_p95_ms", "<=", "ms"),
            "min_decode_p50_tps": ("decode_p50_tps", ">=", "tok/s"),
            "min_e2e_p50_tps": ("e2e_p50_tps", ">=", "tok/s"),
            "max_failed_requests": ("failed", "<=", "requests"),
            "max_truncated_requests": ("truncated", "<=", "requests"),
        }
        for rule, (metric, operator, unit) in absolute_rules.items():
            if rule in performance:
                actual = cand.get(metric) if cand else None
                _rule_check(
                    checks,
                    rule=rule,
                    category="performance",
                    scope=scope,
                    actual=actual if _is_number(actual) else None,
                    threshold=performance[rule],
                    operator=operator,
                    unit=unit,
                )

        for rule in sorted(REGRESSION_RULES & set(performance)):
            if rule == "max_ttft_p95_regression_pct":
                metric = "ttft_p95_ms"
                actual = _pct_change(base.get(metric) if base else None, cand.get(metric) if cand else None)
            else:
                metric = "decode_p50_tps" if "decode" in rule else "e2e_p50_tps"
                change = _pct_change(
                    base.get(metric) if base else None, cand.get(metric) if cand else None
                )
                actual = -change if change is not None else None
            _rule_check(
                checks,
                rule=rule,
                category="performance",
                scope=scope,
                actual=actual,
                threshold=performance[rule],
                operator="<=",
                unit="% regression",
            )

    resources = rules.get("resources", {})
    if "max_peak_vram_gib" in resources:
        vram = candidate.get("vram") or {}
        peak_mb = vram.get("peak_mb")
        has_samples = _positive_int(vram.get("samples"))
        peak_gib = (
            float(peak_mb) / 1024.0
            if has_samples and _is_number(peak_mb) and peak_mb > 0
            else None
        )
        _rule_check(
            checks,
            rule="max_peak_vram_gib",
            category="resources",
            scope="candidate",
            actual=peak_gib,
            threshold=resources["max_peak_vram_gib"],
            operator="<=",
            unit="GiB",
        )

    quality_rules = rules.get("quality", {})
    base_acc = (baseline_quality or {}).get("accuracy") or {}
    cand_acc = (candidate_quality or {}).get("accuracy") or {}
    base_ppl = (baseline_quality or {}).get("perplexity") or {}
    cand_ppl = (candidate_quality or {}).get("perplexity") or {}
    accuracy = {
        "baseline": base_acc.get("accuracy"),
        "candidate": cand_acc.get("accuracy"),
        "drop": (
            base_acc.get("accuracy") - cand_acc.get("accuracy")
            if _is_number(base_acc.get("accuracy")) and _is_number(cand_acc.get("accuracy"))
            else None
        ),
    }
    mean_nll = {
        "baseline": base_ppl.get("mean_nll"),
        "candidate": cand_ppl.get("mean_nll"),
        "delta": (
            cand_ppl.get("mean_nll") - base_ppl.get("mean_nll")
            if _is_number(base_ppl.get("mean_nll")) and _is_number(cand_ppl.get("mean_nll"))
            else None
        ),
    }
    perplexity = {
        "baseline": base_ppl.get("perplexity"),
        "candidate": cand_ppl.get("perplexity"),
        "delta": (
            cand_ppl.get("perplexity") - base_ppl.get("perplexity")
            if _is_number(base_ppl.get("perplexity")) and _is_number(cand_ppl.get("perplexity"))
            else None
        ),
    }

    accuracy_roles = []
    if "min_accuracy" in quality_rules:
        accuracy_roles.append(("candidate", candidate_quality))
    if "max_accuracy_drop" in quality_rules:
        accuracy_roles.extend(
            [("baseline", baseline_quality), ("candidate", candidate_quality)]
        )
    for role, quality in dict(accuracy_roles).items():
        if quality is None or quality.get("accuracy") is None:
            continue
        complete, actual = _accuracy_completeness(quality)
        _check(
            checks,
            check_id=f"quality.{role}.accuracy_completeness",
            category="quality",
            scope=role,
            metric="accuracy_completeness",
            passed=complete,
            actual=actual,
            threshold="every fingerprinted task scored; zero scoring failures",
            operator="=",
            message="" if complete else "partial accuracy cannot satisfy a quality gate",
        )

    if quality_rules.keys() & {"max_mean_nll_delta", "max_perplexity_delta"}:
        for role, quality in (
            ("baseline", baseline_quality),
            ("candidate", candidate_quality),
        ):
            if quality is None or quality.get("perplexity") is None:
                continue
            complete, actual = _perplexity_completeness(quality)
            _check(
                checks,
                check_id=f"quality.{role}.perplexity_completeness",
                category="quality",
                scope=role,
                metric="perplexity_completeness",
                passed=complete,
                actual=actual,
                threshold="every returned token in every window scored",
                operator="=",
                message="" if complete else "partial perplexity cannot satisfy a quality gate",
            )

    if "min_accuracy" in quality_rules:
        actual = cand_acc.get("accuracy")
        _rule_check(
            checks,
            rule="min_accuracy",
            category="quality",
            scope="candidate",
            actual=actual if _is_number(actual) else None,
            threshold=quality_rules["min_accuracy"],
            operator=">=",
            unit="fraction",
        )
    if "max_accuracy_drop" in quality_rules:
        if base_acc and cand_acc:
            base_hash = _evaluation_hash(baseline_quality or {}, "tasks")
            cand_hash = _evaluation_hash(candidate_quality or {}, "tasks")
            provenance_ok = _valid_sha256(base_hash) and base_hash == cand_hash
            _check(
                checks,
                check_id="quality.tasks.evaluation_match",
                category="quality",
                scope="accuracy",
                metric="evaluation_match",
                passed=provenance_ok,
                actual="matched" if provenance_ok else "missing or different task fingerprints",
                threshold="identical task-set SHA-256",
                operator="=",
                message="" if provenance_ok else "accuracy values may describe different task sets",
            )
        _rule_check(
            checks,
            rule="max_accuracy_drop",
            category="quality",
            scope="candidate vs baseline",
            actual=accuracy["drop"],
            threshold=quality_rules["max_accuracy_drop"],
            operator="<=",
            unit="fraction",
        )

    for rule, values, metric in (
        ("max_mean_nll_delta", mean_nll, "mean_nll"),
        ("max_perplexity_delta", perplexity, "perplexity"),
    ):
        if rule not in quality_rules:
            continue
        if base_ppl and cand_ppl:
            base_hash = _evaluation_hash(baseline_quality or {}, "perplexity")
            cand_hash = _evaluation_hash(candidate_quality or {}, "perplexity")
            base_window = ((baseline_quality or {}).get("evaluation") or {}).get("perplexity", {}).get("window_chars")
            cand_window = ((candidate_quality or {}).get("evaluation") or {}).get("perplexity", {}).get("window_chars")
            provenance_ok = (
                _valid_sha256(base_hash)
                and base_hash == cand_hash
                and _positive_int(base_window)
                and base_window == cand_window
            )
            _check(
                checks,
                check_id=f"quality.{metric}.evaluation_match",
                category="quality",
                scope=metric,
                metric="evaluation_match",
                passed=provenance_ok,
                actual="matched" if provenance_ok else "missing or different corpus/window provenance",
                threshold="identical corpus SHA-256 and window size",
                operator="=",
                message="" if provenance_ok else "perplexity values may describe different evaluations",
            )
        _rule_check(
            checks,
            rule=rule,
            category="quality",
            scope="candidate vs baseline",
            actual=values["delta"],
            threshold=quality_rules[rule],
            operator="<=",
            unit="nats/token" if metric == "mean_nll" else "perplexity",
        )

    failed = sum(1 for check in checks if not check["passed"])
    return {
        "schema": GATE_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(),
        "mode": mode,
        "status": "FAIL" if failed else "PASS",
        "synthetic": synthetic,
        "baseline": baseline_meta,
        "candidate": candidate_meta,
        "baseline_quality": _quality_metadata(baseline_quality),
        "candidate_quality": _quality_metadata(candidate_quality),
        "policy": policy,
        "comparisons": comparisons,
        "quality": {
            "accuracy": accuracy,
            "mean_nll": mean_nll,
            "perplexity": perplexity,
        },
        "checks": checks,
        "summary": {
            "total": len(checks),
            "passed": len(checks) - failed,
            "failed": failed,
        },
        "notes": notes,
        "evidence": {},
    }


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:+.1f}%"


def render_text(result: dict[str, Any]) -> str:
    lines = [
        f"Qualification: {result['status']}",
        f"Baseline : {result['baseline']['backend']} (model={result['baseline']['model']})",
        f"Candidate: {result['candidate']['backend']} (model={result['candidate']['model']})",
        (
            f"Checks   : {result['summary']['passed']} passed, "
            f"{result['summary']['failed']} failed, {result['summary']['total']} total"
        ),
    ]
    failures = [check for check in result["checks"] if not check["passed"]]
    if failures:
        lines.append("")
        for check in failures:
            detail = f" -- {check['message']}" if check.get("message") else ""
            lines.append(f"[FAIL] {check['id']}: {_fmt(check['actual'])} {check['unit']}{detail}")
    return "\n".join(lines)


def render_html(result: dict[str, Any], title: str = "LLM Deployment Qualification") -> str:
    """Render a standalone, escaped, print-friendly customer report with no external assets."""
    esc = html.escape
    status = result["status"]
    rows: list[str] = []
    for comparison in result["comparisons"]:
        base = comparison.get("baseline") or {}
        cand = comparison.get("candidate") or {}
        deltas = comparison.get("delta_pct") or {}
        rows.append(
            "<tr>"
            f"<td>{esc(str(comparison['workload']))}</td>"
            f"<td>{comparison['concurrency']}</td>"
            f"<td>{esc(_fmt(base.get('ttft_p95_ms')))}</td>"
            f"<td>{esc(_fmt(cand.get('ttft_p95_ms')))}</td>"
            f"<td>{esc(_pct(deltas.get('ttft_p95_ms')))}</td>"
            f"<td>{esc(_fmt(base.get('decode_p50_tps')))}</td>"
            f"<td>{esc(_fmt(cand.get('decode_p50_tps')))}</td>"
            f"<td>{esc(_pct(deltas.get('decode_p50_tps')))}</td>"
            f"<td>{esc(_fmt(cand.get('e2e_p50_tps')))}</td>"
            f"<td>{esc(_fmt(cand.get('failed'), 0))}</td>"
            f"<td>{esc(_fmt(cand.get('truncated'), 0))}</td>"
            "</tr>"
        )

    check_rows: list[str] = []
    for check in result["checks"]:
        label = "PASS" if check["passed"] else "FAIL"
        actual = f"{_fmt(check['actual'])} {check['unit']}".strip()
        requirement = f"{check['operator']} {_fmt(check['threshold'])} {check['unit']}".strip()
        check_rows.append(
            f"<tr class='{label.lower()}'>"
            f"<td><span class='badge {label.lower()}'>{label}</span></td>"
            f"<td>{esc(check['category'])}</td>"
            f"<td><code>{esc(check['scope'])}</code></td>"
            f"<td><code>{esc(check['metric'])}</code></td>"
            f"<td>{esc(actual)}</td><td>{esc(requirement)}</td>"
            f"<td>{esc(check.get('message') or '')}</td></tr>"
        )

    quality_rows: list[str] = []
    for metric, label, unit in (
        ("accuracy", "Accuracy", "fraction"),
        ("mean_nll", "Mean NLL", "nats/token"),
        ("perplexity", "Perplexity", ""),
    ):
        values = result["quality"][metric]
        change = values.get("drop") if metric == "accuracy" else values.get("delta")
        change_label = "Baseline − candidate" if metric == "accuracy" else "Candidate − baseline"
        quality_rows.append(
            f"<tr><td>{label}</td><td>{esc(_fmt(values.get('baseline'), 4))}</td>"
            f"<td>{esc(_fmt(values.get('candidate'), 4))}</td>"
            f"<td>{esc(_fmt(change, 4))}</td><td>{esc(change_label)}</td><td>{esc(unit)}</td></tr>"
        )

    evidence_rows: list[str] = []
    for role, evidence in (result.get("evidence") or {}).items():
        evidence_rows.append(
            f"<tr><td>{esc(role)}</td><td>{esc(evidence.get('path', ''))}</td>"
            f"<td><code class='hash'>{esc(evidence.get('sha256', ''))}</code></td></tr>"
        )
    notes = "".join(f"<li>{esc(note)}</li>" for note in result.get("notes") or [])
    synthetic_warning = (
        "<div class='warning'><strong>Synthetic data:</strong> pipeline validation only; "
        "not a hardware benchmark or deployment approval.</div>"
        if result.get("synthetic")
        else ""
    )
    evidence_section = (
        "<h2>Evidence integrity</h2><table><thead><tr><th>Input</th><th>Path</th>"
        "<th>SHA-256</th></tr></thead><tbody>" + "".join(evidence_rows) + "</tbody></table>"
        if evidence_rows
        else ""
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} — {status}</title>
<style>
:root{{--ink:#172033;--muted:#64748b;--line:#dbe3ee;--pass:#067647;--fail:#b42318}}
*{{box-sizing:border-box}}body{{margin:0;background:#f4f7fb;color:var(--ink);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:1500px;margin:32px auto;padding:0 24px}}header,.card{{background:white;border:1px solid var(--line);border-radius:12px;padding:24px;margin-bottom:20px}}
header{{display:flex;justify-content:space-between;gap:24px;align-items:center}}h1{{font-size:26px;margin:0 0 6px}}h2{{font-size:18px;margin-top:0}}p{{margin:6px 0}}.muted{{color:var(--muted)}}
.badge{{display:inline-block;border-radius:999px;padding:3px 10px;font-weight:700;font-size:12px}}.badge.pass{{background:#dcfae6;color:var(--pass)}}.badge.fail{{background:#fee4e2;color:var(--fail)}}
.badge.large{{font-size:22px;padding:10px 20px}}.summary{{display:flex;gap:28px;flex-wrap:wrap}}.summary strong{{display:block;font-size:18px}}
.table-wrap{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:12px}}th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{background:#f8fafc;color:#475467;white-space:nowrap}}code{{overflow-wrap:anywhere}}.hash{{font-size:10px}}
.warning{{padding:14px;background:#fff4d6;border:1px solid #f0c36d;border-radius:8px;margin-bottom:20px}}footer{{color:var(--muted);margin:24px 0}}ul{{margin-bottom:0}}
@media print{{body{{background:white}}main{{max-width:none;margin:0;padding:0}}header,.card{{break-inside:avoid;border-radius:0;padding:12px;margin-bottom:10px}}.table-wrap{{overflow:visible}}table{{font-size:9px}}h2{{font-size:14px}}}}
</style></head><body><main>
<header><div><h1>{esc(title)}</h1><p class="muted">InferLab · {esc(result['created_at'])}</p></div><span class="badge large {status.lower()}">{status}</span></header>
{synthetic_warning}
<section class="card"><div class="summary">
<div><span class="muted">Baseline</span><strong>{esc(str(result['baseline']['backend']))}</strong><span>{esc(str(result['baseline']['model']))} · {esc(str(result['baseline']['engine']))}</span></div>
<div><span class="muted">Candidate</span><strong>{esc(str(result['candidate']['backend']))}</strong><span>{esc(str(result['candidate']['model']))} · {esc(str(result['candidate']['engine']))}</span></div>
<div><span class="muted">Policy checks</span><strong>{result['summary']['passed']} / {result['summary']['total']} passed</strong><span>{result['summary']['failed']} failed</span></div>
</div>{'<ul>' + notes + '</ul>' if notes else ''}</section>
<section class="card"><h2>Performance comparison</h2><div class="table-wrap"><table><thead><tr><th>Workload</th><th>Conc.</th><th>Base TTFT p95 ms</th><th>Cand TTFT p95 ms</th><th>Δ</th><th>Base decode p50 tok/s</th><th>Cand decode p50 tok/s</th><th>Δ</th><th>Cand E2E p50 tok/s</th><th>Failed</th><th>Truncated</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
<section class="card"><h2>Quality comparison</h2><div class="table-wrap"><table><thead><tr><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Change</th><th>Change definition</th><th>Unit</th></tr></thead><tbody>{''.join(quality_rows)}</tbody></table></div></section>
<section class="card"><h2>Qualification checks</h2><div class="table-wrap"><table><thead><tr><th>Status</th><th>Category</th><th>Scope</th><th>Rule</th><th>Actual</th><th>Requirement</th><th>Detail</th></tr></thead><tbody>{''.join(check_rows)}</tbody></table></div></section>
<section class="card">{evidence_section}<p class="muted">PASS applies only to the supplied evidence and policy. It is not a general claim about model capability or production readiness. Missing required evidence fails the gate.</p></section>
<footer>Generated by InferLab · Verify this report against the JSON artifacts and SHA-256 hashes above.</footer>
</main></body></html>"""


def build_parser(command: str = "gate") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"inferlab {command}",
        description="Compare benchmark/quality JSON and enforce a deployment policy.",
    )
    parser.add_argument("--baseline", required=True, help="baseline inferlab.bench/1 JSON")
    parser.add_argument("--candidate", required=True, help="candidate inferlab.bench/1 JSON")
    parser.add_argument("--baseline-quality", default=None, help="baseline inferlab.quality/1 JSON")
    parser.add_argument("--candidate-quality", default=None, help="candidate inferlab.quality/1 JSON")
    parser.add_argument("--policy", default=None, help="qualification policy YAML (required for gate)")
    parser.add_argument("--json", dest="json_out", default=None, help="write machine-readable decision JSON")
    parser.add_argument("--html", dest="html_out", default=None, help="write a standalone customer HTML report")
    parser.add_argument("--title", default="LLM Deployment Qualification", help="HTML report title")
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="allow synthetic pipeline-test inputs; report remains loudly marked synthetic",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, command: str = "gate") -> int:
    args = build_parser(command).parse_args(argv)
    if command == "gate" and not args.policy:
        print("error: inferlab gate requires --policy; use inferlab compare for inspection only", file=sys.stderr)
        return 2

    try:
        baseline, baseline_evidence = _load_json(args.baseline, "inferlab.bench/1")
        candidate, candidate_evidence = _load_json(args.candidate, "inferlab.bench/1")
        baseline_quality = baseline_quality_evidence = None
        candidate_quality = candidate_quality_evidence = None
        if args.baseline_quality:
            baseline_quality, baseline_quality_evidence = _load_json(
                args.baseline_quality, "inferlab.quality/1"
            )
        if args.candidate_quality:
            candidate_quality, candidate_quality_evidence = _load_json(
                args.candidate_quality, "inferlab.quality/1"
            )
        policy = policy_evidence = None
        if args.policy:
            policy, policy_evidence = load_policy(args.policy)

        result = compare_results(
            baseline,
            candidate,
            baseline_quality=baseline_quality,
            candidate_quality=candidate_quality,
            policy=policy,
            allow_synthetic=args.allow_synthetic,
            mode=command,
        )
        result["evidence"] = {
            "baseline": baseline_evidence,
            "candidate": candidate_evidence,
        }
        if baseline_quality_evidence:
            result["evidence"]["baseline_quality"] = baseline_quality_evidence
        if candidate_quality_evidence:
            result["evidence"]["candidate_quality"] = candidate_quality_evidence
        if policy_evidence:
            result["evidence"]["policy"] = policy_evidence

        if args.json_out:
            out = Path(args.json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if args.html_out:
            out = Path(args.html_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(render_html(result, args.title), encoding="utf-8")
    except (GateInputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        print(f"error: malformed input evidence: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(render_text(result))
    if args.json_out:
        print(f"Decision JSON: {args.json_out}")
    if args.html_out:
        print(f"HTML report  : {args.html_out}")

    if command == "gate" and result["status"] == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
