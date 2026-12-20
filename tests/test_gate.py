"""Deployment comparison and qualification tests; no GPU or server required."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from inferlab import gate, quality


def _bench(
    label: str = "baseline",
    *,
    workload: str = "chat-short",
    ttft: float = 100.0,
    decode: float = 50.0,
    peak_mb: float | None = 20 * 1024,
    token_source: str = "usage",
    failed: int = 0,
    truncated: bool = False,
    synthetic: bool = False,
    workload_hash: str | None = "a" * 64,
) -> dict:
    total_ms = ttft + 100000.0 / decode
    e2e = 100.0 / (total_ms / 1000.0)
    samples = [
        {
            "workload": workload,
            "concurrency": 1,
            "prompt_tokens": 10,
            "completion_tokens": 100,
            "token_source": token_source,
            "ttft_ms": ttft,
            "total_ms": total_ms,
            "decode_tps": decode,
            "e2e_tps": e2e,
            "error": None,
            "finish_reason": "length" if truncated else "stop",
        }
    ]
    samples.extend(
        {
            "workload": workload,
            "concurrency": 1,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "token_source": "none",
            "ttft_ms": 0.0,
            "total_ms": 0.0,
            "decode_tps": 0.0,
            "e2e_tps": 0.0,
            "error": "test failure",
            "finish_reason": None,
        }
        for _ in range(failed)
    )
    return {
        "schema": "inferlab.bench/1",
        "harness_commit": "abc12345",
        "config": {
            "engine": "vllm",
            "backend_label": label,
            "model": "test-model",
            "url": "http://localhost:8000",
            "runs": 1,
            "warmup": 0,
            "temperature": 0.0,
            "max_tokens_override": None,
            "workload_specs": (
                [{"name": workload, "sha256": workload_hash, "max_tokens": 256}]
                if workload_hash is not None
                else []
            ),
            "synthetic": synthetic,
        },
        "vram": {"peak_mb": peak_mb, "samples": 1 if peak_mb else 0},
        "samples": samples,
    }


def _quality(
    label: str,
    *,
    accuracy: float = 0.96,
    mean_nll: float = 1.0,
    tasks_hash: str | None = "a" * 64,
    corpus_hash: str | None = "c" * 64,
    window_chars: int = 1800,
) -> dict:
    evaluation: dict = {}
    if tasks_hash:
        evaluation["tasks"] = {"sha256": tasks_hash, "count": 100}
    if corpus_hash:
        evaluation["perplexity"] = {
            "sha256": corpus_hash,
            "window_chars": window_chars,
        }
    return {
        "schema": "inferlab.quality/1",
        "backend": label,
        "model": "test-model",
        "accuracy": {
            "accuracy": accuracy,
            "total": 100,
            "correct": round(accuracy * 100),
            "expected": 100,
            "failed": 0,
        },
        "perplexity": {
            "mean_nll": mean_nll,
            "perplexity": math.exp(mean_nll),
            "tokens": 100,
            "windows": 1,
            "complete": True,
        },
        "evaluation": evaluation,
    }


def _policy() -> dict:
    return {
        "schema": "inferlab.policy/1",
        "performance": {
            "max_ttft_p95_ms": 800,
            "max_ttft_p95_regression_pct": 15,
            "max_decode_p50_regression_pct": 10,
            "max_failed_requests": 0,
            "max_truncated_requests": 0,
        },
        "quality": {
            "min_accuracy": 0.90,
            "max_accuracy_drop": 0.02,
            "max_mean_nll_delta": 0.05,
        },
        "resources": {"max_peak_vram_gib": 30},
    }


def _passing_pair() -> dict:
    return gate.compare_results(
        _bench("baseline"),
        _bench("candidate", ttft=110, decode=55),
        baseline_quality=_quality("baseline"),
        candidate_quality=_quality("candidate", accuracy=0.95, mean_nll=1.04),
        policy=_policy(),
    )


def test_qualification_passes_with_matching_evidence():
    result = _passing_pair()
    assert result["status"] == "PASS"
    assert result["summary"]["failed"] == 0
    assert result["quality"]["accuracy"]["drop"] == pytest.approx(0.01)
    assert result["quality"]["mean_nll"]["delta"] == pytest.approx(0.04)


def test_latency_and_throughput_regressions_fail():
    result = gate.compare_results(
        _bench("baseline"),
        _bench("candidate", ttft=130, decode=40),
        policy=_policy(),
    )
    failed = {check["metric"] for check in result["checks"] if not check["passed"]}
    assert "max_ttft_p95_regression_pct" in failed
    assert "max_decode_p50_regression_pct" in failed


def test_missing_required_vram_fails_instead_of_skipping():
    result = gate.compare_results(
        _bench("baseline"),
        _bench("candidate", peak_mb=None),
        policy={"schema": gate.POLICY_SCHEMA, "resources": {"max_peak_vram_gib": 30}},
    )
    check = next(c for c in result["checks"] if c["metric"] == "max_peak_vram_gib")
    assert check["passed"] is False
    assert check["actual"] is None
    assert "missing" in check["message"]


def test_missing_quality_evidence_fails_quality_rules():
    result = gate.compare_results(
        _bench("baseline"), _bench("candidate"), policy=_policy()
    )
    failed = {check["metric"] for check in result["checks"] if not check["passed"]}
    assert {"min_accuracy", "max_accuracy_drop", "max_mean_nll_delta"} <= failed


def test_accuracy_delta_requires_identical_task_fingerprint():
    result = gate.compare_results(
        _bench("baseline"),
        _bench("candidate"),
        baseline_quality=_quality("baseline", tasks_hash="a" * 64),
        candidate_quality=_quality("candidate", tasks_hash="b" * 64),
        policy={
            "schema": gate.POLICY_SCHEMA,
            "quality": {"max_accuracy_drop": 0.02},
        },
    )
    check = next(c for c in result["checks"] if c["id"] == "quality.tasks.evaluation_match")
    assert check["passed"] is False
    assert result["status"] == "FAIL"


def test_perplexity_delta_requires_same_corpus_and_window():
    result = gate.compare_results(
        _bench("baseline"),
        _bench("candidate"),
        baseline_quality=_quality("baseline", window_chars=1800),
        candidate_quality=_quality("candidate", window_chars=900),
        policy={
            "schema": gate.POLICY_SCHEMA,
            "quality": {"max_mean_nll_delta": 0.05},
        },
    )
    check = next(c for c in result["checks"] if c["metric"] == "evaluation_match")
    assert check["passed"] is False


def test_absolute_accuracy_rule_does_not_require_baseline_quality():
    result = gate.compare_results(
        _bench("baseline"),
        _bench("candidate"),
        candidate_quality=_quality("candidate", accuracy=0.95),
        policy={"schema": gate.POLICY_SCHEMA, "quality": {"min_accuracy": 0.90}},
    )
    assert result["status"] == "PASS"


def test_mismatched_workload_coverage_fails():
    result = gate.compare_results(
        _bench("baseline", workload="chat-short"),
        _bench("candidate", workload="long-context"),
        policy={
            "schema": gate.POLICY_SCHEMA,
            "performance": {"max_failed_requests": 0},
        },
    )
    coverage = next(c for c in result["checks"] if c["metric"] == "workload_coverage")
    assert coverage["passed"] is False
    assert "missing candidate" in coverage["actual"]
    assert "missing baseline" in coverage["actual"]


def test_token_counting_methods_must_match():
    result = gate.compare_results(
        _bench("baseline", token_source="usage"),
        _bench("candidate", token_source="chunk-count"),
        policy={
            "schema": gate.POLICY_SCHEMA,
            "performance": {"max_failed_requests": 0},
        },
    )
    check = next(c for c in result["checks"] if c["metric"] == "token_source")
    assert check["passed"] is False


def test_failed_and_truncated_requests_are_independent_limits():
    result = gate.compare_results(
        _bench("baseline"),
        _bench("candidate", failed=1, truncated=True),
        policy={
            "schema": gate.POLICY_SCHEMA,
            "performance": {"max_failed_requests": 0, "max_truncated_requests": 0},
        },
    )
    failed = {check["metric"] for check in result["checks"] if not check["passed"]}
    assert failed == {"max_failed_requests", "max_truncated_requests"}


def test_zero_baseline_does_not_hide_relative_check():
    result = gate.compare_results(
        _bench("baseline", ttft=0),
        _bench("candidate", ttft=100),
        policy={
            "schema": gate.POLICY_SCHEMA,
            "performance": {"max_ttft_p95_regression_pct": 15},
        },
    )
    check = next(c for c in result["checks"] if c["metric"].endswith("regression_pct"))
    assert check["passed"] is False
    assert check["actual"] is None


def test_model_swap_cannot_pass_as_an_optimization():
    candidate = _bench("candidate")
    candidate["config"]["model"] = "other-model"
    result = gate.compare_results(
        _bench("baseline"),
        candidate,
        policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
    )
    check = next(c for c in result["checks"] if c["id"] == "evidence.model")
    assert check["passed"] is False
    assert result["status"] == "FAIL"


def test_synthetic_results_require_explicit_opt_in_and_stay_labeled():
    with pytest.raises(gate.GateInputError, match="synthetic"):
        gate.compare_results(
            _bench("baseline", synthetic=True),
            _bench("candidate"),
            policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
        )
    result = gate.compare_results(
        _bench("baseline", synthetic=True),
        _bench("candidate", synthetic=True),
        policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
        allow_synthetic=True,
    )
    assert result["synthetic"] is True
    assert "Synthetic data" in gate.render_html(result)


def test_unknown_policy_rule_is_rejected():
    policy = {"schema": gate.POLICY_SCHEMA, "performance": {"max_ttf_p95_ms": 100}}
    with pytest.raises(gate.GateInputError, match="unknown performance rule"):
        gate.validate_policy(policy)


def test_quality_backend_must_match_its_benchmark():
    with pytest.raises(gate.GateInputError, match="quality backend"):
        gate.compare_results(
            _bench("baseline"),
            _bench("candidate"),
            candidate_quality=_quality("some-other-run"),
            policy={"schema": gate.POLICY_SCHEMA, "quality": {"min_accuracy": 0.9}},
        )


def test_task_fingerprint_is_content_based():
    tasks = quality.load_tasks(["data/quality/tasks.json"])
    assert quality.tasks_fingerprint(tasks) == quality.tasks_fingerprint(list(tasks))
    changed = list(tasks)
    original = changed[0]
    changed[0] = quality.TaskItem(
        id=original.id,
        question=original.question + " changed",
        choices=original.choices,
        answer=original.answer,
        tags=original.tags,
    )
    assert quality.tasks_fingerprint(tasks) != quality.tasks_fingerprint(changed)


def test_partial_accuracy_cannot_pass_even_with_perfect_scored_subset():
    candidate_quality = _quality("candidate", accuracy=1.0)
    candidate_quality["accuracy"] = {
        "accuracy": 1.0,
        "total": 1,
        "correct": 1,
        "expected": 26,
        "failed": 25,
    }
    candidate_quality["evaluation"]["tasks"]["count"] = 26
    result = gate.compare_results(
        _bench("baseline"),
        _bench("candidate"),
        baseline_quality=_quality("baseline"),
        candidate_quality=candidate_quality,
        policy=_policy(),
    )
    check = next(c for c in result["checks"] if c["metric"] == "accuracy_completeness"
                 and c["scope"] == "candidate")
    assert check["passed"] is False
    assert result["status"] == "FAIL"


def test_all_task_scoring_failures_cannot_pass():
    candidate_quality = _quality("candidate", accuracy=0.0)
    candidate_quality["accuracy"] = {
        "accuracy": 0.0,
        "total": 0,
        "correct": 0,
        "expected": 26,
        "failed": 26,
    }
    candidate_quality["evaluation"]["tasks"]["count"] = 26
    result = gate.compare_results(
        _bench("baseline"),
        _bench("candidate"),
        candidate_quality=candidate_quality,
        policy={"schema": gate.POLICY_SCHEMA, "quality": {"min_accuracy": 0}},
    )
    check = next(c for c in result["checks"] if c["metric"] == "accuracy_completeness")
    assert check["passed"] is False


def test_partial_perplexity_marker_fails_quality_gate():
    candidate_quality = _quality("candidate")
    candidate_quality["perplexity"]["complete"] = False
    result = gate.compare_results(
        _bench("baseline"),
        _bench("candidate"),
        baseline_quality=_quality("baseline"),
        candidate_quality=candidate_quality,
        policy={
            "schema": gate.POLICY_SCHEMA,
            "quality": {"max_mean_nll_delta": 0.05},
        },
    )
    checks = [c for c in result["checks"] if c["metric"] == "perplexity_completeness"]
    assert any(not c["passed"] for c in checks)


def test_missing_sampling_fields_are_not_matching_evidence():
    for field in ("temperature", "max_tokens_override"):
        baseline = _bench("baseline")
        candidate = _bench("candidate")
        del baseline["config"][field]
        del candidate["config"][field]
        with pytest.raises(gate.GateInputError, match=field):
            gate.compare_results(
                baseline,
                candidate,
                policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
            )


def test_missing_window_sizes_are_rejected_on_both_sides():
    baseline_quality = _quality("baseline")
    candidate_quality = _quality("candidate")
    del baseline_quality["evaluation"]["perplexity"]["window_chars"]
    del candidate_quality["evaluation"]["perplexity"]["window_chars"]
    with pytest.raises(gate.GateInputError, match="provenance"):
        gate.compare_results(
            _bench("baseline"),
            _bench("candidate"),
            baseline_quality=baseline_quality,
            candidate_quality=candidate_quality,
            policy={
                "schema": gate.POLICY_SCHEMA,
                "quality": {"max_mean_nll_delta": 0.05},
            },
        )


def test_same_workload_name_with_different_content_fails():
    result = gate.compare_results(
        _bench("baseline", workload_hash="a" * 64),
        _bench("candidate", workload_hash="b" * 64),
        policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
    )
    check = next(c for c in result["checks"] if c["metric"] == "workload_fingerprint")
    assert check["passed"] is False


def test_legacy_rows_without_workload_fingerprints_cannot_pass():
    result = gate.compare_results(
        _bench("baseline", workload_hash=None),
        _bench("candidate", workload_hash=None),
        policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
    )
    check = next(c for c in result["checks"] if c["metric"] == "workload_fingerprint")
    assert check["passed"] is False


def test_mixed_token_sources_fail_even_when_sets_match():
    baseline = _bench("baseline")
    candidate = _bench("candidate")
    for result in (baseline, candidate):
        mixed = dict(result["samples"][0])
        mixed["token_source"] = "chunk-count"
        result["samples"].append(mixed)
    result = gate.compare_results(
        baseline,
        candidate,
        policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
    )
    check = next(c for c in result["checks"] if c["metric"] == "token_source")
    assert check["passed"] is False


def test_impossible_accuracy_is_rejected_as_malformed():
    with pytest.raises(gate.GateInputError, match=r"within \[0, 1\]"):
        gate.compare_results(
            _bench("baseline"),
            _bench("candidate"),
            candidate_quality=_quality("candidate", accuracy=2.0),
            policy={"schema": gate.POLICY_SCHEMA, "quality": {"min_accuracy": 0.9}},
        )


def test_gate_api_requires_policy():
    with pytest.raises(gate.GateInputError, match="requires an explicit policy"):
        gate.compare_results(_bench("baseline"), _bench("candidate"))


def test_malformed_sample_exits_2_without_traceback(tmp_path: Path):
    import subprocess
    import sys

    baseline = _bench("baseline")
    candidate = _bench("candidate")
    del candidate["samples"][0]["ttft_ms"]
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    policy_path = tmp_path / "policy.yaml"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    policy_path.write_text(
        yaml.safe_dump(
            {"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}}
        ),
        encoding="utf-8",
    )
    process = subprocess.run(
        [
            sys.executable, "-m", "inferlab", "gate",
            "--baseline", str(baseline_path),
            "--candidate", str(candidate_path),
            "--policy", str(policy_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert process.returncode == 2
    assert "candidate sample 0.ttft_ms" in process.stderr
    assert "Traceback" not in process.stderr


def test_unknown_token_source_is_rejected():
    candidate = _bench("candidate")
    candidate["samples"][0]["token_source"] = "none"
    with pytest.raises(gate.GateInputError, match="unknown token_source"):
        gate.compare_results(
            _bench("baseline"),
            candidate,
            policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
        )


def test_impossible_performance_arithmetic_is_rejected():
    candidate = _bench("candidate")
    candidate["samples"][0]["decode_tps"] += 1
    with pytest.raises(gate.GateInputError, match="decode_tps disagrees"):
        gate.compare_results(
            _bench("baseline"),
            candidate,
            policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
        )


def test_vram_limit_requires_actual_samples():
    candidate = _bench("candidate")
    candidate["vram"]["samples"] = 0
    result = gate.compare_results(
        _bench("baseline"),
        candidate,
        policy={"schema": gate.POLICY_SCHEMA, "resources": {"max_peak_vram_gib": 30}},
    )
    check = next(c for c in result["checks"] if c["metric"] == "max_peak_vram_gib")
    assert check["passed"] is False
    assert check["actual"] is None


def test_html_escapes_backend_labels():
    result = gate.compare_results(
        _bench("baseline"),
        _bench("<script>alert(1)</script>"),
        policy={"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}},
    )
    report = gate.render_html(result)
    assert "<script>alert(1)</script>" not in report
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in report


def test_cli_writes_hashed_json_and_printable_html(tmp_path: Path):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    policy = tmp_path / "policy.yaml"
    decision = tmp_path / "out" / "decision.json"
    report = tmp_path / "out" / "report.html"
    baseline.write_text(json.dumps(_bench("baseline")), encoding="utf-8")
    candidate.write_text(json.dumps(_bench("candidate")), encoding="utf-8")
    policy.write_text(
        yaml.safe_dump(
            {"schema": gate.POLICY_SCHEMA, "performance": {"max_failed_requests": 0}}
        ),
        encoding="utf-8",
    )

    code = gate.main(
        [
            "--baseline", str(baseline),
            "--candidate", str(candidate),
            "--policy", str(policy),
            "--json", str(decision),
            "--html", str(report),
        ]
    )
    assert code == 0
    payload = json.loads(decision.read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert set(payload["evidence"]) == {"baseline", "candidate", "policy"}
    assert all(len(item["sha256"]) == 64 for item in payload["evidence"].values())
    text = report.read_text(encoding="utf-8")
    assert "Evidence integrity" in text
    assert "@media print" in text


def test_cli_exit_codes_distinguish_fail_from_bad_input(tmp_path: Path):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    policy = tmp_path / "policy.yaml"
    baseline.write_text(json.dumps(_bench("baseline")), encoding="utf-8")
    candidate.write_text(json.dumps(_bench("candidate")), encoding="utf-8")
    policy.write_text(
        yaml.safe_dump(
            {"schema": gate.POLICY_SCHEMA, "performance": {"max_ttft_p95_ms": 50}}
        ),
        encoding="utf-8",
    )
    argv = ["--baseline", str(baseline), "--candidate", str(candidate), "--policy", str(policy)]
    assert gate.main(argv) == 1
    assert gate.main(argv, command="compare") == 0
    assert gate.main(argv[:4]) == 2
