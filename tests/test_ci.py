"""Tests for `inferlab ci`: headline, sticky comment, exit codes, registry."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from inferlab import ci, cli, gate


def _bench(
    label: str = "baseline",
    *,
    ttft: float = 100.0,
    decode: float = 100.0,
    peak_mb: float | None = 20 * 1024,
    synthetic: bool = False,
) -> dict:
    total_ms = ttft + 100000.0 / decode
    e2e = 100.0 / (total_ms / 1000.0)
    return {
        "schema": "inferlab.bench/1",
        "harness_commit": "abc12345",
        "config": {
            "engine": "vllm",
            "backend_label": label,
            "model": "test-model",
            "url": "http://localhost:8000",
            "runs": 3,
            "warmup": 1,
            "temperature": 0.0,
            "max_tokens_override": None,
            "workload_specs": [
                {"name": "chat-short", "sha256": "a" * 64, "max_tokens": 256}
            ],
            "synthetic": synthetic,
        },
        "vram": {
            "peak_mb": peak_mb,
            "samples": 1 if peak_mb is not None else 0,
        },
        "samples": [
            {
                "workload": "chat-short",
                "concurrency": 1,
                "prompt_tokens": 10,
                "completion_tokens": 100,
                "token_source": "usage",
                "ttft_ms": ttft,
                "total_ms": total_ms,
                "decode_tps": decode,
                "e2e_tps": e2e,
                "error": None,
                "finish_reason": "stop",
            }
        ],
    }


def _quality(
    label: str,
    *,
    accuracy: float = 0.96,
    mean_nll: float = 1.0,
    tasks_hash: str = "a" * 64,
    corpus_hash: str = "c" * 64,
    window_chars: int = 1800,
    synthetic: bool = False,
) -> dict:
    payload = {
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
        "evaluation": {
            "tasks": {"sha256": tasks_hash, "count": 100},
            "perplexity": {"sha256": corpus_hash, "window_chars": window_chars},
        },
    }
    if synthetic:
        payload["synthetic"] = True
    return payload


def _passing_policy() -> dict:
    return {
        "schema": gate.POLICY_SCHEMA,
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
            "max_mean_nll_delta": 0.10,
        },
        "resources": {"max_peak_vram_gib": 30},
    }


def _performance_policy() -> dict:
    return {
        "schema": gate.POLICY_SCHEMA,
        "performance": {"max_failed_requests": 0, "max_truncated_requests": 0},
    }


def _write_args(
    tmp_path: Path,
    baseline: dict,
    candidate: dict,
    policy: dict,
    *,
    baseline_quality: dict | None = None,
    candidate_quality: dict | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    policy_path = tmp_path / "policy.yaml"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    policy_path.write_text(yaml.safe_dump(policy), encoding="utf-8")
    args = [
        "--baseline", str(baseline_path),
        "--candidate", str(candidate_path),
        "--policy", str(policy_path),
    ]
    if baseline_quality is not None:
        path = tmp_path / "baseline-quality.json"
        path.write_text(json.dumps(baseline_quality), encoding="utf-8")
        args += ["--baseline-quality", str(path)]
    if candidate_quality is not None:
        path = tmp_path / "candidate-quality.json"
        path.write_text(json.dumps(candidate_quality), encoding="utf-8")
        args += ["--candidate-quality", str(path)]
    return args + (extra or [])


def test_ci_pass_writes_headline_comment_decision_and_registry(tmp_path: Path, capsys):
    comment = tmp_path / "out" / "comment.md"
    decision = tmp_path / "out" / "decision.json"
    registry = tmp_path / "out" / "registry.jsonl"
    argv = _write_args(
        tmp_path,
        _bench("baseline", decode=100.0),
        _bench("candidate", decode=122.0),
        _passing_policy(),
        baseline_quality=_quality("baseline"),
        candidate_quality=_quality("candidate", accuracy=0.95, mean_nll=1.04),
        extra=[
            "--comment-out", str(comment),
            "--json", str(decision),
            "--registry", str(registry),
            "--gpu-hourly-usd", "1.39",
        ],
    )

    assert cli.main(["ci", *argv]) == 0
    stdout = capsys.readouterr().out
    assert "inferlab CI: PASS" in stdout

    headline = (
        "PPL +0.111 · accuracy -1.0 pp · chat-short@1 decode +22.0% · "
        "$/1M out -18.0% · peak VRAM 20.0 GiB"
    )
    text = comment.read_text(encoding="utf-8")
    assert text.splitlines()[0] == ci.COMMENT_MARKER
    assert text.count(ci.COMMENT_MARKER) == 1
    assert "**PASS**" in text
    assert headline in text
    assert "| Perplexity | 2.7183 | 2.8292 |" in text
    assert "96.0% (96/100)" in text
    assert "95.0% (95/100)" in text
    assert "-1.0 pp" in text
    assert "<details><summary>All checks" in text
    assert "### Failed checks" not in text
    assert "Evidence" in text

    payload = json.loads(decision.read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert payload["evidence"]["baseline"]["sha256"] == (
        payload["evidence"]["baseline"]["sha256"].lower()
    )
    assert len(payload["evidence"]) == 5

    rows = [json.loads(line) for line in registry.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["schema"] == "inferlab.ci-run/1"
    assert row["status"] == "PASS"
    assert row["synthetic"] is False
    assert row["headline"] == headline
    assert row["baseline"]["sha256"] == payload["evidence"]["baseline"]["sha256"]
    assert row["metrics"]["ppl_delta"] == pytest.approx(math.exp(1.04) - math.exp(1.0))
    assert row["metrics"]["accuracy_delta_pp"] == pytest.approx(-1.0)
    assert row["metrics"]["decode_delta_pct"] == pytest.approx(22.0)
    assert row["metrics"]["cost_delta_pct"] == pytest.approx((100.0 / 122.0 - 1.0) * 100.0)
    assert row["cost"]["candidate_usd_per_1m_output"] == pytest.approx(
        1.39 / (122.0 * 3600.0) * 1_000_000.0
    )
    assert row["quality"]["accuracy"]["comparable"] is True
    assert row["quality"]["perplexity"]["delta"] == pytest.approx(math.exp(1.04) - math.exp(1.0))


def test_missing_quality_and_price_render_na_and_fail_closed(tmp_path: Path):
    comment = tmp_path / "comment.md"
    decision = tmp_path / "decision.json"
    registry = tmp_path / "registry.jsonl"
    argv = _write_args(
        tmp_path,
        _bench("baseline"),
        _bench("candidate"),
        _passing_policy(),
        extra=[
            "--comment-out", str(comment),
            "--json", str(decision),
            "--registry", str(registry),
        ],
    )

    assert ci.main(argv) == 1
    text = comment.read_text(encoding="utf-8")
    assert "**FAIL**" in text
    assert (
        "PPL n/a · accuracy n/a · chat-short@1 decode ±0.0% · $/1M out n/a · "
        "peak VRAM 20.0 GiB"
    ) in text
    assert "### Failed checks" in text
    assert "max_accuracy_drop" in text
    assert "needs accuracy artifacts on both sides" in text
    assert "needs perplexity artifacts on both sides" in text

    payload = json.loads(decision.read_text(encoding="utf-8"))
    assert payload["status"] == "FAIL"

    row = json.loads(registry.read_text(encoding="utf-8").splitlines()[0])
    assert row["status"] == "FAIL"
    assert row["metrics"]["ppl_delta"] is None
    assert row["metrics"]["accuracy_delta_pp"] is None
    assert row["metrics"]["decode_delta_pct"] == pytest.approx(0.0)
    assert row["metrics"]["cost_delta_pct"] is None
    assert row["cost"]["candidate_usd_per_1m_output"] is None
    assert row["checks"]["failed_ids"]


def test_incomparable_quality_is_never_summarized_as_a_delta(tmp_path: Path):
    comment = tmp_path / "comment.md"
    registry = tmp_path / "registry.jsonl"
    argv = _write_args(
        tmp_path,
        _bench("baseline"),
        _bench("candidate", decode=110.0),
        _performance_policy(),
        baseline_quality=_quality("baseline", tasks_hash="a" * 64, corpus_hash="c" * 64),
        candidate_quality=_quality(
            "candidate", mean_nll=1.04, tasks_hash="b" * 64, corpus_hash="d" * 64
        ),
        extra=["--comment-out", str(comment), "--registry", str(registry)],
    )

    assert ci.main(argv) == 0
    text = comment.read_text(encoding="utf-8")
    assert "PPL n/a · accuracy n/a" in text
    assert "task sets differ" in text
    assert "corpus differs" in text
    assert "### Failed checks" not in text

    row = json.loads(registry.read_text(encoding="utf-8").splitlines()[0])
    assert row["quality"]["accuracy"]["comparable"] is False
    assert row["quality"]["accuracy"]["delta_pp"] is None
    assert row["quality"]["perplexity"]["comparable"] is False
    assert row["quality"]["perplexity"]["delta"] is None
    # Absolute values are still recorded; the gate's raw (unmatched) delta is not.
    assert row["quality"]["perplexity"]["candidate"] == pytest.approx(math.exp(1.04))


def test_incomplete_scoring_blocks_quality_delta():
    baseline_quality = _quality("baseline")
    candidate_quality = _quality("candidate")
    candidate_quality["accuracy"].update(
        {"accuracy": 95.0 / 99.0, "correct": 95, "total": 99, "failed": 1}
    )
    candidate_quality["perplexity"]["complete"] = False

    quality = ci.quality_metrics(baseline_quality, candidate_quality)
    assert quality["accuracy"]["comparable"] is False
    assert "incomplete" in quality["accuracy"]["reason"]
    assert quality["accuracy"]["delta_pp"] is None
    assert quality["perplexity"]["comparable"] is False
    assert "incomplete" in quality["perplexity"]["reason"]
    assert quality["perplexity"]["delta"] is None


def test_synthetic_inputs_need_opt_in_and_never_reach_registry(tmp_path: Path, capsys):
    bench = _bench("synthetic", synthetic=True)
    quality = _quality("synthetic", synthetic=True)
    comment = tmp_path / "comment.md"
    registry = tmp_path / "registry.jsonl"
    decision = tmp_path / "decision.json"
    argv = _write_args(
        tmp_path,
        bench,
        bench,
        _performance_policy(),
        baseline_quality=quality,
        candidate_quality=quality,
        extra=[
            "--comment-out", str(comment),
            "--registry", str(registry),
            "--json", str(decision),
        ],
    )

    assert ci.main(argv) == 2
    assert "synthetic" in capsys.readouterr().err
    assert not comment.exists()
    assert not registry.exists()
    assert not decision.exists()

    assert ci.main(argv + ["--allow-synthetic"]) == 0
    assert "not appended" in capsys.readouterr().err
    text = comment.read_text(encoding="utf-8")
    assert text.count(ci.COMMENT_MARKER) == 1
    assert "Synthetic pipeline data" in text
    assert json.loads(decision.read_text(encoding="utf-8"))["synthetic"] is True
    assert not registry.exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--headline", "nope"], "--headline"),
        (["--headline", "chat-short@0"], "--headline"),
        (["--headline", "chat-short@2"], "not present"),
        (["--gpu-hourly-usd", "0"], "--gpu-hourly-usd"),
        (["--gpu-hourly-usd", "nan"], "--gpu-hourly-usd"),
        (["--baseline-hourly-usd", "1.0"], "requires --gpu-hourly-usd"),
    ],
)
def test_bad_ci_options_exit_2_without_comment(tmp_path: Path, capsys, extra, message):
    comment = tmp_path / "comment.md"
    argv = _write_args(
        tmp_path,
        _bench("baseline"),
        _bench("candidate"),
        _performance_policy(),
        extra=[*extra, "--comment-out", str(comment)],
    )
    assert ci.main(argv) == 2
    assert message in capsys.readouterr().err
    assert not comment.exists()


def test_policy_failure_still_writes_comment_and_exits_1(tmp_path: Path, capsys):
    policy = _performance_policy()
    policy["performance"]["max_ttft_p95_ms"] = 50
    comment = tmp_path / "comment.md"
    argv = _write_args(
        tmp_path,
        _bench("baseline"),
        _bench("candidate"),
        policy,
        extra=["--comment-out", str(comment)],
    )
    assert ci.main(argv) == 1
    assert "inferlab CI: FAIL" in capsys.readouterr().out
    text = comment.read_text(encoding="utf-8")
    assert "**FAIL**" in text
    assert "max_ttft_p95_ms" in text


def test_comment_escapes_untrusted_labels_and_keeps_one_marker(tmp_path: Path):
    label = "<script>alert(1)</script> <!-- inferlab-ci:sticky --> | x"
    comment = tmp_path / "comment.md"
    argv = _write_args(
        tmp_path,
        _bench("baseline"),
        _bench(label, decode=110.0),
        _performance_policy(),
        extra=["--comment-out", str(comment)],
    )
    assert ci.main(argv) == 0
    text = comment.read_text(encoding="utf-8")
    assert text.count(ci.COMMENT_MARKER) == 1
    assert "<script>" not in text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in text


def test_registry_appends_one_line_per_run_and_never_rewrites(tmp_path: Path):
    registry = tmp_path / "registry.jsonl"
    argv = _write_args(
        tmp_path,
        _bench("baseline"),
        _bench("candidate", decode=110.0),
        _performance_policy(),
        extra=["--registry", str(registry)],
    )
    assert ci.main(argv) == 0
    first = registry.read_text(encoding="utf-8")
    assert ci.main(argv) == 0
    second = registry.read_text(encoding="utf-8")
    assert second.startswith(first)
    lines = second.splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["schema"] for line in lines] == [
        "inferlab.ci-run/1",
        "inferlab.ci-run/1",
    ]
    assert json.loads(lines[0])["created_at"] <= json.loads(lines[1])["created_at"]
