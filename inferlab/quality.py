"""Quality guardrails for quantized inference.

Speed is the easy half. A config that serves 300 tok/s and answers arithmetic wrong is a
regression, not an optimization, so every optimization in this lab has to clear the same two
checks before its speed number is quoted:

* **perplexity delta** -- mean per-token NLL on a fixed corpus, compared against the BF16
  reference. A delta of 0.00 nats/token is free; 0.05+ on a 27B model is where quality work
  starts noticing.
* **task accuracy** -- multiple-choice accuracy scored by *log-probability of each option*, not
  by asking the model to emit a letter and parsing it. Log-prob scoring is deterministic and
  comparable across engines, quantization schemes and temperatures; free-form parsing is not.
  Expected, scored and failed task counts are recorded so a successful subset cannot masquerade
  as a complete evaluation. Perplexity likewise aborts on missing scores in any window.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

# --------------------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------------------


@dataclass
class PerplexityResult:
    windows: int
    tokens: int
    mean_nll: float
    perplexity: float
    # Only written after every returned token in every window was scored. Older JSON
    # without this marker is inspectable but cannot satisfy a quality gate.
    complete: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "windows": self.windows,
            "tokens": self.tokens,
            "mean_nll": self.mean_nll,
            "perplexity": self.perplexity,
            "complete": self.complete,
        }


@dataclass
class TaskItem:
    id: str
    question: str
    choices: list[str]
    answer: int
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TaskItem:
        return cls(
            id=str(d["id"]),
            question=str(d["question"]),
            choices=[str(c) for c in d["choices"]],
            answer=int(d["answer"]),
            tags=tuple(d.get("tags", ())),
        )


@dataclass
class AccuracyResult:
    total: int
    correct: int
    per_tag: dict[str, dict[str, int]] = field(default_factory=dict)
    misses: list[dict[str, Any]] = field(default_factory=list)
    expected: int = 0
    failed: int = 0

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "correct": self.correct,
            "expected": self.expected,
            "failed": self.failed,
            "accuracy": self.accuracy,
            "per_tag": self.per_tag,
            "misses": self.misses,
        }


# --------------------------------------------------------------------------------------
# perplexity
# --------------------------------------------------------------------------------------


async def perplexity(
    session: aiohttp.ClientSession,
    *,
    url: str,
    model: str,
    api_key: str,
    text: str,
    window_chars: int = 1800,
    timeout_s: float = 300.0,
) -> PerplexityResult:
    """Mean per-token negative log-likelihood over a corpus.

    The corpus is evaluated in overlapping-free character windows because servers cap the
    prompt at max_model_len; window boundaries mean the first token of each window is
    conditioned on less context than it deserves, so it is dropped (echo returns a null
    log-prob for it anyway).
    """
    url = url.rstrip("/") + "/v1/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    windows = _window(text, window_chars)
    total_nll = 0.0
    total_tokens = 0

    for window_index, chunk in enumerate(windows):
        payload = {
            "model": model,
            "prompt": chunk,
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
            "temperature": 0.0,
        }
        async with session.post(
            url,
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            if resp.status != 200:
                body = (await resp.text())[:300]
                raise RuntimeError(f"perplexity request failed: HTTP {resp.status}: {body}")
            data = await resp.json()

        logprobs = (data.get("choices") or [{}])[0].get("logprobs") or {}
        token_logprobs = logprobs.get("token_logprobs") or []
        window_tokens = 0
        for token_index, lp in enumerate(token_logprobs[1:], start=1):
            if lp is None or not math.isfinite(float(lp)):
                raise RuntimeError(
                    f"perplexity window {window_index} has no finite logprob for token "
                    f"{token_index}; refusing to report partial perplexity"
                )
            total_nll += -float(lp)
            total_tokens += 1
            window_tokens += 1
        if window_tokens == 0:
            raise RuntimeError(
                f"perplexity window {window_index} scored no tokens; "
                "refusing to report partial perplexity"
            )

    if total_tokens == 0:
        raise RuntimeError("no tokens scored; check that the corpus is non-empty and echo is supported")

    mean_nll = total_nll / total_tokens
    return PerplexityResult(
        windows=len(windows),
        tokens=total_tokens,
        mean_nll=mean_nll,
        perplexity=math.exp(min(mean_nll, 700.0)),
    )


def _window(text: str, size: int) -> list[str]:
    """Split into sentence-aligned chunks so window edges land on punctuation."""
    out: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sentence in _sentences(text):
        if buf_len + len(sentence) > size and buf:
            out.append(" ".join(buf))
            buf, buf_len = [], 0
        buf.append(sentence)
        buf_len += len(sentence) + 1
    if buf:
        out.append(" ".join(buf))
    return [c for c in out if c.strip()]


def _sentences(text: str) -> list[str]:
    parts = text.replace("\n", " ").split(". ")
    return [p if p.endswith(".") else p + "." for p in parts if p.strip()]


# --------------------------------------------------------------------------------------
# multiple-choice accuracy via log-probability scoring
# --------------------------------------------------------------------------------------


async def _choice_logprobs(
    session: aiohttp.ClientSession,
    *,
    url: str,
    model: str,
    api_key: str,
    prompt: str,
    letters: Sequence[str],
    timeout_s: float = 120.0,
) -> dict[str, float]:
    """Return P(letter) for each candidate letter at the position right after `prompt`."""
    endpoint = url.rstrip("/") + "/v1/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": 20,
        "echo": False,
    }
    async with session.post(
        endpoint,
        json=payload,
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=timeout_s),
    ) as resp:
        if resp.status != 200:
            body = (await resp.text())[:300]
            raise RuntimeError(f"scoring request failed: HTTP {resp.status}: {body}")
        data = await resp.json()

    logprobs = (data.get("choices") or [{}])[0].get("logprobs") or {}
    top = (logprobs.get("top_logprobs") or [{}])[-1]
    scores: dict[str, float] = {}
    for letter in letters:
        raw = None
        for tok, lp in top.items():
            if tok.strip().strip(".").upper() == letter.upper():
                raw = lp
                break
        if raw is None or not math.isfinite(float(raw)):
            raise RuntimeError(
                f"server returned no finite logprob for option {letter!r}; "
                "the task cannot be scored completely"
            )
        scores[letter] = float(raw)
    return scores


async def accuracy(
    session: aiohttp.ClientSession,
    *,
    url: str,
    model: str,
    api_key: str,
    tasks: Sequence[TaskItem],
    timeout_s: float = 120.0,
) -> AccuracyResult:
    letters = [chr(ord("A") + i) for i in range(26)]

    total = 0
    correct = 0
    failed = 0
    per_tag: dict[str, dict[str, int]] = {}
    misses: list[dict[str, Any]] = []

    for task in tasks:
        prompt = f"{task.question}\n\nOptions:\n" + "\n".join(
            f"{letters[i]}. {text}" for i, text in enumerate(task.choices)
        )
        prompt += "\n\nAnswer:"
        try:
            scores = await _choice_logprobs(
                session,
                url=url,
                model=model,
                api_key=api_key,
                prompt=prompt,
                letters=letters[: len(task.choices)],
                timeout_s=timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 - finish the run and mark it incomplete
            failed += 1
            misses.append({"id": task.id, "error": f"{type(exc).__name__}: {exc}"})
            continue

        predicted = max(scores, key=lambda k: scores[k])
        expected = letters[task.answer]
        total += 1
        ok = predicted == expected
        if ok:
            correct += 1
        else:
            misses.append(
                {
                    "id": task.id,
                    "expected": expected,
                    "predicted": predicted,
                    "tags": list(task.tags),
                }
            )

        for tag in task.tags:
            bucket = per_tag.setdefault(tag, {"total": 0, "correct": 0})
            bucket["total"] += 1
            bucket["correct"] += 1 if ok else 0

    return AccuracyResult(
        total=total,
        correct=correct,
        per_tag=per_tag,
        misses=misses,
        expected=len(tasks),
        failed=failed,
    )


def load_tasks(paths: Sequence[str]) -> list[TaskItem]:
    items: list[TaskItem] = []
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("tasks", [])
        items.extend(TaskItem.from_dict(d) for d in data)
    if not items:
        raise ValueError("no tasks loaded")
    return items


def tasks_fingerprint(tasks: Sequence[TaskItem]) -> str:
    """Hash task content, not filenames or JSON formatting, for cross-machine provenance."""
    payload = [
        {
            "id": task.id,
            "question": task.question,
            "choices": task.choices,
            "answer": task.answer,
            "tags": list(task.tags),
        }
        for task in tasks
    ]
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def corpus_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="inferlab quality",
        description="Measure the quality cost of a quantization / engine config.",
    )
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default="auto")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--backend", default="unnamed", help="label recorded with the results")
    p.add_argument("--perplexity-corpus", default=None, help="path to a .txt corpus")
    p.add_argument("--window-chars", type=int, default=1800)
    p.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="paths to task JSON files, or a preset name",
    )
    p.add_argument(
        "--baseline-json",
        default=None,
        help="a previous quality JSON to compute deltas against",
    )
    p.add_argument("--json", dest="json_out", default=None, help="write results to this path")
    p.add_argument("--timeout", type=float, default=300.0)
    return p


DEFAULT_TASKS = "data/quality/tasks.json"


def _valid_content_hash(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdefABCDEF" for char in value)
    )


def _delta_incomparability(
    current: dict[str, Any], baseline: dict[str, Any], kind: str
) -> str | None:
    """Return why a standalone delta would be misleading, or None if comparable."""
    if not all(isinstance(result.get("model"), str) and result.get("model")
               for result in (current, baseline)):
        return "model identifiers are missing"
    if current["model"] != baseline["model"]:
        return "model identifiers differ"
    current_eval = (current.get("evaluation") or {}).get(kind) or {}
    baseline_eval = (baseline.get("evaluation") or {}).get(kind) or {}
    if not _valid_content_hash(current_eval.get("sha256")) or not _valid_content_hash(
        baseline_eval.get("sha256")
    ):
        return f"missing or invalid {kind} content fingerprints"
    if current_eval["sha256"] != baseline_eval["sha256"]:
        return f"{kind} content fingerprints differ"

    if kind == "tasks":
        for label, result in (("baseline", baseline), ("candidate", current)):
            accuracy = result.get("accuracy") or {}
            expected = accuracy.get("expected")
            task_count = ((result.get("evaluation") or {}).get("tasks") or {}).get("count")
            if (
                not isinstance(expected, int)
                or isinstance(expected, bool)
                or expected <= 0
                or accuracy.get("total") != expected
                or accuracy.get("failed") != 0
                or task_count != expected
            ):
                return f"{label} accuracy is partial or lacks complete task counts"
    else:
        current_window = current_eval.get("window_chars")
        baseline_window = baseline_eval.get("window_chars")
        if (
            not isinstance(current_window, int)
            or isinstance(current_window, bool)
            or current_window <= 0
            or current_window != baseline_window
        ):
            return "perplexity window sizes are missing or different"
        for label, result in (("baseline", baseline), ("candidate", current)):
            if (result.get("perplexity") or {}).get("complete") is not True:
                return f"{label} perplexity is partial or lacks a completeness marker"
    return None


def add_baseline_deltas(
    result: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Attach only defensible deltas; record explicit incomparability otherwise."""
    result["baseline"] = {"backend": baseline.get("backend"), "model": baseline.get("model")}
    delta: dict[str, float] = {}
    incomparable: list[str] = []

    if "perplexity" in baseline and "perplexity" in result:
        issue = _delta_incomparability(result, baseline, "perplexity")
        if issue:
            incomparable.append(f"perplexity: {issue}")
        else:
            delta["mean_nll"] = (
                result["perplexity"]["mean_nll"] - baseline["perplexity"]["mean_nll"]
            )
            delta["perplexity"] = (
                result["perplexity"]["perplexity"] - baseline["perplexity"]["perplexity"]
            )
    if "accuracy" in baseline and "accuracy" in result:
        issue = _delta_incomparability(result, baseline, "tasks")
        if issue:
            incomparable.append(f"accuracy: {issue}")
        else:
            delta["accuracy"] = result["accuracy"]["accuracy"] - baseline["accuracy"]["accuracy"]

    if delta:
        result["delta"] = delta
    else:
        result.pop("delta", None)
    if incomparable:
        result["incomparable"] = incomparable
    return result


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    task_paths = [t for t in (args.tasks or []) if Path(t).exists()]
    presets = [t for t in (args.tasks or []) if not Path(t).exists()]
    if (
        not task_paths
        and (not presets or "default" in presets)
        and Path(DEFAULT_TASKS).exists()
    ):
        task_paths = [DEFAULT_TASKS]

    tasks = load_tasks(task_paths) if task_paths else []
    corpus = (
        Path(args.perplexity_corpus).read_text(encoding="utf-8")
        if args.perplexity_corpus
        else None
    )
    evaluation: dict[str, Any] = {}
    if tasks:
        evaluation["tasks"] = {"sha256": tasks_fingerprint(tasks), "count": len(tasks)}
    if corpus is not None:
        evaluation["perplexity"] = {
            "sha256": corpus_fingerprint(corpus),
            "window_chars": args.window_chars,
        }

    async with aiohttp.ClientSession() as session:
        model = args.model
        if model in ("auto", ""):
            async with session.get(
                args.url.rstrip("/") + "/v1/models",
                headers={"Authorization": f"Bearer {args.api_key}"},
                timeout=aiohttp.ClientTimeout(total=15),
            ) as r:
                data = await r.json()
                model = next(m["id"] for m in data.get("data", []) if m.get("id"))

        result: dict[str, Any] = {
            "schema": "inferlab.quality/1",
            "backend": args.backend,
            "model": model,
            "url": args.url,
            "evaluation": evaluation,
        }

        if corpus is not None:
            ppl = await perplexity(
                session,
                url=args.url,
                model=model,
                api_key=args.api_key,
                text=corpus,
                window_chars=args.window_chars,
                timeout_s=args.timeout,
            )
            result["perplexity"] = ppl.to_dict()

        if tasks:
            acc = await accuracy(
                session,
                url=args.url,
                model=model,
                api_key=args.api_key,
                tasks=tasks,
                timeout_s=args.timeout,
            )
            result["accuracy"] = acc.to_dict()

        if not (args.perplexity_corpus or task_paths):
            raise SystemExit(
                "nothing to do: pass --perplexity-corpus and/or --tasks (expected a task JSON "
                f"such as {DEFAULT_TASKS})"
            )

    if args.baseline_json:
        baseline = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        result = add_baseline_deltas(result, baseline)

    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = asyncio.run(_run(args))

    print(f"\n# quality -- {result['backend']} (model={result['model']})\n")
    if "perplexity" in result:
        p = result["perplexity"]
        print(f"perplexity : {p['perplexity']:.4f}  (mean NLL {p['mean_nll']:.4f} nats/token, "
              f"{p['tokens']} tokens over {p['windows']} windows)")
    if "accuracy" in result:
        a = result["accuracy"]
        print(f"accuracy   : {a['accuracy']:.3f}  ({a['correct']}/{a['total']})")
        for tag, bucket in sorted(a["per_tag"].items()):
            print(f"  {tag:<12} {bucket['correct']}/{bucket['total']}")
        if a.get("failed"):
            print(
                f"  INCOMPLETE: {a['failed']}/{a.get('expected', '?')} task(s) could not be scored"
            )
        if a["misses"]:
            print(f"  misses/errors: {len(a['misses'])} (see JSON for detail)")
    if "delta" in result:
        print("\ndeltas vs baseline:")
        for k, v in result["delta"].items():
            print(f"  {k:<12} {v:+.4f}")
    for issue in result.get("incomparable", []):
        print(f"\nINCOMPARABLE: {issue}; no delta emitted", file=sys.stderr)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
