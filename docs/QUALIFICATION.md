# Deployment qualification

`inferlab gate` answers a narrower and more useful question than "which config is fastest?":

> Does this candidate meet our performance, quality, and memory policy on the same workloads
> as the baseline, with enough evidence to approve or block its deployment?

It compares existing `inferlab.bench/1` and `inferlab.quality/1` JSON files. It does not start
servers or invent missing measurements. Run the baseline and candidate first, on the hardware
and workloads that the deployment will actually use.

## Quick start

Given these inputs:

- `results/vllm-bf16-baseline.json` — baseline benchmark
- `results/vllm-fp8.json` — candidate benchmark
- `results/quality-vllm-bf16-baseline.json` — baseline quality evaluation
- `results/quality-vllm-fp8.json` — candidate quality evaluation

run:

```bash
inferlab gate \
  --baseline results/vllm-bf16-baseline.json \
  --candidate results/vllm-fp8.json \
  --baseline-quality results/quality-vllm-bf16-baseline.json \
  --candidate-quality results/quality-vllm-fp8.json \
  --policy configs/qualification.yaml \
  --json artifacts/qualification.json \
  --html artifacts/qualification.html
```

The HTML is standalone and print-friendly. Open it in a browser and use **Print → Save as PDF**
for a customer-facing PDF. It loads no external scripts, fonts, or analytics.

For inspection without deployment-gating exit codes:

```bash
inferlab compare \
  --baseline results/vllm-bf16-baseline.json \
  --candidate results/vllm-fp8.json \
  --html artifacts/comparison.html
```

`compare` also accepts `--policy` and the quality inputs. It evaluates and displays the checks,
but a failed policy does not make the command exit 1. Invalid input still exits 2.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | `gate`: every check passed. `compare`: comparison completed, regardless of policy status. |
| `1` | `gate`: at least one evidence, performance, quality, or resource check failed. Artifacts are still written. |
| `2` | Invalid arguments, unreadable JSON/YAML, wrong schemas, mismatched evidence, or synthetic input without explicit opt-in. |

The JSON decision and HTML report are written for both PASS and FAIL, so a failed CI job retains
its evidence.

## Policy

Start with [`configs/qualification.yaml`](../configs/qualification.yaml), then replace the example
limits with the actual service-level objectives and quality budget. Unknown sections or rule names
are rejected so that a typo cannot silently disable a check.

### Performance rules

Performance rules apply to every `(workload, concurrency)` row.

| Rule | Pass condition |
|---|---|
| `max_ttft_p50_ms` | Candidate median TTFT is at or below the limit. |
| `max_ttft_p95_ms` | Candidate p95 TTFT is at or below the limit. |
| `min_decode_p50_tps` | Candidate median decode throughput is at or above the limit. |
| `min_e2e_p50_tps` | Candidate median end-to-end throughput is at or above the limit. |
| `max_ttft_p95_regression_pct` | `(candidate - baseline) / baseline × 100` does not exceed the limit. |
| `max_decode_p50_regression_pct` | `(baseline - candidate) / baseline × 100` does not exceed the limit. |
| `max_e2e_p50_regression_pct` | `(baseline - candidate) / baseline × 100` does not exceed the limit. |
| `max_failed_requests` | Failed candidate requests in each row do not exceed the limit. |
| `max_truncated_requests` | Candidate requests with `finish_reason == "length"` in each row do not exceed the limit. |

Negative regression values are improvements and pass a non-negative regression budget. If a
relative metric is undefined, for example because the baseline is zero or a row is missing, the
check fails rather than disappearing.

### Quality rules

| Rule | Pass condition |
|---|---|
| `min_accuracy` | Candidate accuracy fraction is at or above the limit. |
| `max_accuracy_drop` | `baseline_accuracy - candidate_accuracy` does not exceed the limit. `0.02` means two percentage points. |
| `max_mean_nll_delta` | `candidate_mean_nll - baseline_mean_nll` does not exceed the limit, in nats/token. |
| `max_perplexity_delta` | `candidate_perplexity - baseline_perplexity` does not exceed the limit. |

Relative accuracy checks require matching task-set fingerprints. Relative perplexity and mean-NLL
checks require matching corpus fingerprints and positive, matching window sizes. New `inferlab
quality` runs record these fingerprints under `evaluation` in their JSON.

Every quality gate also requires complete scoring. Accuracy JSON records `expected`, `total`, and
`failed`; all fingerprinted tasks must be scored with zero scoring failures. Perplexity JSON carries
`complete: true` only when every returned token in every window had a finite logprob and every
window produced scores. A high score on a small successful subset cannot pass.

Older quality files without fingerprints or completeness markers can still be inspected with
`compare`, but cannot satisfy the affected quality gates; rerun `quality` to produce the missing
provenance. Standalone `quality --baseline-json` follows the same rule: it emits no numerical delta
for incomparable or partial evaluations and records an `incomparable` explanation instead.

The built-in multiple-choice set remains a small regression guard, not a comprehensive model
capability evaluation. For a real deployment, add representative customer tasks and, where needed,
execution-based evaluations.

### Resource rules

| Rule | Pass condition |
|---|---|
| `max_peak_vram_gib` | Candidate `peak_mb / 1024` does not exceed the limit. Missing/unavailable VRAM evidence or a zero sample count fails this rule. |

## Evidence and comparability rules

Every invocation checks these independently of the configured policy:

1. Benchmark files use `inferlab.bench/1`; quality files use `inferlab.quality/1`. Raw samples and
   required provenance fields are structurally validated; malformed evidence exits 2 without a
   traceback.
2. Baseline and candidate have identical, non-empty workload/concurrency coverage.
3. `temperature` and `max_tokens_override` are present and match. An explicit null override is
   valid; two missing fields are not considered a match.
4. Baseline and candidate serve the same model (`config.model`). Engine, quantization, and
   hardware changes are in scope; a model swap cannot pass as an optimization.
5. Each workload spec contains a SHA-256 of its actual prompt and effective generation cap. Matching
   workload names with different prompts or token caps fail. Benchmarks written before
   `workload_specs` was introduced must be regenerated before they can pass the gate.
6. Exactly one token-counting source is present within each row, and it matches across baseline and
   candidate. Mixed or missing counting methods fail.
7. A supplied quality file has non-empty backend/model identifiers matching its corresponding
   benchmark. Quality values, counts, and evaluation provenance are checked for internal
   consistency; impossible values such as accuracy above 1 are rejected as malformed input.
8. Synthetic results are rejected unless `--allow-synthetic` is explicitly supplied for pipeline
   testing. Such reports remain prominently labeled synthetic and are not hardware evidence.

CLI-generated decision JSON includes each input path and its SHA-256 hash, including the policy.
The HTML report repeats these hashes. A report is therefore traceable to exact evidence files, not
just backend names.

## CI usage

Run `bench` and `quality` on a controlled self-hosted GPU runner, then invoke `gate` as the final
step before deployment. Keep the candidate and baseline on equivalent thermal and background-load
conditions, and use enough measured runs for the regression budget to be meaningful.

For pull requests, use `inferlab ci` or the composite GitHub Action in [`action/`](../action/action.yml):
it runs the same fail-closed gate, writes a sticky Markdown comment, exits 1 on failure, and can
append one line per real run to a registry. See [`docs/CI.md`](CI.md) for inputs, comment format,
registry schema, and [`examples/inferlab-ci.yml`](../examples/inferlab-ci.yml) for a full workflow.

Do not put the gate JSON in `results/` when running `inferlab report results/*.json`: the results
report intentionally accepts only benchmark and quality schemas. A separate `artifacts/` directory
keeps deployment decisions distinct from raw measurements.

A PASS means only that the supplied evidence satisfied the supplied policy. It is not a general
claim about model quality, security, or production readiness.
