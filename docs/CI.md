# `inferlab ci`: put the inference gate on every pull request

`inferlab gate` produces a qualification decision. `inferlab ci` is the same fail-closed decision
shaped for a pull request:

1. **Exit code** — `0` pass, `1` policy failure, `2` bad input (same contract as `gate`).
2. **Sticky PR comment** — a one-line evidence signature plus the rows and checks behind it. The
   body starts with `<!-- inferlab-ci:sticky -->`; the bundled Action updates that comment in place
   rather than posting a new one on every push.
3. **Registry row** — optionally appends one JSON line per real PASS/FAIL run. This is the
   append-only dataset (model × engine × quant × GPU × workload → speed, quality, cost) that
   Verified Recipes and certification are built on later.

`ci` does not start servers, tune engines, or invent numbers. It compares artifacts that already
exist: `inferlab.bench/1` and, when quality rules are configured, `inferlab.quality/1`.

## Quick start (existing artifacts)

```bash
inferlab ci \
  --baseline results/vllm-bf16-baseline.json \
  --candidate results/vllm-fp8.json \
  --baseline-quality results/quality-vllm-bf16-baseline.json \
  --candidate-quality results/quality-vllm-fp8.json \
  --policy configs/qualification.yaml \
  --comment-out artifacts/comment.md \
  --json artifacts/ci-decision.json \
  --registry artifacts/registry.jsonl \
  --gpu-hourly-usd 1.39
```

Exit code is `0` on PASS and `1` on FAIL; the comment and decision JSON are written either way, so
a failed job keeps its evidence. Invalid input exits `2` before writing a comment.

### The one-line signature

```
PPL +0.111 · accuracy -1.0 pp · chat-short@1 decode +22.0% · $/1M out -18.0% · peak VRAM 20.0 GiB
```

Every field is derived from the supplied artifacts; anything missing or incomparable is `n/a`:

| Field | Meaning |
|---|---|
| `PPL +x.xxx` | Candidate perplexity − baseline, only when both sides are complete and share the same corpus SHA-256 and window size. Lower is better. |
| `accuracy ±x.x pp` | Candidate − baseline accuracy in percentage points, only when both sides are complete and share the same task-set SHA-256. Higher is better. |
| `WORKLOAD@CONC decode ±x.x%` | Relative change in median decode tok/s on the headline row. Pick the row with `--headline WORKLOAD@CONC`; default is the first row measured on both sides. |
| `$/1M out ±x.x%` | Relative change in output-token cost: `gpu_hourly_usd / (decode_p50_tps × 3600) × 1e6`. Requires `--gpu-hourly-usd`; it is arithmetic on your price and measured throughput, not a measured price. If the baseline ran on a different price, pass `--baseline-hourly-usd`. |
| `peak VRAM x.x GiB` | Candidate `vram.peak_mb / 1024` from `nvidia-smi` samples. `n/a` when no VRAM samples exist. |

The rest of the comment shows the full performance table, the quality table with comparability
notes, every failed check with its actual value and requirement, all checks in a collapsed
`<details>` block, and SHA-256 hashes for every input including the policy. User-controlled text
is escaped before it enters the Markdown. Synthetic inputs stay loudly marked; they are never
appended to the registry.

### Illustrative comment

The numbers below come from a synthetic test fixture (`tests/test_ci.py`) to show the layout. They
are **not a measurement** of any model, engine, or GPU.

```markdown
<!-- inferlab-ci:sticky -->
## inferlab CI: **PASS** — 20/20 checks passed

`PPL +0.111 · accuracy -1.0 pp · chat-short@1 decode +22.0% · $/1M out -18.0% · peak VRAM 20.0 GiB`

**Baseline:** rtx5090-vllm-bf16-baseline · engine vllm · model test-model
**Candidate:** rtx5090-vllm-nvfp4-candidate · engine vllm · model test-model

### Performance

| Workload | Conc. | Decode tok/s | Δ | TTFT p95 ms | Δ | E2E tok/s | Δ | Failed | Truncated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chat-short` | 1 | 100.0 → 122.0 | +22.0% | 100.0 → 100.0 | ±0.0% | 90.9 → 108.7 | +19.6% | 0 | 0 |

### Quality

| Metric | Baseline | Candidate | Change (cand − base) | Comparable |
|---|---:|---:|---:|---|
| Perplexity | 2.7183 | 2.8292 | +0.1109 | yes |
| Accuracy | 96.0% (96/100) | 95.0% (95/100) | -1.0 pp | yes |

### Failed checks (only when the gate fails)
...
<details><summary>All checks (20/20 passed)</summary>
...
</details>

### Evidence
| Role | Path | SHA-256 |
...
```

## GitHub Action

The repository ships a composite Action in [`action/`](../action/action.yml). In a workflow step:

```yaml
permissions:
  contents: read
  pull-requests: write

steps:
  # ... start your candidate server, run `inferlab bench` and `inferlab quality` ...
  - name: inferlab CI gate + sticky PR comment
    uses: oren40/inferlab/action@main
    with:
      baseline: .inferlab/baseline-bench.json
      candidate: .inferlab/candidate-bench.json
      baseline-quality: .inferlab/baseline-quality.json
      candidate-quality: .inferlab/candidate-quality.json
      policy: .inferlab/policy.yaml
      gpu-hourly-usd: "1.39"             # optional; enables $/1M out
      registry-path: .inferlab/registry.jsonl   # optional; one row per PASS/FAIL
```

The Action:

- installs the Action's own checkout of `inferlab` (no separate install step needed);
- runs `inferlab ci` with your inputs;
- posts or updates the single comment carrying `<!-- inferlab-ci:sticky -->` using the `gh` CLI
  and `github-token` (default: `${{ github.token }}`). On non-PR events it prints the comment to
  the job log instead. Comment posting is best-effort and does not mask the gate verdict;
- fails the job with the gate's exit code (`1` for FAIL, `2` for bad input).

`github-token` needs `pull-requests: write` (or `issues: write`) to write the comment. On
`pull_request` events from forks the default token is read-only unless your repository settings
allow it; in that case the gate still runs and the job log still contains the comment. The runner
needs `gh` on `PATH`; GitHub-hosted runners include it.

A complete example workflow with runner setup, server launch, benchmarks and artifact upload is in
[`examples/inferlab-ci.yml`](../examples/inferlab-ci.yml) — copy it to
`.github/workflows/inferlab-ci.yml` and replace the launch step.

### What the Action needs from your repository

- **A real baseline artifact** for the config currently serving: same GPU class, workload set,
  token caps and temperature as the candidate. Generate it on the same runner class and commit it,
  cache it, or download it from the main branch. `inferlab gate` rejects mismatched workload
  fingerprints, token accounting, sampling settings, models, and synthetic inputs.
- **A candidate run on the PR's code/config.** `inferlab bench --vram` plus `inferlab quality`
  with matching `--backend` labels is the supported path.
- **A policy** copied from [`configs/qualification.yaml`](../configs/qualification.yaml) with your
  own SLOs. Unknown rules are rejected so a typo cannot silently disable a check.

## Registry

`--registry PATH` appends one compact JSON object per real run; earlier lines are never rewritten.
The schema is `inferlab.ci-run/1` and records:

- `status`, `synthetic`, `created_at`, `inferlab_version`, and the rendered `headline`;
- baseline and candidate metadata (`backend`, `model`, `engine`, `harness_commit`, input SHA-256);
- headline metrics: PPL delta, accuracy delta (pp), decode delta, cost delta, peak VRAM;
- quality values, comparability flags and reasons (never a delta across unlike evidence);
- the performance rows and per-check summary (`passed`/`failed`/`failed_ids`);
- cost inputs and computed `$/1M` values;
- paths and SHA-256 hashes for every input including the policy.

Synthetic pipeline runs are refused entry (`--allow-synthetic` still prints a note and writes no
row). The file is yours: persist it as a workflow artifact, commit it to a private repo, or feed it
into the Verified Recipes view later.

## Verified Recipes and certification (the layer this enables)

A registry row is one observation, not a recommendation. Once enough rows exist, a **Verified
Recipe** answers a different question:

> For this model and workload, what is the cheapest configuration that stays at or above this
> quality floor on this GPU?

That only works when speed and quality are paired on the same artifacts with hashes, which is what
`ci` records. Vendor certification uses the same loop: an engine, quant, or cloud pays for a
published config to be independently re-run and gated. None of this exists yet as a product; the
registry is the raw material.

## Honest limits

- `ci` is a decision and reporting layer. It cannot make a noisy runner quiet: pin runner load,
  warmup, clocks and run counts, or widen the regression budget to match the noise you measured.
- A PASS applies only to the supplied evidence and policy. Missing required evidence fails.
- The quality artifacts are only as strong as the task set. The bundled 26-item set is a regression
  guard, not a capability benchmark; use tasks that look like your traffic.
- `$/1M out` is arithmetic from measured decode tok/s and a price you supply. It says nothing about
  utilization, prefill, batch size, or the cost of idle capacity.
- The `evidence.model` check requires baseline and candidate to serve the same model. Engine,
  quant, and hardware changes are in scope; model swaps are not optimizations.
