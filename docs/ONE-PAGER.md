# inferlab — one page for design partners and investors

*Status as of 2026-12-20. Every number below is sourced or labelled as a hypothesis. Nothing here
is a forecast.*

## The problem

Every few weeks an inference team changes something that moves both speed and quality: a new
engine build, a different quantization (NVFP4 / FP8 / GGUF), a larger model, a new GPU, a longer
context. Vendor benchmarks say what is fastest on the vendor's workload. They do not say what
that change did to **accuracy and cost per token on the workloads you actually serve**.

A tok/s number without a quality number is half a result. Teams find out about the missing half
after the change reaches production, or never measure it at all.

## The product

`inferlab` measures the speed **and** the quality cost of an inference configuration, on your
hardware, with evidence that can be re-checked:

| Component | What it does | Status |
|---|---|---|
| `inferlab bench` | TTFT p50/p95, decode tok/s, E2E throughput, peak VRAM, concurrency sweep, raw JSON per sample | Exists, CI-tested |
| `inferlab quality` | Perplexity (mean NLL / PPL) and task accuracy against a baseline, with corpus/task fingerprints and completeness flags | Exists, CI-tested |
| `inferlab report` | Regenerates the measured-results table only from raw JSON | Exists, CI-tested |
| `inferlab gate` | Fail-closed policy across performance, quality, VRAM; standalone HTML report | Exists, CI-tested |
| **`inferlab ci` + GitHub Action** | One-line verdict on every inference PR, sticky PR comment, exit code gate, append-only registry row | **New**; tested against fixtures |
| Verified Recipes / certification | "Cheapest configuration above this quality floor for this workload"; independent re-runs paid by vendors | Built later from the registry |

### What a PR comment looks like

```markdown
<!-- inferlab-ci:sticky -->
## inferlab CI: **PASS** — 20/20 checks passed

`PPL +0.111 · accuracy -1.0 pp · chat-short@1 decode +22.0% · $/1M out -18.0% · peak VRAM 20.0 GiB`
```

Every field is computed from the attached raw JSON; missing or incomparable evidence renders as
`n/a` and fails the gate when the policy requires it. The full comment adds the performance and
quality tables, each failed check with actual vs. required, and SHA-256 hashes of every input,
including the policy. *(The line above is the synthetic test fixture, not a measurement.)*

## The wedge: why a CI gate and not a benchmark report

1. **It sits on the merge button.** A one-off benchmark report is read once. A gate that comments
   on every PR changing an engine, quant, or model becomes part of how the team ships — the same
   loop that made Snyk (security) and Weights & Biases (experiment tracking) hard to remove.
2. **Every run makes the dataset better.** Each accepted registry row pairs
   model × engine × quant × GPU × workload → speed, quality, cost, with provenance. Ten thousand
   rows of that cannot be bought; it has to accrue.
3. **The dataset creates a second product.** With paired rows you can recommend the cheapest
   verified configuration for a quality floor, and sell independent certification to engine,
   quant, and cloud vendors whose speed claims are currently unauditable.

Business model hypothesis (no revenue yet): free for open source; Team around **$499/month** per
repository for private PR gates and the registry view; **$5–10k** audits / certification runs for
vendors. Pricing is an experiment to be tested with design partners, not a commitment.

## Why now

Inference stacks are churning faster than teams can qualify them: Blackwell and FP4/FP8 formats,
frequent vLLM / SGLang / TensorRT-LLM / llama.cpp releases, and open models that change monthly.
Each release is a speed/quality trade that currently gets tested in production rather than in CI.
The measurement primitives exist; an independent, reproducible gate does not.

Category precedents: Weights & Biases (ML workflow observability, acquired by CoreWeave) and Snyk
(PR security gate). Neither measures the quality-per-dollar frontier of inference changes.

## What exists today

- **A working harness with fail-closed gates and CI.** `bench`, `quality`, `report`, `gate`,
  `ci`, and `self-test`; the pipeline runs end to end against a deterministic synthetic server in
  CI, and synthetic rows are structurally kept out of the measured table.
- **One real end-to-end validation run on a CPU reference** (llama.cpp 0.2.90, SmolLM2-135M
  Q4_K_M, Intel i3-7020U): 29.8 tok/s decode p50, 44 ms TTFT p50, 47 ms TTFT p95, 0 failures.
  This proves the instrument works on a live OpenAI-compatible server; it is **not** a GPU number
  ([VALIDATION.md](VALIDATION.md)).
- **Sourced third-party data for the reference card** (RTX 5090, 32 GB), kept separate from
  measured results: four community reports for the same model on the same card span **88.0 →
  357.9 tok/s (4.1x)**. The 357.9 tok/s peak does not state its quant or whether speculative
  decoding was on, so the 4.1x is a **spread across configurations**, not a controlled A/B
  ([COMMUNITY-REPORTS.md](COMMUNITY-REPORTS.md)).
- **The cost side of the same data**: at the vendor's published cloud rates, the RTX 5090 delivers
  1.6x the throughput of an RTX PRO 4500 at 1.9x the hourly price — **$2.28 vs. $1.87 per 1M output
  tokens**, i.e. 22% more expensive per token. The faster card is not the cheaper token
  ([COMMUNITY-REPORTS.md](COMMUNITY-REPORTS.md)).
- **An active protocol with an engine maintainer.** The AmaFloat maintainer engaged in the repo's
  public issue #1 and confirmed the benchmark protocol that was frozen **before** running:
  pinned corpus SHA-256, prompt-scoring path, complete-scoring rules, and per-run provenance.
  Developer-side quality anchors on T4/L40S hardware are recorded as reference only, not as 5090
  results ([BENCH-REQUESTS.md](BENCH-REQUESTS.md)).
- **Honest gaps.** `docs/RESULTS.md` contains **no measured GPU rows yet**; the first rows are
  pre-registered (plain greedy vLLM NVFP4 on the RTX 5090 reference card, `chat-short`, expected
  prior band 80–200 tok/s). There are no design partners, customers, or revenue yet.

## 90-day plan and gates

| Weeks | Ship | Gate to continue |
|---|---|---|
| 1–4 | 5–10 measured RTX 5090 rows across engines and quants with raw JSON and provenance; public write-up of the 4.1x spread and the cost-per-token arithmetic | 10 measured rows |
| 4–8 | Verified Recipes with AmaFloat and two engine/quant maintainers; free in exchange for feedback and use | 1 maintainer publishes a number from our method |
| 8–12 | `inferlab ci` running on AmaFloat plus two design-partner repositories; real PR comments and registry rows | 3 repos running the gate on PRs; 20 rows/month |

Seed only after two design partners run the gate weekly for a month (not before).

## The ask

- **Design partner (inference / platform team):** give us one serving config and its baseline
  artifacts; run the Action on your next engine, quant, or model PR. Free during the pilot. In
  exchange: feedback on thresholds and output, permission to cite an anonymized result, and — if
  it is useful — a short reference.
- **Engine / quant maintainers:** run the protocol against your release and let us publish the
  raw artifacts next to your claim.
- **Investors:** talk to us if you know infrastructure teams that change inference configs weekly.
  The next milestone is measured, repeatable rows and three live CI gates, not a deck.

Repo: <https://github.com/oren40/inferlab> · CI usage: [docs/CI.md](CI.md) ·
Results (empty, by design): [docs/RESULTS.md](RESULTS.md) · Public thread with AmaFloat:
<https://github.com/oren40/inferlab/issues/1>
