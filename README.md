# inferlab

**Reproducible LLM inference benchmarking & optimization lab for single-GPU Blackwell.**

[![CI](https://github.com/oren40/inferlab/actions/workflows/ci.yml/badge.svg)](https://github.com/oren40/inferlab/actions/workflows/ci.yml)

Answers one question that vendor blogs avoid: *what is the actual latency / throughput / VRAM /
quality trade-off of each inference engine and each quantization format on the exact hardware you
own?*

`inferlab` is built to run identical workloads across **vLLM, SGLang, TensorRT-LLM, llama.cpp**,
on **NVFP4 / FP8 / GGUF** weights, and -- critically -- to measure the **quality cost** of every
optimization, not just the speed win. A 300 tok/s number is meaningless if the model forgot how to
reason.

- Reference hardware: **1x NVIDIA RTX 5090 (32 GB)**, the card every row in the table is meant to be
  read against; each row states the hardware it actually ran on in its backend label and `system`
  block (GPU name/UUID/vBIOS, driver, PCIe link, OS, CPU, RAM)
- Measured: TTFT, decode tok/s, end-to-end throughput, peak VRAM, concurrency sweep,
  perplexity delta, task accuracy
- Output: machine-readable JSON + human-readable tables in [`docs/RESULTS.md`](docs/RESULTS.md)
- Deployment qualification: baseline/candidate comparison, Pass/Fail policy gates, and standalone
  HTML reports with evidence hashes — see [`docs/QUALIFICATION.md`](docs/QUALIFICATION.md)
- Pull-request gate: `inferlab ci` + a GitHub Action — one-line verdict, sticky PR comment, exit
  code, and an append-only run registry — see [`docs/CI.md`](docs/CI.md)
- Design-partner / investor one-pager: [`docs/ONE-PAGER.md`](docs/ONE-PAGER.md)

> **The problem in one number:** published RTX 5090 decode throughput for the same 26B model spans
> **88 to 358 tok/s (4.1x)** — same card, different configs. A single benchmark number
> is not a measurement. The [community baseline](docs/COMMUNITY-REPORTS.md) is what the first real
> run has to explain.

---

## Results

> **Status:** the measured table begins with the first 5090 run, and nothing is published until that
> run is measured. The harness itself is already proven end to end against a live server in the CPU
> reference run documented in [docs/VALIDATION.md](docs/VALIDATION.md), kept out of the measured
> table on purpose. No 5090 row is written from estimates.

`inferlab report` generates the measured table in [docs/RESULTS.md](docs/RESULTS.md) from
`results/*.json`. It will contain the first 5090 row the moment a run lands; there are no
placeholder numbers in it. `inferlab self-test` exercises the same pipeline against a synthetic
server in CI, and the CPU reference run exercises it against a live backend.

Raw JSON: [`results/`](results) for measured runs, [`validation/`](validation) for the harness
reference run. Launch commands: [`backends/`](backends/README.md). Generated table and provenance:
[`docs/RESULTS.md`](docs/RESULTS.md).

### What the 5090 numbers already look like

Same model, same card: published decode throughput spans **88 to 358 tok/s (4.1x)**. None of those
numbers is necessarily wrong. They are not the same measurement -- different engine,
quant, context and token accounting. The 357.9 is one reported run whose quant is not stated; the
plain-run observation is 88.0.

![Third-party RTX 5090 decode throughput for Inkling-2-Mini](https://raw.githubusercontent.com/oren40/inferlab/main/docs/assets/community-5090-spread.svg)

| Third-party report | Engine / quant | Decode (tok/s) | What it is |
|---|---|---|---|
| [llamaperf, plain](https://llamaperf.com/model/inkling-2-mini) | llama.cpp, 4-bit | 88.0 | one plain request |
| [llamaperf, agent loop](https://llamaperf.com/report/6a2dc834-2521-423d-82a8-566a5b3f3fe6) | llama.cpp, AD-Q6_K | 101.0 | long agent generations |
| [Runpod, vendor](https://www.runpod.io/blog/inkling-2-mini-on-runpod) | vLLM, NVFP4/MXFP8 | 169.3 | median of 15 requests |
| [llm-bench.io](https://llm-bench.io/benchmarks/cmwsrlji800zq01lmvi1k9o8m) | llama.cpp, 262k ctx | 357.9 | reported peak; quant unstated |

These are **priors, not measurements**. Three of the four are single runs; the vendor reports a
median of 15 requests. None publishes a spread or a failure rate. Sources, the tail (a 5.0 tok/s run
that looped for five hours; a build change that cut 42.9 tok/s to 7.6 -- 5.6x on the same card) and
the caveats are in [docs/COMMUNITY-REPORTS.md](docs/COMMUNITY-REPORTS.md). The first measured 5090
run is pre-registered to land in **80-200 tok/s**, or the config is wrong -- not the model.

Engine and model developers can request an independent run. The first request, AmaFloat, has a
pre-registered protocol on the reference card; the engine revision is pinned to master on run day:
[docs/BENCH-REQUESTS.md](docs/BENCH-REQUESTS.md).

---

## Why this exists

Public LLM benchmarks are almost always either:

1. **Vendor-run** -- a single engine, a single model, a single carefully-chosen config, no baseline.
2. **Uniform** -- every quantization gets the same "fine" verdict with no perplexity or accuracy
   evidence.
3. **Datacenter-only** -- A100/H100 numbers that tell a person with one GPU nothing about what they
   can actually ship.

`inferlab` is the benchmark I wanted when deciding how to serve a 27B model locally: one command,
every engine, identical prompts, honest error bars, and a quality guardrail so a config that is fast
*and* broken never wins.

## What it measures

| Metric | Definition |
|---|---|
| **TTFT** | Time to first *generated* token -- what the user feels as "responsiveness" |
| **Decode tok/s** | `completion_tokens / (total_latency - TTFT)` -- the number that matters for streaming UX |
| **E2E throughput** | `completion_tokens / total_latency` -- aggregate serving capacity |
| **Peak VRAM** | Sampled from `nvidia-smi` at 100 ms during the run -- catches OOM-adjacent configs |
| **PPL delta** | Perplexity delta vs. the BF16 reference on a fixed corpus -- quantization damage |
| **Task accuracy** | Accuracy on a fixed multiple-choice set -- the metric that catches "fast but wrong" |

Every result records the server URL, model id, engine label and build (`--engine-version`), workload
fingerprint (sha256 of the exact prompt and token budget), concurrency sweep, run/warmup counts,
sampling temperature, the git commit of the harness, and a best-effort `system` block: GPU
name/UUID/vBIOS, driver, driver CUDA version, the PCIe link actually trained, OS, CPU and RAM.
Model path, SSD/HDD, cold vs warm page cache, DDR generation/speed and the engine's own CUDA runtime
are not visible over HTTP -- record them with `--note`, or the row says unknown.

---

## Install

Two ways to run it, depending on whether you want it on your PATH:

```bash
# A. No install -- straight from a fresh clone
git clone https://github.com/oren40/inferlab.git
cd inferlab
python -m pip install aiohttp pyyaml            # the only two runtime deps
python -m inferlab --help

# B. Installed, which also puts `inferlab` on your PATH
python -m venv .venv && . .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e .
inferlab --help
```

Requires: Python 3.11+ and at least one OpenAI-compatible server running. `nvidia-smi` is used for
`--vram` and for GPU/driver/PCIe provenance; without it the VRAM column renders `-` and the
`system.gpu` block records why, instead of failing the run.

## Limitations

Stated up front, because a tool that measures things should be honest about what
it does not:

- **System provenance is best-effort, not complete.** `bench` records the host OS/CPU/RAM, GPU
  name/UUID/vBIOS, driver, driver CUDA version and the PCIe link actually trained when `nvidia-smi`
  is available, plus whatever you pass to `--engine-version`. Model path, SSD/HDD, cold vs warm page
  cache, DDR generation/speed, the engine's actual CUDA runtime and power limits cannot be observed
  over HTTP: pass them with `--note`, or the row says unknown.
- **NVIDIA/CUDA only.** Peak-VRAM sampling shells out to `nvidia-smi`. There is no
  `rocm-smi` / `vulkaninfo` path yet, so AMD and Vulkan backends get no VRAM row.
  The sampler degrades to "unavailable" rather than failing the run, but the column
  stays empty. This is the most useful port available -- see
  [Contributing](#contributing).
- **The task set is small and not execution-based.** 26 multiple-choice items,
  scored by option log-probability. That catches gross capability loss from
  aggressive quantization. It does *not* substitute for HumanEval-style execution
  testing: a model can pass these items and still emit code that fails to run.
  Execution-based evaluation (generate, run, compare) is on the roadmap; until
  then treat the accuracy row as a regression guard, not a capability claim.
- **Cross-engine gaps under ~5% are noise.** Engines differ in scheduling, in how
  they account for chat-template tokens, and in whether `prompt_tokens` includes
  them. Compare rows with the same engine version and the same workload, and read
  the `token_source` field in the JSON before comparing across engines.
- **Quality path assumes prompt scoring is supported.** `inferlab quality` scores prompt tokens with
  `echo=True, max_tokens=0`. Server implementations differ: llama.cpp 0.2.90 treated `0` as
  unbounded and kept generating in our test. Verify that combination on your engine before quoting
  a quality number; the path is CI-verified against the synthetic server, not yet against every
  real backend.
- **No speculative decoding / MTP bench yet.** Decode throughput rows are plain
  greedy single-stream decode.

## Usage

**1. Start a backend** (see [`backends/`](backends/README.md) for the exact launch command per
engine):

```bash
# vLLM, NVFP4 weights, FP8 KV-cache, chunked prefill
python -m vllm.entrypoints.openai.api_server \
    --model <nvfp4-repo> \
    --kv-cache-dtype fp8 \
    --enable-chunked-prefill \
    --max-model-len 24576 \
    --port 8000
```

**2. Benchmark it:**

```bash
inferlab bench \
    --backend vllm-nvfp4 \
    --url http://localhost:8000 \
    --engine vllm \
    --engine-version "vLLM 0.11.2" \
    --note "NVFP4 weights on NVMe; cold page cache" \
    --workload mixed \
    --concurrency 1 8 32 \
    --max-tokens 512 \
    --runs 5 --warmup 2 \
    --vram --json results/vllm-nvfp4.json
```

**3. Measure what the quantization cost you:**

```bash
inferlab quality \
    --backend vllm-nvfp4 \
    --url http://localhost:8000 \
    --tasks data/quality/tasks.json \
    --perplexity-corpus data/perplexity/sample.txt \
    --baseline-json results/vllm-bf16-baseline.json \
    --json results/quality-vllm-nvfp4.json
```

**4. Generate the tables in `docs/RESULTS.md`:**

```bash
inferlab report results/*.json --out docs/RESULTS.md
```

**5. Qualify a candidate against production:**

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

The gate exits 1 when a check fails, including when required evidence is missing. The HTML report
is standalone and can be saved as PDF from a browser. See
[`docs/QUALIFICATION.md`](docs/QUALIFICATION.md) for all policy rules and exit codes.

**6. Gate the pull request and accumulate the evidence:**

```bash
inferlab ci \
  --baseline results/vllm-bf16-baseline.json \
  --candidate results/vllm-fp8.json \
  --baseline-quality results/quality-vllm-bf16-baseline.json \
  --candidate-quality results/quality-vllm-fp8.json \
  --policy configs/qualification.yaml \
  --comment-out artifacts/comment.md \
  --registry artifacts/registry.jsonl \
  --gpu-hourly-usd 1.39
```

This prints the one-line signature (`PPL … · accuracy … · decode … · $/1M out … · peak VRAM …`),
writes a sticky Markdown comment, exits 1 on a failed policy, and appends one JSON line per real
run to the registry. The composite GitHub Action in [`action/`](action/action.yml) wraps the same
command, updates one PR comment in place, and fails the job on a failed gate. Full setup, comment
format, registry schema, and an example workflow: [`docs/CI.md`](docs/CI.md).

Everything is driven by CLI flags or [`configs/default.yaml`](configs/default.yaml) --
no notebook state, no manual transcription, no results that cannot be reproduced from the repo.

## Concurrency is not optional

A single-request tok/s number describes a demo, not a server. `inferlab` sweeps concurrency
(1 -> 8 -> 32 by default) because that is where chunked prefill, continuous batching and KV-cache
pressure either work or fall apart.

## Roadmap

- [x] Streaming benchmark harness (TTFT / decode / E2E / VRAM)
- [x] Concurrency sweep
- [x] Perplexity delta vs. BF16 reference
- [x] Task-accuracy guardrail
- [x] Report generator (`docs/RESULTS.md`)
- [x] Baseline/candidate comparison and deployment qualification gate with printable HTML reports
- [x] `inferlab ci`: sticky PR comment, one-line evidence signature, exit code, append-only registry
- [x] `inferlab self-test` -- full pipeline validation against a synthetic server, no GPU needed
- [ ] First measured RTX 5090 rows (pre-registered in `docs/BENCH-REQUESTS.md`)
- [ ] Verified Recipes from the registry (cheapest config above a quality floor per workload)
- [ ] Speculative decoding / MTP comparison
- [ ] Multi-GPU (TP=2) scaling records
- [ ] Long-context (128K) KV-cache pressure curve
- [ ] Interactive results dashboard

See [docs/RESULTS.md](docs/RESULTS.md) for measured data as it lands.

## Methodology

Read [docs/METHODOLOGY.md](docs/METHODOLOGY.md) before quoting any number from this repo. It
documents warmup policy, how tokens are counted, what TTFT does and does not include under load,
and the known sources of error. Benchmarks without a methodology are marketing.

## Claim audits

Vendor and community benchmarks are inputs, not evidence. A claim audit states what a published
eval actually supports, then freezes the protocol we will run to reproduce it:
[`docs/CLAIMS-AUDIT-inkling-unbound-v3.md`](docs/CLAIMS-AUDIT-inkling-unbound-v3.md)
(Inkling-2-Mini-Unbound v3). Reproduce any paired eval's statistics with:

```bash
python scripts/claims_audit.py --before 11 --after 15 --n 15
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The short version: runs on hardware other than an
RTX 5090 are the most useful contribution available.

## License

Apache-2.0. See [LICENSE](LICENSE).
