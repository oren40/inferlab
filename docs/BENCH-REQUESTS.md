# Benchmark requests

Independent measurements requested by engine and model developers. Each request gets a protocol
before hardware time, and the result is published whether it flatters the project or not. Raw JSON
goes in `results/`, the generated table in [RESULTS.md](RESULTS.md), and the write-up links both.

**This page is a protocol, not a result.** No request below has a measured RTX 5090 row yet.

## AmaFloat — lossless BF16 compression

**Requester:** [@AmaLS367](https://github.com/AmaLS367), author of
[AmaFloat](https://github.com/AmaLS367/AmaFloat)
**Request:** [inferlab#1](https://github.com/oren40/inferlab/issues/1) -- decode and prefill
throughput, TTFT, VRAM and RAM consumption, perplexity, on an RTX 5090.
**Status:** protocol written 2026-12-16; requester questions open; GPU access pending.

### What is being tested

AmaFloat stores BF16 weights losslessly at roughly two thirds of their original size and can keep
them Huffman-coded in VRAM (`--hz`), decoding inside the GEMV kernels. The weights are bit-identical
to BF16: this is compression, not quantization. `amafloat-serve` exposes an OpenAI-compatible API,
so inferlab needs no engine-specific adapter -- point `bench --url` at it.

Published sizes, not measured here:

| Model | `.amaf` | BF16 |
|---|---:|---:|
| Qwen3-8B-AmaFloat | 11.088 GB | ~15,620 MiB decoder weights |
| Qwen3.5-9B-AmaFloat | 12.938 GB | ~17,400 MiB decoder weights |
| Qwen4-35B-A3B-AmaFloat | 76.309 GB | 113.647 GB checkpoint |

### Hardware

1x RTX 5090 32 GB, Linux, CUDA 12.x/13.x, driver at least as new as the toolkit, no other tenants.
Host RAM and disk are recorded, because the 35B case is a host-memory benchmark as much as a GPU one.

### Phase 1 -- the models that fit

Qwen3-8B-AmaFloat and Qwen3.5-9B-AmaFloat, each run three ways from the same weights and prompts:

1. BF16 safetensors (baseline)
2. `.amaf`, decoded to BF16 on load
3. `.amaf --hz` (compressed in VRAM)

Per (model, variant, workload, concurrency): 2 warmup + 5 measured runs, temperature 0, fixed
`max_tokens`, streaming on. Workloads: `chat-short`, and `long-context` (~8k prompt, 256 output).
Concurrency 1 and 8. Metrics: TTFT p50/p95, prefill tok/s, decode p50/p95, E2E, peak VRAM
(`nvidia-smi`, 100 ms), peak host RSS (sampled externally; inferlab does not sample host RAM yet),
and a token-for-token comparison of greedy output against BF16. One mismatched token voids the run.

### Phase 2 -- only if the instance can hold it

Qwen4-35B-A3B-AmaFloat with `--expert-vram` set to the card's free VRAM, BF16 against `--hz`. The
BF16 checkpoint alone is 113.647 GB, so this needs ~200 GB disk and 64 GB+ host RAM. It is a
memory-offload test, not a like-for-like 32 GB comparison, and will be labelled that way.

### Perplexity

inferlab's quality path scores prompt tokens with `echo=true, max_tokens=0`. Whether
`amafloat-serve` supports prompt logprobs is an open question for the requester. If it does not,
PPL will be run with the requester's `amafloat-run` on a fixed corpus and labelled as the
implementation's own check, not an independent quality measurement.

### Pre-registered expectation

At 8-9B on a 32 GB card, BF16 already fits, so `--hz` may be neutral or slower; the expected win is
VRAM headroom and the 35B host-RAM case. A negative decode delta on the small models is a valid
result and will be published as such. No best-of-N, no dropping the run that looks bad.

### Open questions for the requester

- Commit or revision to pin for AmaFloat and each model.
- Prompt-logprob support (`echo=true, max_tokens=0`) for corpus PPL.
- Recommended build flags for sm_120 (RTX 5090).
- Whether the requester can provide a cloud 5090 or credits for an independent run. If not, the run
  is rented and paid for by this project.

### Status log

- 2026-12-16: protocol written; requester questions open; hardware not yet available.
