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
**Status:** protocol written 2026-12-16; revisions pinned 2026-12-18; re-pin to master-on-run-day
confirmed 2026-12-19; no measured row yet.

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

1x RTX 5090 32 GB, Linux, CUDA 12.8+ or 13.x (sm_120 needs 12.8 minimum), driver at least as new
as the toolkit, no other tenants.
Host RAM and disk are recorded, because the 35B case is a host-memory benchmark as much as a GPU one.

### Pinned revisions

Answered by the requester 2026-12-16, resolved against both hosts 2026-12-18. On 2026-12-19 the
requester cleared the re-pin: **pin the latest commit on master on run day**. CI on master was green
(5/5 checks) at `d710fa3` when this was written. Master has moved twice since the original pin and
every move touched engine code -- `fast.rs`, `vkfast.rs`, the kernels -- which is why the SHA belongs
in the result row and not in this paragraph.

| Component | Pinned | Check |
|---|---|---|
| AmaFloat | latest master on run day | `d710fa3` on 2026-12-19, CI 5/5. Original pin `22a1173` was 18 commits behind. |
| Qwen3-8B-AmaFloat | `987c61b` | resolves; current HEAD of the repo |
| Qwen3.5-9B-AmaFloat | `b35256f` | resolves; current HEAD of the repo |
| Qwen4-35B-A3B-AmaFloat | `1c64395` | resolves; current HEAD of the repo |

Build: no sm_120-specific flags. `build.rs` picks the highest arch `nvcc --list-gpu-arch` reports;
pin it with `AMAF_PTX_ARCH=120`. sm_120 needs CUDA 12.8 or newer: that is the minimum recorded in
the hardware line and the version that goes in the backend label.

Every row states the SHA that was actually built, the CUDA and driver versions, and
`AMAF_PTX_ARCH=120`. If master moves between build and run, the row keeps the built SHA, not the
newest one -- otherwise the number stops being reproducible.

Speculative decoding stays off in Phase 1: the comparison is plain greedy decode, and a speculator
would make the `.amaf` variants look better than the weights do. A second, separately labelled pass
with `--mtp` is worth running later, because it is the feature the requester just built -- but it
is not the baseline and will never be merged into it.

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

inferlab's quality path scores prompt tokens with `echo=true, max_tokens=0`. Answered 2026-12-18:
`amafloat-serve` returns `logprobs: k` for generated tokens only and ignores `echo`, so the first
pass cannot compute an independent PPL. Phase 1 therefore reports PPL from the requester's
`amafloat-run` on a fixed corpus, labelled as the implementation's own check -- a self-report, not
a measurement by this harness.

The requester offered to add `echo=true` + `max_tokens=0` to `amafloat-serve`. Accepted, and it is
the better path: when that commit lands, inferlab computes PPL through its own scorer and publishes
it as a second row, pinned to the commit that adds it. Two PPL rows from two different scorers is
more informative than one, not less, as long as each says which scorer produced it.

### Pre-registered expectation

At 8-9B on a 32 GB card, BF16 already fits, so `--hz` may be neutral or slower; the expected win is
VRAM headroom and the 35B host-RAM case. A negative decode delta on the small models is a valid
result and will be published as such. No best-of-N, no dropping the run that looks bad.

### Open questions for the requester

- Which corpus for `amafloat-run` PPL, so the number is comparable to the published table. Default
  unless the requester objects: WikiText-2 test, 1024 tokens, via `scripts/benchmark.py --ppl`.
- Should the `--mtp` speculative pass be run as a second, separately labelled row?

### Status log

- 2026-12-16: protocol written; requester questions open; no measured row yet.
- 2026-12-18: requester answered both questions. Revisions pinned and resolved; `AMAF_PTX_ARCH=120`
  with CUDA 12.8+ recorded; prompt logprobs confirmed unsupported, `echo` follow-up accepted.
  Found that the pinned commit is 18 commits behind master, including GEMV and speculator work, and
  asked whether to re-pin.
- 2026-12-19: re-pin resolved -- pin latest master on run day. Master is `d710fa3`, CI 5/5 green.
  `echo` is not in `amafloat-serve` at that commit, so the independent PPL row still waits on the
  change the requester offered.
