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
confirmed 2026-12-19; PPL corpus pinned and prompt logprobs landed 2026-12-20; master at `6d7d7d7`
(adds opt-in `--dflash`, no effect on plain greedy decode); no measured row yet.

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
requester cleared the re-pin: **pin the latest commit on master on run day**, and on 2026-12-20
supplied updated model heads. The rule that makes a moving repository harmless: the row states the
SHA that was built, the CUDA and driver versions and `AMAF_PTX_ARCH=120` -- if master moves between
build and run, the row keeps the built SHA, not the newest one.

| Component | Pinned | Verified 2026-12-20 |
|---|---|---|
| AmaFloat | latest master on run day | master `6d7d7d7` (2026-12-20), CI green; 13 commits past `f047fce`, adds opt-in `--dflash` only |
| Qwen3-8B-AmaFloat | `deadc80` (was `987c61b`) | HEAD of the repo; only `README.md` changed, every `.amaf` LFS hash identical |
| Qwen3.5-9B-AmaFloat | `8a62d8a` (was `b35256f`) | HEAD of the repo; only `README.md` changed, every `.amaf` LFS hash identical |
| Qwen4-35B-A3B-AmaFloat | `26d9794` (was `1c64395`) | HEAD of the repo; only `README.md` changed, every `.amaf` LFS hash identical |

Master moved while this was being written: from `d710fa3` to `108ee29` (echo in the server,
chat-template fix, docs -- no decode or prefill changes, as the requester said), then 15 more commits to
`f047fce`, which touch `kernels/fattn.cu`, `kernels/mega.cu`, `fast.rs`, `vkfast.rs`, `llama.rs`,
add new model families and do not leave the kernels unchanged. Not a problem for the pin-on-run-day
rule -- it is why the rule exists.

Later on 2026-12-20 master moved again to `6d7d7d7` (13 commits past `f047fce`), adding DFlash
(`--dflash`), an opt-in draft-model speculative decoder: new `dflash.cu` / `dflash.rs`, layer
captures in `fast.rs`, verify-kernel changes in `mega.cu` and `spec.rs`, plus tests and docs. Per
the requester the new code runs only when `--dflash` is passed, so plain greedy decode does not
enter it, and the drafter exists only for Nanbeige today -- not for the Qwen models in this request.
CI is green on `6d7d7d7` (ci and docs workflows, 6/6 check runs). No effect on Phase 1; the
pin-on-run-day rule still records the built SHA in the row.

Build: no sm_120-specific flags. `build.rs` picks the highest arch `nvcc --list-gpu-arch` reports;
pin it with `AMAF_PTX_ARCH=120`. sm_120 needs CUDA 12.8 or newer: that is the minimum recorded in
the hardware line and the version that goes in the backend label.

Speculative decoding stays off in Phase 1: the comparison is plain greedy decode, and a speculator
would make the `.amaf` variants look better than the weights do. A second, separately labelled pass
with `--mtp` is worth running later, because it is the feature the requester just built -- but it
is not the baseline and will never be merged into it. DFlash (`--dflash`) falls in the same
category: opt-in, no drafter for these Qwen models at `6d7d7d7`, and any future pass with it would
be a separate labelled row too.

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

`amafloat-serve` now returns prompt logprobs: `echo=true`, `logprobs=k`, `max_tokens=0` on
`/v1/completions` returns the prompt's token logprobs (the first is null) and generates nothing.
Landed in `22f66d5`, 2026-12-19 -- so the independent PPL row no longer waits on the requester.
The server scores the prompt one token at a time from an empty cache, the way `amafloat-run --ppl`
does.

**Corpus, pinned:** `wikitext-2-raw/wiki.test.raw` from `wikitext-2-raw-v1`, 1,290,590 bytes,
SHA-256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`
(`wikitext-2-raw-v1.zip` from `ggml-org/ci` on Hugging Face). Downloaded and hashed on 2026-12-20;
this is the file llama.cpp scores. The first 1024 tokens are scored: 1023 predictions.
`scripts/benchmark.py --ppl wikitext2 --ppl-tokens 1024` fetches it and checks the same hash.

Each model gets two PPL numbers from that file, labelled by scorer:

1. inferlab's own scorer against the live server -- independent.
2. `amafloat-run --ppl` (through `scripts/benchmark.py`) -- the implementation's own check.

Equivalence gate: the two scorers must agree on the same file. The requester checked this on
Qwen3-0.6B `--hz` (12.5496 both ways, 2026-12-20); it gets repeated on every Phase 1 model.

Pre-registered: because the weights are bit-identical to BF16, BF16 and `--hz` must give the same
PPL. A difference is a defect, not precision noise. The requester's reference numbers (their
machines, not a 5090): Qwen3-8B `--hz` 6.9200 and Qwen3.5-9B `--hz` 5.5244 on a T4,
Qwen4-35B-A3B 3.9453 on an L40S. A 5090 number far from those is an investigation, not a result.

### Pre-registered expectation

At 8-9B on a 32 GB card, BF16 already fits, so `--hz` may be neutral or slower; the expected win is
VRAM headroom and the 35B host-RAM case. A negative decode delta on the small models is a valid
result and will be published as such. No best-of-N, no dropping the run that looks bad.

### Open questions for the requester

All answered before the run: revisions, build flags, corpus, PPL path, and the `--mtp` separate-row
plan (agreed 2026-12-20). What remains are measurements, not decisions.

### Status log

- 2026-12-16: protocol written; requester questions open; no measured row yet.
- 2026-12-18: requester answered both questions. Revisions pinned and resolved; `AMAF_PTX_ARCH=120`
  with CUDA 12.8+ recorded; prompt logprobs confirmed unsupported, `echo` follow-up accepted.
  Found that the pinned commit is 18 commits behind master, including GEMV and speculator work, and
  asked whether to re-pin.
- 2026-12-19: re-pin resolved -- pin latest master on run day. Master is `d710fa3`, CI 5/5 green.
  `echo` is not in `amafloat-serve` at that commit, so the independent PPL row still waits on the
  change the requester offered.
- 2026-12-20: requester pinned the corpus to the canonical `wiki.test.raw` (the earlier "WikiText-2
  test" file had the right bytes in a different article order, so its first 1024 tokens were not
  comparable); local download reproduces size 1,290,590 and SHA-256 `173c87a5...dd08`. `echo`
  landed at `22f66d5`, so inferlab's scorer can now produce an independent PPL. New model heads are
  README-only -- every `.amaf` LFS hash verified identical. Master is `f047fce`, 22 commits past
  `d710fa3`, and touches kernels again; CI green 7/7. All protocol questions are now closed. Later
  that day master moved to `6d7d7d7` (+13 commits): opt-in `--dflash` (Nanbeige drafter only), plain
  greedy decode path unchanged, CI green. Protocol stands.
