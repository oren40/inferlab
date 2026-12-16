# Community reports: Inkling-2-Mini on RTX 5090

> **These are not inferlab measurements.** Every row is a third-party report, linked at its
> source, and none of it enters [RESULTS.md](RESULTS.md). Engines, quants, context lengths and
> token-accounting conventions differ, so this is a set of priors -- not a baseline this harness
> measured, and not a leaderboard.

Collected 2026-11-28; the four RTX 5090 figures re-checked against their sources 2026-12-16. Model:
Inkling-2-Mini 26B-A3.4B (26.4B total, 3.4B active). All rows in the first table are a single
RTX 5090, 32 GB.

## Why this page exists

`docs/RESULTS.md` has no first-party GPU rows yet; the harness validation run lives in
[VALIDATION.md](VALIDATION.md) -- so the honest answer to "what should a 5090 run look like?" is a
range, not a number. Publishing
that range with sources is more useful than publishing one unattributed figure -- and it makes the
first real GPU run falsifiable: either it lands where the community says it should, or the config
is wrong, or the community is.

This page is also a demonstration of the repo's rule. A number without its config is not a
measurement; it is a rumour with a decimal point.

![Third-party RTX 5090 decode throughput for Inkling-2-Mini](https://raw.githubusercontent.com/oren40/inferlab/main/docs/assets/community-5090-spread.svg)

*Third-party reports only. The shaded band is the pre-registered range for the first inferlab run,
not a target and not a result.*

## The same model, the same card: 88 to 358 tok/s

| Source | Engine / build | Quant | Context | n | Decode (tok/s) | Prefill (tok/s) | TTFT | Peak VRAM | Caveat |
|---|---|---|---|---|---|---|---|---|---|
| [llamaperf, plain run](https://llamaperf.com/model/inkling-2-mini) | not stated | 4-bit | -- | 1 | **88.0** | 1,284.4 | -- | -- | Plain run: one request, no speculative decoding, whole model resident |
| [llamaperf, Blender agent loop](https://llamaperf.com/report/6a2dc834-2521-423d-82a8-566a5b3f3fe6) | llama.cpp b12810 | AD-Q6_K GGUF | -- | 1 per quant | **101.0** | -- | -- | -- | Autonomous scene build with up to 6 self-repairs; AD-Q4_K 105, AD-Q5_K 105, Q8_0 97. Author: "results may be luck" |
| [llm-bench.io](https://llm-bench.io/benchmarks/cmwsrlji800zq01lmvi1k9o8m) | llama.cpp basalt 0.5.6 | not stated | 262,144 | 1 | **357.9** | 7,167.4 | 84 ms | 24.1 GB | Quant and speculative-decoding state not reported; one run |
| [Runpod, vendor-run](https://www.runpod.io/blog/inkling-2-mini-on-runpod) | vLLM, native weights | NVFP4 / MXFP8 | 120k | 15 | **169.3** | -- | -- | -- | Median of 15 requests (5 prompts x 3 runs), one at a time. Vendor, not community |

**357.9 / 88.0 = 4.1x.** Same model, same GPU. None of these numbers is necessarily wrong. They are
not the same measurement.

## What the spread is made of

- **88 -> 169 is the engine and the weights.** 4-bit GGUF on llama.cpp versus native NVFP4/MXFP8
  on vLLM. The vendor's own comparison on an RTX PRO 4500 found native vLLM about 1.5x faster
  than a 4-bit GGUF on llama.cpp, which is the same direction.
- **88 -> 101 is the workload.** The 101 tok/s run is an agent loop that generates long scenes;
  the 88 tok/s row is a plain single-request run. llamaperf explicitly says to read the 101 beside
  the plain medians, not as one of them.
- **357.9 cannot be compared as described.** The run does not state its quant, and does not say
  whether speculative decoding or MTP was on. Both change decode throughput by multiples. It is a
  real observation, but not a config anyone can re-run from the page.
- **Peak is not average.** The aggregator's model page lists 20 runs across 7 GPUs: 357.9 tok/s is
  the peak, and the average across that mixed set is **74.4 tok/s** (average output 32,137 tokens
  over 9m13s). The peak is a 5090 observation; 74.4 is not a 5090 average. A peak drawn from a
  mixed population is not a typical number -- which is the point.
- **Every row is a single run per configuration** (the Blender report ran each of four quants
  once) except the vendor's median-of-15. None reports p50/p95 over repeated identical runs, so
  none of them is a distribution.

## What it costs per token

The vendor also priced the same vLLM 32 GB template on two cards (Secure Cloud list rates,
2026-11-24). Cost per million output tokens is the vendor's own arithmetic, reproduced here:

| GPU | $/hour | Decode (tok/s) | $ per 1M output tokens |
|---|---|---|---|
| RTX PRO 4500 32 GB | 0.72 | 106.8 | 1.87 |
| RTX 5090 32 GB | 1.39 | 169.3 | 2.28 |

The 5090 costs 1.9x more per hour and returns 1.6x the throughput, so its tokens are 22% more
expensive. It is the faster card; the 4500 is the cheaper token. "Which GPU" has no answer without
"for which workload, at what utilization" -- which is the measurement this repo exists to run.

## The tail is part of the distribution

A median without a failure rate is not a reliability number. The same aggregators also carry:

- [5.0 tok/s on an IQ4_XS quant](https://llamaperf.com/report/9d43dd8d-7619-4ba0-af85-e5ac6889e160):
  the report describes a run that looped for five hours without completing a prompt.
- [A llama.cpp build regression](https://llamaperf.com/report/918818d6-81b4-4306-aa94-4767bf0454d6):
  on an RX 7900 XTX, the report's llama.cpp b12722 run gave 42.9 tok/s while a newer llama.cpp
  build gave **7.6 tok/s** on the same card. The report quotes the older build for that reason.

That is why the build hash, the quant, the KV dtype and `finish_reason` belong in the table. A
config that is 5.6x slower because of a bad build is not a property of the model, and a run that
never finishes is not a throughput sample.

## What these numbers cannot establish

- **Nothing about quality.** Only llm-bench.io reports a judged score (85.8 overall, 81.6 code),
  and it is an LLM judge, not a paired accuracy or perplexity delta against BF16.
- **Nothing about a fixed workload.** Prompt sets, output lengths and token accounting are all
  different. "tok/s" here means whatever each tool counted.
- **Nothing about the population.** Reports are self-selected. Interesting and fast runs are
  over-represented; the 5 tok/s run is the visible tail, and the invisible tail is larger.
- **Nothing about a baseline.** There is no shared control, no warmup policy, no repeated-run
  interval. These are observations, not an experiment.

## Selected reports on other hardware

Not comparable to the 5090 rows, or to each other. Included because they show the same pattern.

| Hardware | Engine / quant | Decode (tok/s) | Note |
|---|---|---|---|
| RTX PRO 6000 96 GB | llama.cpp, 4-bit, plain | 131.6 | llamaperf plain, 1 run |
| RTX PRO 6000 96 GB | SGLang, native, speculative decoding | 180 (268 on code) | Vendor-run, median of 15 |
| RTX 3090 Ti 24 GB | 4-bit, plain | 131.0 | llamaperf plain, 1 run |
| Radeon AI PRO R9700 32 GB | Strata, SQ-20 | 70.9 single stream; **131.8 aggregate at 8** | 16.5 tok/s per agent, 657 ms median TTFT |
| 2x RTX 5070 Ti | Basalt, 262k context | 160-230 | Multi-GPU, a range rather than a median |

The R9700 row is the one worth keeping: 70.9 single-stream becomes 131.8 aggregate at eight
concurrent agents, but only 16.5 tok/s per agent. A single-request number describes a demo; the
concurrency row describes a server.

## What inferlab expects to see (pre-registered)

These are priors, not targets. Written down before the first run so the first run cannot be
quietly reinterpreted afterwards.

A plain greedy vLLM NVFP4 run on a 5090, `chat-short`, concurrency 1, should land **between 80 and
200 tok/s decode**. The anchors are the plain-run median (88.0) and the vendor's native-weight
vLLM number (169.3).

If it lands outside that band, the first explanation to check is configuration, not the model:

- **above 250 tok/s** -- check for speculative decoding, MTP, a smaller quant, or a very short
  generation. Label the row accordingly; do not compare it to a plain run.
- **200-250 tok/s** -- plausible for native weights with short outputs. Record the output length
  and token source before comparing it to the 88 tok/s plain run.
- **below 50 tok/s** -- check the build, CPU offload, context length and `finish_reason` before
  blaming the engine or the weights.

Either way the row is published with its config. A surprising number is a finding, not a reason to
re-run until it looks better.

## Add a report

- **Have a measurement?** Open a
  [community report](https://github.com/oren40/inferlab/issues/new?template=community-report.yml)
  with the engine build, quant, KV dtype, context, concurrency, run count and a link to the raw
  log. Incomplete reports are accepted and labelled as such; nothing is edited silently.
- **Ran `inferlab bench`?** Open a PR with the JSON in `results/`. That path goes through
  `inferlab report`, not through this page, and it lands in `RESULTS.md` with its provenance.

## Sources

All links opened 2026-11-28; the four RTX 5090 figures re-checked 2026-12-16.

- llamaperf, Inkling 2 Mini model page (122 reports): <https://llamaperf.com/model/inkling-2-mini>
- llamaperf, RTX 5090 Blender-loop report: <https://llamaperf.com/report/6a2dc834-2521-423d-82a8-566a5b3f3fe6>
- llamaperf, 5 tok/s IQ4_XS report: <https://llamaperf.com/report/9d43dd8d-7619-4ba0-af85-e5ac6889e160>
- llamaperf, RX 7900 XTX build-regression report: <https://llamaperf.com/report/918818d6-81b4-4306-aa94-4767bf0454d6>
- llamaperf, R9700 concurrency report: <https://llamaperf.com/report/9ede33ed-5509-494b-9319-6f24702a1312>
- llamaperf, 2x RTX 5070 Ti report: <https://llamaperf.com/report/8f363c15-2d8c-4b7d-9ea5-8d2e174bb1f9>
- llm-bench.io, RTX 5090 run: <https://llm-bench.io/benchmarks/cmwsrlji800zq01lmvi1k9o8m>
- llm-bench.io, model aggregate (20 runs, 7 GPUs): <https://llm-bench.io/models/inkling-2-mini>
- Runpod, vendor benchmark: <https://www.runpod.io/blog/inkling-2-mini-on-runpod>

Pages change. If a number here no longer matches its source, the source wins; open an issue and it
will be corrected with the diff visible.
