# Claims audit: Inkling-2-Mini "Prime" LoRA (v3)

> **Status:** audit of a *published* eval. No GPU run by this project yet - the
> reproduction protocol at the end is pre-registered, not results. Audit date: 2026-11-28.

A benchmark claim is an input, not evidence. This audit takes the released numbers, states
exactly what they support, and freezes the protocol we will run to reproduce them. It is the
same standard [METHODOLOGY.md](METHODOLOGY.md) applies to our own numbers.

## Sources

- Model card: <https://thinkingmachines.ai/model-card/inkling-2-mini/>
- Prime LoRA + eval table: <https://huggingface.co/nokeepai/Inkling-2-Mini-Prime>
- Unbound v3 (uncensored variant): <https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound>
- Release thread: <https://www.reddit.com/r/LocalLLaMA/comments/1y6tjly/>

## The claim

The release reports, for the Prime LoRA applied to Inkling-2-Mini:

- debugging task completion: **73.3% -> 100%**
- **up to 3x faster** everyday responses
- significantly fewer tokens spent on internal reasoning
- no meaningful regression on general knowledge and coding benchmarks

## What was actually released

| Item | Value |
|---|---|
| Debugging task set | **15 tasks**, same set before and after |
| Solved before / after | 11/15 -> 15/15 |
| Median thinking tokens | 344 -> 184 |
| Median response latency | 161.7 s -> 52.5 s |
| MMLU (2,000 questions) | 87.2% [85.6, 88.5] |
| Sensitive-request eval | 1,100 requests, refusal rates reported |

Two facts about the artifacts matter for anyone quoting this:

1. **Unbound v3 is the uncensored variant.** The same LoRA applied to the original model is
   released as **Prime**. They are not interchangeable in a professional deployment.
2. The 100% is **15 out of 15**, not a rate over a large held-out set.

## Audit 1: the debugging delta

```
$ python scripts/claims_audit.py
Paired eval: n = 15
  before: 11/15 = 73.3%   Wilson 95% CI [48.0%, 89.1%]
  after:  15/15 = 100.0%  Wilson 95% CI [79.6%, 100.0%]

Discordant pairs (same task set):
  fail -> pass: 4
  pass -> fail: 0

Exact McNemar (b=4, c=0):
  one-sided p = 0.0625
  two-sided p = 0.1250
  significant at alpha=0.05: no

With zero regressions, 6 flips would be needed for two-sided p < 0.05
(this release has 4).

Thinking tokens: 344 -> 184  (46.5% fewer)
Median latency: 161.7s -> 52.5s  (3.08x faster)
```

The release's own interval for 15/15, `[79.6, 100.0]`, matches the Wilson 95% CI exactly. That
interval is the honest summary: **the data is consistent with anything from ~80% to 100%** on
this task distribution.

**What the data supports:** on these 15 tasks, four more were solved after the LoRA, with zero
regressions. That is a real, directionally consistent signal.

**What it does not support:** "100% debugging capability", or generalization to other debugging
tasks. Four flips is a small number of events; exact McNemar gives p = 0.125 (two-sided).
Under the same zero-regression pattern, six flips would clear p < 0.05. This release is two
flips short of that bar - not a refutation, a sample-size statement.

## Audit 2: "3x faster"

3.08x is correct arithmetic on the released medians (161.7 s -> 52.5 s). The scope is the
**debugging eval**, not "everyday responses". No variance, no p95, and no per-task distribution
are published, so it is not possible to separate model speed from harness timeouts, prompt
differences, or a handful of extreme outliers. A median alone cannot distinguish "consistently
3x faster" from "one pathological loop stopped happening".

## Audit 3: "no meaningful regression"

Supported for **MMLU** (87.2%, CI [85.6, 88.5]). The release does **not** publish a coding
benchmark with numbers, so the coding half of the claim cannot be checked from the release. This matters because a LoRA that shortens reasoning is
exactly the kind of change that can hurt multi-step code generation first.

## Audit 4: thinking-token efficiency

344 -> 184 median thinking tokens is a 46.5% reduction, and it is the most interesting number
in the release. But a median with no distribution has a known failure mode: a model that gives
up on hard tasks also spends fewer thinking tokens. The debugging solve rate is the guard
against that interpretation - which is why the two numbers have to be read together, and why
15 tasks is thin evidence for both.

## Verdict

Directionally credible, statistically underpowered. The strongest sentence the released data
supports is:

> On 15 hard debugging tasks, the Prime LoRA solved four more tasks than the base model with
> zero regressions, while using 46.5% fewer median thinking tokens and answering 3.08x faster
> on that eval.

That is a good result. It is not "100% debugging" and it is not "3x faster everyday".

## What would make it conclusive

1. A pre-registered, held-out set of **50+ paired tasks**, not 15.
2. Per-task flips published, so McNemar is computed from data rather than inferred from totals.
3. **Three seeds** at temperature 0 (or a stated sampling policy), reporting variance.
4. Thinking-token **p50 and p95**, not median only.
5. A coding benchmark with numbers, if the coding claim stays.
6. `finish_reason` / truncation reported per sample - a shortened reasoning trace that hits the
   token cap is not a solved task.

## Reproduction protocol (pre-registered)

To be run when GPU access is available. This section is the commitment; results will replace it.

| | |
|---|---|
| Models | Inkling-2-Mini base vs Prime (same quantization, same engine, same revision) |
| Engines | vLLM NVFP4; llama.cpp Q4_K_M |
| Hardware | 1x RTX 5090 32 GB (or the nearest available; recorded per run) |
| Tasks | the released 15, plus a held-out 50-task set frozen before the run |
| Metrics | solve rate, thinking tokens p50/p95, TTFT p50/p95, decode tok/s, end-to-end latency, peak VRAM |
| Guardrail | `finish_reason` recorded per sample; truncated samples reported, never averaged in |
| Statistics | paired McNemar + Wilson 95% CI; per-task flips published |
| Reporting | both models, both engines, all tasks - no cherry-picked subset |

The point is not to win an argument with the release. It is to answer the question the release
raises and does not settle: **how much of the thinking was useful?**

## Reproduce this audit

No GPU, no dependencies:

```bash
python scripts/claims_audit.py
```

Change the inputs for any paired eval:

```bash
python scripts/claims_audit.py --before 44 --after 50 --n 50
python scripts/claims_audit.py --before 44 --after 50 --n 50 --b 6 --c 0
```
