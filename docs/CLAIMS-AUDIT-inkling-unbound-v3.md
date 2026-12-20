# Claims audit: Inkling-2-Mini-Unbound v3

> **Status:** audit of a *published* eval. The reproduction protocol at the end is pre-registered,
> not results; the run is pinned to the harness commit and time it is executed. Audit date: 2026-11-28.

A benchmark claim is an input, not evidence. This audit takes the numbers in the release, states
what they support, and freezes the protocol we will run to reproduce them. It is the same standard
[METHODOLOGY.md](METHODOLOGY.md) applies to our own numbers.

## Sources

- Unbound v3 model card: <https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound>
- Prime (same add-on, censored base): <https://huggingface.co/nokeepai/Inkling-2-Mini-Prime>
- Base model card: <https://thinkingmachines.ai/model-card/inkling-2-mini/>
- Release thread: <https://www.reddit.com/r/LocalLLaMA/comments/1y6tjly/>

## What the release is

Inkling-2-Mini is a 26.4B-parameter MoE with 3.4B active parameters, built as a **looped
transformer**: 12 of its 24 layers run three times per token. Unbound v3 is the uncensored sibling
plus a small RL-trained LoRA (the "Prime" add-on) that targets over-thinking. Prime is the same
add-on applied to the censored base model. They are different deployments; the numbers below are
Unbound v3 unless stated.

The card is more careful than most vendor material: it reports 95% intervals, paired differences,
seed re-runs, and labels results "non-inferior" or "inconclusive" rather than rounding them up.
That is the right way to publish. The audit below checks the *summary* that is circulating against
that card.

## Claim-by-claim

| Claim | What the card reports | Verdict |
|---|---|---|
| Debugging 73.3% -> 100% | 11/15 -> 15/15 on 15 tasks; 73.3% [48.0, 89.1], 100% [79.6, 100.0] | Accurate **as scoped to 15 tasks**. Four tasks flipped, zero regressed. |
| Up to 3x faster everyday responses | 161.7 s -> 52.5 s per answer on 100 everyday prompts, same server | **Supported** (3.08x). "Everyday" is the card's own scope, not a debugging claim. |
| Significantly fewer reasoning tokens | mean 1,061 -> 266; median 344 -> 184; p90 4,048 -> 533; never finished thinking 11.0% -> 2.0% | **Supported**, and it is the strongest result in the release. |
| No regression on general knowledge | MMLU 87.5% -> 87.0%, paired -0.4 pts [-1.4, +0.6], "non-inferior" | **Supported.** |
| No regression on coding | HumanEval + MBPP 97.9% -> 97.1%, -0.7 pts [-2.1, +0.7]; MBPP alone -1.6 pts [-3.5, +0.0]; 3-seed MBPP -0.1 pts [-1.3, +1.2] | **Not supported as stated.** The card labels coding **inconclusive** - the test could not rule out a real loss. |

That last row is the only place the summary outruns the release. The honest phrasing is: *no
coding regression was detected; the test was underpowered to rule one out.*

## The statistics behind "100%"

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
(this eval has 4).

Thinking tokens: 344 -> 184  (46.5% fewer)
Median latency: 161.7s -> 52.5s  (3.08x faster)
```

Both intervals reproduce the card's own numbers exactly, which is a good sign: the release is
using the same Wilson calculation.

Four flips with zero regressions is a real, directionally consistent signal. It is not statistical
proof: exact McNemar gives p = 0.125 (two-sided), and under the same zero-regression pattern six
flips would be needed to clear p < 0.05. The card's own interval says the same thing - **the data
is consistent with anything from ~80% to 100%** on this task distribution. The 100% is a ceiling
on 15 items, not a capability claim, and the card does not make that claim.

## The sibling model is not the same result

For completeness, the same add-on on the censored base (Prime) reports 12/15 -> 15/15 (80% ->
100%), which is **three** flips, not four. Exact McNemar: p = 0.25 (two-sided). The everyday
numbers are also different: 318 -> 174 median thinking tokens and 119.9 s -> 49.0 s (2.45x).
The two models are not interchangeable, even though the LoRA is the same: their baselines,
everyday numbers and coding results all differ.

## Verdict

The release is solid and unusually well documented. The summary circulating around it is accurate
on speed and token efficiency, overstates the coding result, and omits the sample size behind the
100%. The fix is one sentence, not a rejection.

The strongest sentence the released data supports is:

> On 15 hard debugging tasks, Unbound v3 solved four more tasks than v2.1 with zero regressions,
> while using 46.5% fewer median thinking tokens and answering 3.08x faster on everyday prompts.
> General knowledge was non-inferior; coding was inconclusive.

That is a good result. It is not "100% debugging" in general, and it is not "no regression on
coding".

## What would make it conclusive

1. A pre-registered, held-out set of **50+ paired debugging tasks**, not 15.
2. Per-task flips published, so McNemar is computed from data rather than inferred from totals.
3. A coding evaluation sized to rule out a 2-point loss (the current MBPP interval spans 3.5
   points).
4. `finish_reason` / truncation reported per sample - the card already tracks "never finished
   thinking", which is the right instinct.

## Reproduction protocol (pre-registered)

To be run under the pre-registered protocol. This section is the commitment; results will replace
it.

| | |
|---|---|
| Models | base Inkling-2-Mini vs Unbound v3 (and Prime, separately) - same quantization, same engine, same revision |
| Engines | vLLM NVFP4; llama.cpp Q4_K_M |
| Hardware | 1x RTX 5090 32 GB (or nearest available; recorded per run) |
| Tasks | the released 15, plus a held-out 50-task set frozen before the run |
| Metrics | solve rate, thinking tokens p50/p95, TTFT p50/p95, decode tok/s, end-to-end latency, peak VRAM |
| Guardrail | `finish_reason` recorded per sample; truncated samples reported, never averaged in |
| Statistics | paired McNemar + Wilson 95% CI; per-task flips published |
| Reporting | both models, both engines, all tasks - no cherry-picked subset |

The card already ran on a 5090 with SGLang and llama.cpp. The marginal value here is
**independence**: a different harness, a different engine mix, and a held-out task set.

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

Prime instead of Unbound v3:

```bash
python scripts/claims_audit.py --before 12 --after 15 --n 15 \
    --tokens-before 318 --tokens-after 174 --latency-before 119.9 --latency-after 49.0
```
