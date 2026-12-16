# Harness validation: one real run, no GPU

> **This is not a benchmark result.** It is a real end-to-end run of the harness on hardware that
> was available, kept to prove the pipeline works against a live server. It is excluded from
> [RESULTS.md](RESULTS.md) by location: the raw JSON lives in `validation/`, not `results/`.
> Nothing in this file is a 5090 number, and nothing here should be quoted as one.

## What ran

| Field | Value |
|---|---|
| Engine | llama.cpp via `llama-cpp-python` 0.2.90 server |
| Model | SmolLM2-135M-Instruct, Q4_K_M GGUF |
| Hardware | Intel Core i3-7020U, 2 cores / 4 threads, Intel HD 620 -- no NVIDIA GPU |
| Workload | `chat-short`, concurrency 1, max 256 output tokens |
| Protocol | 1 warmup + 3 measured runs, temperature 0, greedy |
| Server context | 2,048 tokens, 4 threads, batch 512, chatml |
| Harness commit | `d395422` |
| Raw JSON | [`validation/llamacpp-cpu-i3-7020u.json`](../validation/llamacpp-cpu-i3-7020u.json) |

## What it measured

| Metric | Value |
|---|---|
| TTFT p50 | 44 ms |
| TTFT p95 | 47 ms |
| Decode p50 | 29.8 tok/s |
| Decode p95 | 29.8 tok/s |
| E2E p50 | 29.6 tok/s |
| Measured samples | 3 |
| Failures | 0 |
| Completion | 207 tokens per run, `finish_reason=stop`, no truncation |

The three decode samples were 29.50, 29.82 and 29.84 tok/s -- a spread under 2%.

## What it proves

- The streaming client parses a real OpenAI-compatible server, not the CI mock.
- TTFT, decode throughput and end-to-end throughput are computed from live responses.
- `inferlab report` turns the raw JSON into the table above without hand-editing.
- The harness completes on a machine with no CUDA and no NVIDIA driver.

## What it does not prove

- **Nothing about an RTX 5090.** No vLLM, no NVFP4/FP8, no VRAM, no concurrency above 1.
- **Nothing about quality.** `inferlab quality` was not part of this run; llama.cpp 0.2.90 treats
  `max_tokens=0` as unbounded, so the prompt-scoring path timed out (see README limitations).
- **Nothing comparable to [COMMUNITY-REPORTS.md](COMMUNITY-REPORTS.md).** 29.8 tok/s is a 135M
  model on two laptop cores. The 5090 rows are a different model class on different silicon.
- **Token counts are chunk-counted.** `token_source` is `chunk-count`, not the server's `usage`
  field, so the denominators are as good as the server's stream framing.

## Why it is here instead of in RESULTS.md

A benchmark table that mixes a laptop CPU smoke test with 5090 rows invites the wrong comparison.
The measured table is for runs on the target hardware class; this run is evidence that the
instrument works. Keeping the JSON in `validation/` means `inferlab report results/` can never
quietly promote it back into the measured table.

## Reproduce the shape of the run

```bash
python -m llama_cpp.server --model <SmolLM2-135M-Instruct-Q4_K_M.gguf> \
  --host 127.0.0.1 --port 8001 --n_ctx 2048 --n_threads 4 --n_batch 512 --chat_format chatml

inferlab bench --url http://127.0.0.1:8001 --backend llamacpp-cpu-i3-7020u \
  --engine llama.cpp --workload chat-short --concurrency 1 --runs 3 --warmup 1 \
  --json validation/llamacpp-cpu-i3-7020u.json
```

The `config` block in the JSON is the authoritative record of what actually ran; the commands
above are the shape, not a byte-for-byte transcript.
