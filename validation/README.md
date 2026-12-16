# Validation runs

These JSON files are **not benchmark results**. They are real runs of the harness kept to prove it
works end to end against a live server. They are deliberately outside `results/`, so
`inferlab report results/` cannot promote them into [docs/RESULTS.md](../docs/RESULTS.md).

The write-up, hardware and limits: [docs/VALIDATION.md](../docs/VALIDATION.md).

| File | What it is |
|---|---|
| `llamacpp-cpu-i3-7020u.json` | llama.cpp + SmolLM2-135M Q4_K_M on a 2-core i3-7020U, `chat-short`, concurrency 1 |
