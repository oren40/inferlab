#!/usr/bin/env python3
"""Audit a paired before/after eval claim from published totals.

Defaults are the Inkling-2-Mini-Unbound v3 release (nokeepai, Nov 2026):
11/15 solved before, 15/15 after (the card reports 73.3% -> 100% on 15 tasks).
For the censored sibling Prime (80% -> 100%): --before 12 --after 15 --n 15
--tokens-before 318 --tokens-after 174 --latency-before 119.9 --latency-after 49.0.

No dependencies. Run:

    python scripts/claims_audit.py
    python scripts/claims_audit.py --before 11 --after 15 --n 15
    python scripts/claims_audit.py --b 4 --c 0

Why this exists: a pass-rate delta is not evidence until you know how many
tasks flipped, in which direction, and whether that is more than chance.
Totals alone identify the discordant pairs only when one side is saturated
(0 or n correct); otherwise pass --b and --c from per-task results.
"""

from __future__ import annotations

import argparse
import math

Z_95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar_exact(b: int, c: int) -> tuple[float, float]:
    """Exact McNemar test. Returns (one-sided p, two-sided p).

    Under H0 the discordant count b is Binomial(b + c, 0.5).
    """
    n = b + c
    if n == 0:
        return 1.0, 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return tail, min(1.0, 2.0 * tail)


def flips_for_significance(alpha: float = 0.05) -> int:
    """Smallest b (with c = 0) whose two-sided exact McNemar p < alpha."""
    for b in range(1, 1000):
        if mcnemar_exact(b, 0)[1] < alpha:
            return b
    raise RuntimeError("unreachable")


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=int, default=11, help="tasks solved before (default: 11)")
    ap.add_argument("--after", type=int, default=15, help="tasks solved after (default: 15)")
    ap.add_argument("--n", type=int, default=15, help="number of paired tasks (default: 15)")
    ap.add_argument("--b", type=int, default=None, help="fail->pass flips (overrides totals)")
    ap.add_argument("--c", type=int, default=None, help="pass->fail flips (overrides totals)")
    ap.add_argument("--tokens-before", type=float, default=344.0, help="median thinking tokens before")
    ap.add_argument("--tokens-after", type=float, default=184.0, help="median thinking tokens after")
    ap.add_argument("--latency-before", type=float, default=161.7, help="seconds per answer before")
    ap.add_argument("--latency-after", type=float, default=52.5, help="seconds per answer after")
    args = ap.parse_args()

    if args.n <= 0:
        ap.error("n must be > 0")
    if not (0 <= args.before <= args.n and 0 <= args.after <= args.n):
        ap.error("before/after must be between 0 and n")

    if args.b is not None or args.c is not None:
        b = args.b if args.b is not None else 0
        c = args.c if args.c is not None else 0
        if b - c != args.after - args.before:
            ap.error("b - c must equal after - before")
    elif args.after == args.n:
        b, c = args.after - args.before, 0
    elif args.before == args.n:
        b, c = 0, args.before - args.after
    else:
        ap.error(
            "totals alone do not identify the discordant pairs when neither side is "
            "saturated; pass --b and --c from the per-task results"
        )

    lo_b, hi_b = wilson(args.before, args.n)
    lo_a, hi_a = wilson(args.after, args.n)
    p_one, p_two = mcnemar_exact(b, c)
    needed = flips_for_significance()

    print(f"Paired eval: n = {args.n}")
    print(f"  before: {args.before}/{args.n} = {pct(args.before / args.n)}   Wilson 95% CI [{pct(lo_b)}, {pct(hi_b)}]")
    print(f"  after:  {args.after}/{args.n} = {pct(args.after / args.n)}  Wilson 95% CI [{pct(lo_a)}, {pct(hi_a)}]")
    print()
    print("Discordant pairs (same task set):")
    print(f"  fail -> pass: {b}")
    print(f"  pass -> fail: {c}")
    print()
    print(f"Exact McNemar (b={b}, c={c}):")
    print(f"  one-sided p = {p_one:.4f}")
    print(f"  two-sided p = {p_two:.4f}")
    print(f"  significant at alpha=0.05: {'yes' if p_two < 0.05 else 'no'}")
    print()
    if c == 0:
        print(f"With zero regressions, {needed} flips would be needed for two-sided p < 0.05")
        print(f"(this eval has {b}).")
        print()

    if args.tokens_before > 0:
        drop = 1.0 - args.tokens_after / args.tokens_before
        print(f"Thinking tokens: {args.tokens_before:g} -> {args.tokens_after:g}  ({pct(drop)} fewer)")
    if args.latency_after > 0:
        speedup = args.latency_before / args.latency_after
        print(f"Median latency: {args.latency_before:g}s -> {args.latency_after:g}s  ({speedup:.2f}x faster)")


if __name__ == "__main__":
    main()
