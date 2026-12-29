# Night 13 — 28 Dec 2026

**Result: a verified Z3xZ3-invariant bicubic family with exactly 11 moduli, acting freely.** This is
the (2,11) manifold of Candelas-Davies (0809.4681), and the family where the repo's Yukawa step
(open item 7) lives. By Claude (AI); code `scripts/z3z3.py`.

> **Correction (29 Dec):** the generators below are wrong (bug in `act()`); the family is invariant
> under a conjugate Z3xZ3 instead, and freeness was redone on that group and holds. See 2026-12-29/LOG.md.

## Source check
The explicit generators were not in the parts of 0809.4681 (both halves of the HTML) or 1010.1878
that I could read. So I built the standard candidate and checked it myself:
  g1: x_i -> x_{i+1}, y_i -> y_{i+1};   g2: x_i -> w^i x_i, y_i -> w^{a i} y_i,  w = e^{2 pi i/3}, a = 1 or 2.

## Checks (all fixed in PLAN.md)
1. **Moduli count.** Invariant cubics: 12-dimensional (the other 8 character sectors have 11), so the
   quotient has 12 - 1 = 11 complex-structure moduli, matching h21 = 11. Same for a = 1 and a = 2.
   Consistency: Euler number of the bicubic -162 / 9 = -18 = 2(h11 - h21) = 2(2 - 11). Matches.
2. **Freeness.** Each of the 8 non-identity elements has 9 isolated fixed points in P2xP2. On 5 random
   invariant bicubics, |P| at those 72 points is at least 9e-3 (a=2) and 1.7e-2 (a=1), far above
   round-off: no fixed point lies on X. Passed.
3. **Smoothness spot-check.** On 20k sampled points of a random invariant X, the largest partial
   derivative never drops below 0.05. No sign of a singularity (a spot check, not a proof).

## What it opens
The invariant family is 11-dimensional (22 real). Night 7's estimate for tiling it was 10^4-10^11
villages; the invariant-only directions can now be sampled directly to measure lopsidedness there,
and the same family is what a Yukawa comparison (warm-started vs scratch metric) needs.

## Limits
Generators reconstructed, not copied from the paper; checks 1-2 are exact up to round-off, check 3 is
sampling only.
