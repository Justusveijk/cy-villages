# Night 3 — 18 Dec 2026

**Result: "Lopsidedness is real" (threshold in PLAN.md met). The soft directions are not coordinate
changes. Bonus: pure coordinate changes cost as much as a random real shape change.**
Runs by Claude (AI), 4-core CPU, k=3 balanced metric on quintics, same setup as night 2.

## A. Night 2's directions, split
The 25 coordinate-change directions (z -> z + eps M z) span exactly 25 complex dimensions (rank
check passed). A random direction puts 0.197 of its weight there (expected 25/126 = 0.198).
- night 2's softest direction: 0.18 in coordinate changes (same as random). **Soft is not gauge.**
- stiffest and second: 0.28 and 0.29 (somewhat enriched).
- Across the 60 directions, coordinate-change weight correlates with response size (r = 0.33).

## B. True shape changes only (60 new directions with coordinate changes projected out)
Participation ratio 19.0, 29 directions for 90% (night 2, all directions: 17.2 and 26; isotropic
reference 57 and 52). Penalty at distance 0.2:

| direction | zero-shot penalty (+, -) |
|---|---|
| stiffest | 1.28, 1.19 |
| softest | 1.015, 1.035 |
| random | 1.09, 1.14 |

Top/bottom excess ratio about 9 (threshold 4), PR below 30: the lopsided shape survives removing
coordinate changes.

## C. Null / sanity: pure coordinate changes
Own-metric sigma on 6 coordinate-changed shapes: 0.209-0.212 (base 0.211 +- 0.003). Passed: same
manifold, same accuracy.
But the zero-shot penalty there is 1.11-1.21, as large as a random true shape change. The stored
metric (h in a fixed monomial basis) depends on the coordinates, so part of what a "village" spans in
raw coefficient space is the same manifold written differently.

## What it says
1. Villages are genuinely lopsided in the directions that change the manifold: about 20-30 stiff
   directions out of 101, with a ~9x spread in sensitivity.
2. **Practical suggestion for cy-villages:** put every recipe in a canonical coordinate form before
   routing and training (fix the coordinate freedom, PGL(3)xPGL(3) for the bicubic, 16 dimensions).
   Otherwise the specialist and router spend accuracy on coordinate changes that are not new shapes.
   This is cheap to try once a GPU is back. Untested on the networks.
3. Measuring village size in coefficient distance mixes the two effects. A distance that ignores
   coordinate changes (Weil-Petersson is the standard one, open item 5) would be cleaner. This result
   is a concrete argument for doing that.

## Limits
Classical method, k=3, one base, 60 sampled directions out of 101. Coordinate changes are applied to
first order (straight-line step), so the 0.2 steps along them are only approximately the same manifold;
the own-sigma check says the approximation is fine.

## Trials
One run each for A, B, C. No changes to the plan.
