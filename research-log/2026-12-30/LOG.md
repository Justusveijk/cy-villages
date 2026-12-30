# Night 15 — 30 Dec 2026

**Result: with radii measured inside the 11-modulus Z3xZ3 family, about 10^2 classical villages
(range 10^1 to 10^3) cover it, down from night 7's borrowed guess of 10^4-10^11. The stiff directions
are only partly the same at a second base.** By Claude (AI), CPU, balanced k=2 (sigma ~0.19).
Plan: PLAN.md (written first). Code: `scripts/radius_inv.py`, `scripts/coverage_inv.py`,
`scripts/overlap_inv.py`; `scripts/invariant_width.py` now takes BASE and NPROC.

## Part A: radius along principal directions (base 0)
Penalty (zero-shot sigma / own sigma) at distance 0.1 / 0.2 / 0.4 / 0.8 (radius.txt):
| principal direction (singular value) | penalties | radius at 1.5 |
|---|---|---|
| 0, stiffest (0.62) | 1.09 / 1.44 / 1.70 / 2.07 | 0.24 |
| 2 (0.47) | 1.03 / 1.16 / 1.68 / 2.55 | 0.32 |
| 8 (0.26) | 1.04 / 1.09 / 1.23 / 1.55 | 0.72 |
| 14 (0.15) | 0.98 / 0.99 / 1.05 / 1.26 | > 0.8 |
| 21, softest (0.08) | 1.00 / 0.99 / 1.00 / 1.08 | > 0.8 |

Radius vs singular value: r ~ s^-1.3 (fit through the three finite points). Covering count with
D = 1.4 (coverage.txt):
| penalty threshold | directions needing more than one village | count |
|---|---|---|
| 1.3 | 11 of 22 | 10^3.4 |
| 1.5 (plan's main) | 8 of 22 | 10^1.9 |
| 2.0 | about 8 (radii 0.5-0.7) | about 10^1 |
At 2.0 the plan's log-log fit fails (only two finite points, not ordered), so that row is read off
the measured radii directly: each of the ~8 stiff directions needs at most 1.35 villages.

## Part B: second base (seed 1)
| | 240k points | 480k points |
|---|---|---|
| noise / response | 0.097 / 0.240 = 0.40 -> INCONCLUSIVE | 0.064 / 0.238 = 0.27 -> valid |
| PR of 22, n90 | 8.4, 12 | 8.1, 12 |
| top-2 overlap with base 0 (mean cos^2) | 0.41 | 0.40 |
| top-4 overlap | 0.41 | 0.41 |
Chance: 0.10 +- 0.06 (top-2), 0.20 +- 0.05 (top-4), from 2000 random subspace pairs in the family.
Ceiling (same base, 60k vs 240k): 0.995 (top-2), 0.97 (top-4). The 480k run used 2 workers after
4 workers ran out of memory; the point count was chosen after seeing the 240k noise.
Symmetry sanity at base 1: 0.032 / 0.033 vs line-set difference 0.028. Passed.

## Reading against the plan
- Base 1 is as lopsided as base 0 (PR 8.1 vs 8.5): the thin-slab shape holds across the family.
- Top-2 overlap 0.40 is between 3x chance (0.27) and 0.6: **partly shared**. The single stiffest
  direction largely agrees (cos^2 0.66); the second does not (0.14). Same picture as the quintic
  (night 4: 0.44). So a tiling plan must re-find the stiff directions as it moves, though one
  direction carries over.

## What it means
At classical accuracy the whole physical family is a ~100-village job, not 10^4+. At the networks'
accuracy radii are smaller: if every radius shrinks by night 10's network/classical ratio
(0.088 / 0.40 = 0.22), the count rises to about 10^11. That scaling is a rough assumption (network
lopsidedness inside this family is untested, GPU), so the useful statement is the classical one plus
the warning that accuracy, not dimension, drives the count.

## Limits
k=2 classical metric; radii from one base and five directions plus a fit; distances are coefficient
steps before renormalising (same convention as nights 1-14); D = 1.4 is night 6's diameter mod phase.
