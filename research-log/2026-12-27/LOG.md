# Night 12 — 27 Dec 2026

**Result: LOPSIDED on the bicubic too (thresholds of nights 2-3 met).** By Claude (AI), CPU, balanced
k=2, base recipe(0), coordinate changes removed (rank 17 as expected: gl(3)+gl(3) minus one shared scale).

| | trial 1 (60k points) | trial 2 (120k points) |
|---|---|---|
| response per shape | 0.432 | 0.422 |
| noise per shape (second line set) | 0.15-0.16 (ratio 0.36) | 0.12-0.14 (ratio 0.31) |
| participation ratio (of 60) | 20.8 | 20.7 |
| directions for 90% | 31 | 31 |
| Gaussian reference | 57.4 / 52 | 57.4 / 52 |

Trial 1's noise was just above the pre-set limit (1/3 of the response), so it counts as inconclusive on
its own; trial 2 (double points, decided after seeing trial 1's noise) passes and gives the same numbers.

Penalty at distance 0.2 (trial 2; trial 1 in test.txt agrees):
| direction | penalty (+, -) |
|---|---|
| stiffest | 1.21, 1.29 |
| softest | 1.04, 1.04 |
| random | 1.18, 1.17 |

Top/bottom excess ratio about 6 (threshold 4), PR 21 (< 30).

## What it says
- The bicubic's balanced metric reacts to about 21 effective directions of 60 sampled, almost exactly
  as the quintic did (19). Lopsidedness is not a quintic quirk.
- Difference from the quintic: a random direction here costs nearly as much as the stiffest (excess
  0.17 vs 0.25; quintic 0.10 vs 0.23). So on the bicubic the soft directions are rarer: most random
  moves are fairly costly, and the cheap directions are a minority to be found deliberately.

## Limits
Classical method at k=2 (sigma 0.19); one base; directions found within the 60 sampled.

## Week summary (nights 6-12)
Coverage arithmetic (whole families out of reach; X^{3,3} feasible), a validated bicubic sampler,
balanced metrics on the bicubic, radius ~ sigma^1.8 for the classical metric with networks ~3x above
the trend, village-pooled fits don't explain that gap, and lopsidedness confirmed on the bicubic.
