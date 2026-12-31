# Night 16 — 31 Dec 2026

**Result: better accuracy shrinks villages inside the Z3xZ3 family about as night 10's trend says,
and the soft directions shrink fastest. One accuracy step (k=2 -> k=3, sigma 0.19 -> 0.11) raises the
covering count from ~10^2 to ~10^7.** By Claude (AI), CPU. Plan: PLAN.md (written first). Code:
`scripts/k3_inv.py`, `scripts/coverage_k3.py`.

## Reproducibility bug found and fixed first
The invariant basis (`z3z3.inv_basis`) is an SVD of a projector with 12 equal singular values, so the
basis vectors LAPACK returns depend on the threading setting. The random base c0 = basis x (seeded
coefficients) was therefore a different shape in a process started with OMP_NUM_THREADS=1. Caught
because night 14's cached base metric scored sigma 0.405 on such a process instead of 0.189.
Nights 14-15 are unaffected (every one of their processes ran with the same default threading; base 0
and base 1 cached metrics re-score 0.189 and 0.221 on their shapes). Fix: the bases are now frozen to
`2026-12-29/basis_b{0,1}.npz`, written by a default-threading process and loaded everywhere;
checked to give 0.189 under both settings.

## Checks (fixed in PLAN)
k=3 base: sigma 0.115 (k=2: 0.189), 10 iterations, a different start converges to the same h
(difference 6e-5). Night 9's singular-matrix symptom (2 iterations) absent; every run took 9-10.
Base re-scored on an unseen validation set: 0.113.

## Penalties (zero-shot / own, validation 30k)
| direction | distance 0.1 / 0.2 / 0.4 / 0.8 | radius at 1.5 | k=2 radius (night 15) | ratio |
|---|---|---|---|---|
| 0, stiffest | 1.43 / 2.35 / 3.26 / 4.50 | 0.106 | 0.237 | 0.45 |
| 8, middle | 1.12 / 1.35 / 1.89 / 2.94 | 0.244 | 0.724 | 0.34 |

Trend prediction (sigma ratio 0.608)^1.8 = 0.41. Direction 0's ratio 0.45 is within the plan's factor
1.3: **the trend holds inside the family.** As exponents: 1.6 (stiffest) and 2.2 (middle).

## Count (coverage_k3.txt; directions 0-4 scaled by direction 0's ratio, 5-21 by direction 8's)
| accuracy | count | directions needing more than one village |
|---|---|---|
| k=2, sigma 0.19 (night 15) | 10^1.9 | 8 of 22 |
| k=3, sigma 0.11 (rescaled) | 10^7.2 | 18 of 22 |
| sigma 0.045, classical trend (extrapolated) | 10^25 | 22 |
| same, if networks keep night 10's ~3x radius bonus | ~10^15 | 22 |

## What it means
- The soft directions shrink faster than the stiff one (exponent 2.2 vs 1.6), so with accuracy the
  slab gets rounder (stiff/soft radius ratio 0.33 at k=2, 0.43 at k=3). Lopsidedness helps most at
  low accuracy.
- The covering count is driven by the accuracy target far more than by the dimension: 10^2 at
  sigma 0.19, 10^7 at 0.11. For the report: quote a count only with its sigma, and pick the sigma the
  physics needs (the Yukawa thread's tolerance) before promising "an atlas".
- Night 15's ~10^11 guess at network accuracy was too optimistic for the classical method; whether
  networks beat it depends on their radius inside this family, which needs the GPU.

## Limits
Two directions measured at k=3, the other 20 rescaled; base 0 only; extrapolation beyond k=3 assumes
the exponents stay fixed; k >= 4 needs a proper quotient basis.

## Addendum: counts at the accuracy physics needs
The precision-gap thread (PR 6, folder requirement/, 25 Dec; a different manifold, the tetra-quadric of
2402.01615) found quark masses within 1% of the finest metric at sigma ~0.08 and within 0.25% at ~0.02;
arXiv 2611.21751 reports realistic quark masses at sigma 0.0215. Not re-checked tonight. Using night
16's exponents (classical trend), and night 10's ~3x network radius bonus as a rough second column:
| sigma | classical trend | with network bonus |
|---|---|---|
| 0.08 | 10^14 | 10^3 |
| 0.05 | 10^23 | 10^13 |
| 0.02 | 10^41 | 10^31 |
So a few thousand network villages could cover the family only at the loose end (1% masses), and only
if the networks keep their 3x bonus inside this family (untested, GPU). At sigma 0.02 no tiling of the
whole family is feasible; targeted regions or a path through moduli space are the realistic use.
