# Night 4 — 19 Dec 2026

**Result: PARTLY SHARED (by the thresholds in PLAN.md).** Around three unrelated base quintics the
metric is equally lopsided, and the sensitive directions overlap well above chance, but far from fully.
Runs by Claude (AI), 4-core CPU, k=3 balanced metric, coordinate changes removed per base.

## Numbers
| | response per shape | effective dimension (PR) |
|---|---|---|
| base 0, line set 11 | 0.417 | 19.0 |
| base 0, line set 12 (repeat) | 0.416 | 19.3 |
| base 1 | 0.438 | 17.9 |
| base 2 | 0.384 | 19.4 |

Overlap of the 10 stiffest input combinations (mean squared cosine of principal angles):

| pair | overlap |
|---|---|
| base 0 vs itself, other line set (ceiling) | 0.990 |
| base 0 vs base 1 | 0.457 |
| base 0 vs base 2 | 0.417 |
| base 1 vs base 2 | 0.430 |
| two random 10-dim subspaces of 60 | 0.167 |

Correlation of per-direction response size: 0.99 same base, 0.15-0.29 across bases.

## What it says
1. **Lopsidedness is generic.** All three bases react to about 18-19 effective directions out of 60.
2. **The sensitive directions are only partly the same.** Across bases (which are far apart: random
   unit vectors) the stiff subspaces share a bit under half their weight, 2.6x chance. The repeat with
   another point set gives 0.99, so the difference is real, not noise.
3. For tiling this means: a shared rule captures part of the shape, but each village's own long and
   short axes differ. A practical scheme would be a common rule refined per village, e.g. estimate
   each village's stiff directions cheaply (classical k=3 run, a few minutes on CPU) before placing
   neighbours.

## Boring explanations
- Part of the shared component may come from which monomials a direction loads on (some monomials
  matter for degree-3 sections at any base), rather than from deep geometry. Not tested.
- Bases are far apart. Nearby bases (e.g. village centres 0.3 apart) should share more; not measured.
- Still the classical method at k=3, quintic.

## Trials
One run per base plus one repeat. Night 3's base-0 responses were reused (same code, same seeds).
