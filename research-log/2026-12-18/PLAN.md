# PLAN — Night 3 (18 Dec 2026): are the soft directions just coordinate changes?

Written before any code ran.

## Question
Night 2 found the balanced metric reacts to ~17 of 60 random coefficient directions. 25 of the 126
complex coefficient directions only change coordinates (z -> z + eps M z, M in gl(5); one of them is
the overall scale). Those do not change the manifold. Is the soft/stiff split just "coordinate change
vs real shape change"?

## Method (k=3, 120k points, step 0.15, common random lines; same code as night 2)
- Build the 25-dim complex coordinate subspace G: delta P = sum_ij M_ij z_j dP/dz_i, as coefficient vectors.
- A: decompose night 2's top, second and bottom directions into G and its orthogonal complement.
- B: 60 new random directions projected onto G-perp (true shape changes only). Participation ratio,
  directions for 90%, top-vs-bottom penalty test at eps 0.2 (both signs), as night 2.
- C (sanity / null): 6 directions inside G. The own-metric sigma there must equal the base's
  (0.211 +- 0.003), since the manifold is the same; the zero-shot penalty measures only how
  coordinate-dependent the stored metric is.

## Thresholds (fixed now)
- "Soft = gauge" if the bottom direction of night 2 has > 50% of its squared norm in G and the
  G-perp-only effective dimension rises to > 30 (roughly isotropic among true shape changes).
- "Lopsidedness is real" if, with G removed, the top/bottom excess-penalty ratio stays > 4 and PR < 30.
- Otherwise: mixed, reported as such.
