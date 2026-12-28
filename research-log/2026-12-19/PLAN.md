# PLAN — Night 4 (19 Dec 2026): is the stiff subspace shared across base shapes?

Written before any code ran.

## Question
Nights 2-3: around one base quintic, the balanced metric reacts strongly to ~20 directions of true
shape change and weakly to the rest. If the same input directions are stiff around other bases, one
anisotropic tiling rule works everywhere. If not, every village needs its own shape.

## Method (k=3, 120k points, step 0.15, common random lines, coordinate changes projected out per base)
- Bases: c0 = recipe(0) (night 3), c1 = recipe(1), c2 = recipe(2). Same 60 raw random directions for
  each base, projected onto that base's true-shape subspace.
- For each base b: responses R_b (60 x 1225), Gram K_b = R_b R_b^T (60 x 60), top-m eigenvectors (m = 10)
  = which combinations of the 60 inputs are stiff.
- Overlap(a,b) = mean squared cosine of the principal angles between top-10 subspaces (1 = identical,
  10/60 = 0.17 expected for unrelated random subspaces).
- Ceiling: c0 again with a second line set (seed 12) gives the best overlap noise allows.

## Thresholds (fixed now)
- "Shared" if every cross-base overlap is > 0.6 AND at least 70% of the ceiling.
- "Base-specific" if cross-base overlaps are < 0.3.
- Otherwise "partly shared".
