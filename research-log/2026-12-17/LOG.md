# Night 2 — 17 Dec 2026

**Result: INTERMEDIATE (by the thresholds fixed in PLAN.md): villages are strongly lopsided, but not
thin slices.** Runs by Claude (AI), 4-core CPU.

## 1. Night 1 finished: k=4 at eps 0.4 and 0.8
Zero-shot penalty (sigma of base metric / sigma of own metric), mean of 3 shapes:
eps 0.4: 1.73 (k=3: 1.36); eps 0.8: 2.54 (k=3: 1.82). Stranger's metric on an eps-0.1 shape: 3.56
(k=3: 2.40). The penalty grows with k at every eps from 0.1 up, as on night 1.
Note: these 3 eps-0.4 shapes use different point seeds from night 1's one eps-0.4 shape (rep 0: 1.85
then, 1.86 now).

## 2. Reading
Engineering's reduced-basis methods ask how many "basis solutions" span a whole family of solutions
(Kolmogorov n-width). Cohen & DeVore (arXiv 1502.06795, 2015, checked) prove that holomorphic
parameter dependence carries fast width decay over from the parameter set. The CY metric depends
smoothly on complex structure, so the question "how many directions does the family of metrics
really use?" is natural. No CY paper found that measures this.

## 3. Experiment: balls vs slices for the balanced metric (k=3)
60 random directions in coefficient space, shapes at distance 0.15 from the base, same random lines
for every shape ("common random numbers", which cut sampling noise in the differences 2-3x).

| | trial 1 (30k points, step 0.05) | trial 2 (120k points, step 0.15) |
|---|---|---|
| response per shape | 0.165 | 0.48 |
| noise per shape (two line sets) | 0.043 | 0.056 |
| participation ratio | 17.4 | 17.2 |
| directions for 90% of variance | 26 | 26 |
| Gaussian reference (pure isotropy) | 57 / 52 | 57 / 52 |

Both trials agree, so the effective dimension of about 17 of 60 is not set by noise.

Operational test, distance 0.2 along a chosen direction, both signs:

| direction | zero-shot penalty |
|---|---|
| stiffest (top singular vector) | 1.28, 1.39 |
| second | 1.42, 1.41 |
| softest (bottom singular vector) | 1.025, 1.020 |
| random 1 | 1.07, 1.13 |
| random 2 | 1.11, 1.10 |

At the same distance, moving along the softest direction costs about 15x less extra error than the
stiffest one (0.02 vs 0.33 above 1). Random directions sit in between (about 0.10).

## What it says
- **A village is lopsided.** The metric reacts strongly to about 15-25 directions of change and barely
  to the rest. So a village is much longer along most directions than along a few, and a radius
  measured along random directions (as in cy-villages sec. 2) averages over this.
- By the pre-registered rule this is "intermediate", not "slices": the effective dimension (17) is
  above the threshold of 10, though the top/bottom penalty test passed easily.
- Practical consequence for tiling: villages should be placed densely along the stiff directions and
  sparsely along the soft ones. That could cut the number of villages needed by a large factor.

## Boring explanations still open
1. Coordinate changes: 24 of the 126 complex directions only change coordinates (the PGL(5) action),
   not the shape. A soft direction might partly be such a change. Not yet removed. (Next.)
2. The stiff/soft directions were found within the 60 sampled directions only; the full space has 101
   true shape directions, so the real extremes are at least as far apart.
3. Classical method at low accuracy (k=3); the networks may see more directions.

## Trials and changes
Two trials of the width run. Trial 1's noise check had a bug (it compared against a random shape
instead of the base), which made the response look like pure noise; I raised points and step size
(trial 2) before finding the bug. Both trials, re-checked with the fix, give the same answer.

## Next
Remove the PGL(5) coordinate directions and redo the count; then the same test on the bicubic in the
real cy-villages networks once a GPU is available.
