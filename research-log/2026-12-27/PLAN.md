# PLAN — Night 12 (27 Dec 2026): lopsidedness on the bicubic

Written before any code ran. Repeats nights 2-3 (quintic) on Justus's family with the validated
sampler (night 8) and balanced metrics (night 9).

## Method
- Base recipe(0); balanced k=2 (36 sections, 36x36 h). 60 random coefficient directions with the
  coordinate-change subspace (gl(3)+gl(3), rank 17 incl. scale) projected out; step 0.15; same random
  lines for every shape; 60k points.
- Noise check: 4 shapes repeated with a second line set.
- Statistics as night 2: participation ratio (PR) and directions for 90%, vs a Gaussian reference;
  penalty at eps 0.2 along the stiffest and softest sampled direction and one random one (both signs).
- True shape directions on the bicubic: 83 (vs 101 on the quintic).

## Reading (fixed now, same thresholds as nights 2-3)
"Lopsided" if top/bottom excess-penalty ratio > 4 and PR < 30 (of 60). "Round" if PR > 45 and ratio < 2.
Otherwise intermediate. Noise must be < 1/3 of the response per shape, else INCONCLUSIVE.
