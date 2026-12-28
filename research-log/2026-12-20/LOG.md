# Night 5 — 20 Dec 2026

**Result: the stiff directions change smoothly with distance; half of the change has happened by a
distance of about 0.4.** Runs by Claude (AI), 4-core CPU, k=3 balanced metric on quintics, identical
setup to night 4. Caches are under 2026-12-19/cache (bases 10-12).

## Overlap of the 10 stiffest input combinations with the original base
| distance from base 0 | overlap | per-direction size correlation | PR |
|---|---|---|---|
| 0 (other point set, night 4) | 0.99 | 0.99 | 19.3 |
| 0.1 | 0.93 | 0.95 | 19.6 |
| 0.3 | 0.77 | 0.79 | 20.3 |
| 0.6 | 0.61 | 0.65 | 19.3 |
| ~1.4 (unrelated bases, night 4) | 0.42-0.46 | 0.15-0.29 | 18-19 |
| chance | 0.17 | 0 | |

Half-way point (overlap 0.72, PLAN.md definition): distance about 0.4 by linear interpolation.
One path, one base: no error bars on the distance.

## What it says
1. **Slope, not cliff, again**, now for the village's *shape* rather than its accuracy: the long and
   short axes rotate gradually as you move.
2. The half-way distance (~0.4) is about the size of a cy-villages village (transfer fades over
   eps 0.2-0.4). So a village's axes are still mostly right for its immediate neighbours, which makes
   a local rule workable: measure the axes once per village, reuse them for the next ring of villages.
3. The effective dimension stays ~19-20 along the whole path.

## Caveat
Qualitative comparison only: quintic vs bicubic, classical metric vs networks. One path in one
direction; another direction could rotate faster.

## Trials
Three new bases on one path, as planned. No changes.

## Week summary (nights 1-5)
Classical-method controls for cy-villages, all on CPU: (1) slope-not-cliff holds without networks,
(2) the penalty for reusing a neighbour grows with accuracy, (3) villages are lopsided (~20 of 101
directions matter, ~9x spread), (4) not because of coordinate changes, though coordinate changes alone
cost as much as a real move, (5) the lopsided axes are partly shared far away and mostly shared within
~0.4. Next step that matters most: test lopsidedness and canonical-form recipes on the real networks (GPU).
