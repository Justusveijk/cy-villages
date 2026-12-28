# Night 11 — 26 Dec 2026

**Result: the village training set does not explain the networks' larger radius (ratio 1.03, threshold
for "explains it" was 2).** By Claude (AI), CPU, bicubic, balanced k=3.

## Numbers
Classical metric fitted on 12 shapes (base + 0.05 noise, as the specialists) vs on the base alone.
Sigma on the base: pooled 0.114, single 0.118 (pooling does not hurt the centre).

| eps | own sigma | single-shape penalty | pooled (village) penalty |
|---|---|---|---|
| 0.1 | 0.112 | 1.18 | 1.16 |
| 0.15 | 0.120 | 1.32 | 1.32 |
| 0.2 | 0.114 | 1.69 | 1.62 |

Radius at penalty 1.5: single 0.174 (night 10: 0.17), pooled 0.179. Ratio 1.03.
eps 0.3 was planned but not needed: both cross 1.5 between 0.15 and 0.2.

## What it says
Pooling over a village barely widens the classical metric's reach. So the networks' roughly 3x larger
radius at their accuracy (night 10) is not explained by their training set. It points to the
network and its training, which fits README sec. 3 (warm-start ends *better* than scratch). One
caveat: a balanced metric with 99 sections may simply have less room to "average" than a 4x256 network.

## Limits
One shape per eps, one base, k=3 only. The comparison with the networks is still across method and
accuracy (0.11 vs 0.045); the new network setup at sigma 0.02 is the cleaner test.
