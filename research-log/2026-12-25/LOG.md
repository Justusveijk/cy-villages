# Night 10 — 25 Dec 2026

**Result: for the classical metric, the village radius shrinks roughly like sigma^1.8 as the accuracy
target tightens. The networks keep about 3x more radius than that trend predicts at their accuracy.**
By Claude (AI), CPU, bicubic, base recipe(0). Numbers in `radius_fit.txt`.

## Radius = distance where the zero-shot penalty reaches 1.5 (PLAN.md)
| metric | sigma | radius |
|---|---|---|
| balanced k=1 | 0.295 | > 0.8 (penalty only 1.31 at 0.8) |
| balanced k=2 | 0.189 | 0.40 |
| balanced k=3 | 0.115 | 0.17 |
| networks (README sec. 2) | 0.045 | 0.088 |

Fit on k=2,3 only: radius ~ sigma^1.72, which predicts 0.034 at sigma 0.045.
Sensitivity check (threshold 1.3, chosen after seeing that k=1 never reaches 1.5, so not
pre-registered): radii 0.77 / 0.27 / 0.13, slope 1.86 over three points, predicts 0.021; networks 0.071.

## What it says
1. A tighter accuracy target makes villages much smaller, faster than linearly. Halving sigma cuts the
   classical radius by about 3.3x. For the report: always quote the village radius with the sigma it
   was measured at.
2. The networks transfer better than the classical trend: about 3x the radius at their accuracy.
   This supports night 1's reading that something in network training helps (as does warm-start ending
   *better*, README sec. 3).
3. Boring explanation to rule out first: each specialist was trained on 12 shapes around the base
   (spread 0.05), not on the base alone, so it is already "smeared" over a small region; the classical
   metric is fitted to exactly one shape. A fair comparison would train a specialist on the base shape
   only (GPU), or fit the classical metric to points from 12 shapes (CPU, next).

## Limits
Two (or three) points for the slope; one base; 1-2 shapes per eps; method and normalisation differ.

## Added after the run
Another thread's new network setup (PR 5, 24 Dec) reaches sigma 0.020-0.024 in all four villages.
The classical trend predicts a radius of roughly 0.008-0.013 at that accuracy (threshold 1.5). Its
measured zero-shot radius would be a direct test of the sigma^1.8 trend and of the "networks keep ~3x
more radius" reading. Not measured here.
