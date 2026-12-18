# Plan: fixed coordinate form for recipes (written 18 Dec 2026, before any network run)

Idea (from nightly log, night 3): a coordinate change (x -> A x, y -> B y on P2 x P2) gives the same
Calabi-Yau but a different recipe. The specialist networks see raw coordinates, so they treat such a
change as a new shape. Bringing every recipe into a fixed coordinate form relative to the village
centre before using a specialist should remove that wasted distance and make villages bigger.

## Method
`canon/canon.py`: `align(c, base)` minimises the recipe distance (unit norm, modulo phase) over all
coordinate changes (A, B) in GL(3) x GL(3), by L-BFGS from the identity. Same manifold, by
construction. Network sigma is invariant under the change (sigma is a ratio of two volume forms that
both transform the same way; the Kahler class H1+H2 is unchanged), so the aligned shape is a
legitimate stand-in for the raw one.

## Checks before the network
1. `act` exact (polynomial identity at random points): passed, error 3e-14.
2. Gauge tangent has rank 17 = 16 (PGL3 x PGL3) + 1 (overall scale): passed.
3. Injection-recovery: shapes made by a random coordinate change of size 0.1-0.6 from the base are
   aligned back to distance < 1e-6 (6/6): passed.

## Network experiment (zero-shot, specialist A, CPU)
Points: 20 000 per shape, sigma over all points (no training on these shapes).
- (a) Injection on the network: 3 village-A training shapes, each with a random coordinate change of
  size 0.3. Arms: original, changed, changed-then-aligned.
  Pass if aligned sigma is within 5% (or within sampling noise) of the original's.
- (b) Main: radius shapes of README sec. 2 (same seeds) at eps 0.1, 0.2, 0.4, 0.8, 3 per eps.
  Arms: raw vs aligned to base A.
- Noise: two shapes resampled with a different point seed.

## Statistic and thresholds (fixed now)
Ratio R = sigma_raw / sigma_aligned, mean over 3 shapes per eps.
- "Bigger village": R >= 1.05 at eps 0.2 and 0.4, and R - 1 > 2x the point-sampling noise.
- "No gain": |R - 1| within 2x noise at eps 0.2 and 0.4.
- Otherwise "inconclusive".
Effective radius gain: the eps at which the raw zero-shot curve (interpolated) reaches the aligned sigma.

## Boring explanations to test
1. Alignment changes sigma through sampling, not geometry -> the noise check and arm (a).
2. Gain is only because aligned shapes are closer in raw distance, which is the point; report the
   distance shrink alongside, so the gain per unit of removed distance is visible.
3. The specialist was trained on shapes that are themselves not aligned; a gain might grow if the
   specialist is retrained on aligned shapes (GPU step, not in this run).

## Changes after seeing data (logged)
- 18 Dec, after the first radius results: added a second arm, `aligned_U` (rotations only, A and B
  unitary). Reason: the full alignment made eps 0.8 worse, and a non-unitary change also changes the
  Fubini-Study reference the network corrects, so it is a different task for the network. Thresholds
  unchanged.
- The first noise check was broken: cymetric's point generator reseeds numpy (seed 2021) inside its
  constructor, so the seed set before it did nothing. Fixed by reseeding after the constructor; three
  new reseeds replace the broken pair.
