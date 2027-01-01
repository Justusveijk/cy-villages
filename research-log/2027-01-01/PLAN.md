# PLAN — Night 17 (1 Jan 2027): how many villages cover a path through the Z3xZ3 family?

Written before any code ran. Nights 15-16 showed covering the whole 11-modulus family needs 10^2
(sigma 0.19) to 10^41 (sigma 0.02) classical villages, so whole-family atlases are out. The realistic
use is a path (a sweep of one modulus, or a route between two models). Tonight measures that directly,
with no rescaling or extrapolation from two directions.

## Method
- Path: the invariant great-circle arc from base 0 to base 1 of nights 14-15 (frozen bases), phase of
  base 1 chosen to minimise the distance; 41 evenly spaced shapes. Report the Fubini-Study length.
- At each shape: own balanced metric (k=2: 60k points; k=3: 120k points, monomial dropped by the
  largest coefficient of base 0 — the check below guards it) and a 10k-point validation set.
- Penalty matrix P[i,j] = sigma(metric of shape i on shape j) / sigma(own metric of j), for |i-j| <= 12.
- Villages: minimum number of centres (shapes on the grid) such that every grid shape has some centre
  with P < 1.5 (exact greedy for intervals). Also for thresholds 1.3 and 2.0.
- Checks: own sigma along the path smooth (no shape more than 1.5x its neighbours' mean: would signal
  a near-singular shape or a bad k=3 monomial drop); k=3 iterations >= 5 everywhere; P[i,i] = 1.

## Reading (fixed now)
- Compare the measured path count with the night-15/16 prediction: path length / (2 x mean radius over
  the directions the path takes) using night 16's radii (stiff 0.106/0.237, middle 0.244/0.724 at k=3/k=2).
  "Consistent" if within a factor 2.
- Scaling: ratio of k=3 to k=2 counts vs the radius ratio 1/0.34-1/0.45 (2.2-3x) from night 16.
