# Plan: village shape with the real networks, and the transfer curve

27 Dec 2026, written before any measurement. Work by Claude (AI) for Justus van Eijk. Bicubic, villages A to D (random centres, 1.28 to 1.39 apart).
Setup of `optimizer/RESULTS.md`: 96x3 network with patch-invariant inputs, Gauss-Newton on 45,000 points, sigma on 5,000 held-out points.
New: points and the volume constant kappa come from `geo.py` (half of the random lines in each P2, so kappa is a plain average with no fitted part), not from cymetric.

## Part 1. Balls or slices
**Idea.** Use a village's network unchanged on a neighbour c + eps*d. For small eps its error at each point is eps*L_d(x), linear in d. So the 200x200 matrix
G_ij = mean of L_i L_j over the shape describes the village completely in the small-step range: it is an ellipsoid with half-axes proportional to 1/sqrt(eigenvalue of G). `gram.py` computes G.
This covers every direction, where the classical test sampled 60. Coordinate changes (17 complex directions, scale included) are projected out, which leaves 166 real directions.
**Checks that must pass, or Part 1 is INCONCLUSIVE:**
- Null: overall scale and phase must cost nothing (below 1% of an average direction, in RMS).
- G from two separate point sets: spread (below) agrees within 10%.
- The linear formula must predict the measured cost on freshly sampled shapes (40,000 points) within 15% at eps 0.05 for the stiffest and the average random direction, and within 25% at eps 0.2 for the softest. (At eps 0.05 the softest cost is smaller than the noise on the centre's own error.)
- Reference for a round village: G of the same size built from random fields with the same number of points has a spread near 1.

**Measured result.** Fresh shapes at eps 0.2 along the stiffest, the softest and 4 random directions, both signs. "Cost" is RMS error minus the centre's own, in quadrature.
Directions and points are chosen on separate samples. Also: the directions towards the other three village centres (Magdalena's question).
**Verdict limits.** Effective dimension = (sum of eigenvalues)^2 / sum of squares, out of 166. (The classical test used the same formula on 60 sampled directions, so the numbers are not comparable one to one.)
- *Round (ball)*: cost ratio stiffest/softest at eps 0.2 below 2, and effective dimension above 110.
- *Slices*: cost ratio above 4 and effective dimension below 25.
- *Lopsided*: cost ratio above 4, dimension 25 or more. Anything else: *mildly lopsided*, reported as such.
- Directions between centres count as special only if their cost lies outside the range of 200 random directions (from G) for at least 6 of the 12 centre pairs in the same sense.
- The verdict needs all four villages.

**Does it matter for training?** Villages A, B, C, distance 0.3, stiffest / softest / one random direction, one run each from the village and from scratch.
Pass if the softest start needs fewer steps than the stiffest one to reach the level defined below, in all 3 villages.

## Part 2. Transfer curve
**Shapes.** For each of the 6 pairs of villages, three shapes on the straight line between the centres at 10%, 30% and 50%; which end counts as the start alternates. Each is trained from scratch and from both ends.
That gives 36 transfers at distances of about 0.13 to 1.25.
**Gain.** Level = 1.1 times the scratch run's final sigma (36 steps). R = steps the village start needs / steps scratch needs, both read off by interpolating log sigma between steps. Steps, not seconds: every step costs the same.
A village run stops when it reaches the level, or after 40 steps (then R is a lower limit and is entered as if reached at 40; the number of such cases is reported).
**Curve.** Fits of log R against distance d: (a) constant, the null; (b) power law R = a d^p; (c) saturating R = Rinf (1 - exp(-d/d0)). Scored by leaving out one village pair at a time.
- *One curve works* if the best of (b), (c) predicts left-out pairs with an RMS error in log R of at most 0.25 and explains at least half of the variance left by (a).
- *Slope, not cliff*: between neighbouring distance bins (edges 0.2, 0.5, 0.8, 1.1) log R rises by at most 1.5 times the rise in log d, the limit used in `family24/PLAN5.md`; a cliff is above 2.
- Secondary, reported whatever comes out: the same fits with the village's own ruler, the distance sqrt(d^T G d), instead of the plain distance.
**Null tests.** 6 shapes (the 10% ones) also start from a third, unrelated village: R must be larger than from the near village in all 6. Shuffled distances (1,000 times) must fit worse than the real ones, p < 0.01.
**Noise.** The six 30% shapes get a second scratch run with another random start; the spread of its step count is the error bar on R.
**Safety.** Smallest eigenvalue of the metric on 50,000 fresh points for every final network; runs with a non-positive point are listed.

## Cost
About 7.5 T4-hours, under 4 hours of Kaggle session on two T4s; 9.5 of the 30 weekly hours are used (Kaggle's own counter, resets 2 January).
Pilot on CPU first with a smaller 48x3 network (villages A and B, Part 1 only) to find bugs. It does not count for the verdict, and it is reported.

## Known limits
Straight-line distance between unit coefficient vectors, up to phase; not a geometric distance. One seed for most runs. Sigma is the plain average over sampled points.
The final quality of village and scratch runs is not compared here, because village runs stop early.

## Changes before any measurement
Two limits were rewritten after dry runs on made-up curves and untrained networks, before any real data existed: the slope test (the first version failed even on a perfectly smooth
made-up curve) and the noise-limited part of the linear check. The dry run also showed that the analysis recovers a planted curve: R = 0.8 (1 - exp(-d/0.4)) with 10% noise came back as 0.77 and 0.36.
