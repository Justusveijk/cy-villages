# Plan: extra training points near the almost-singular spots (25 Dec 2026)

Written before the run. Work by Claude (AI) for Justus van Eijk. Follows singular/RESULTS.md, where the near-singular input lowered the error but village A's metric was not positive at rare points.

**Idea.** If the network guesses where s = |dp|^2 is small because few training points lie there, extra points chosen there should repair it.

**Arms.** Villages A and B, shape r0.2_0, network with the near-singular input as before, started from the village base (450 s), then 1000 s. Seeds 0 and 1. Per village a pool of 200,000 new points.
- F: the 45k usual points plus the 30,000 pool points with the smallest s.
- U: control, the same 45k plus 30,000 random pool points.
Eight runs on Kaggle, 2 to 2.5 hours. The earlier run without extra points is the older reference, at 600 s.

**Score.** cymetric's own model on 50,000 fresh points, more than before because the failures are rare: kappa-corrected sigma, volume-weighted sigma, number of points with a non-positive metric and their rank in s.
The current network (no new input) has 0.0203 in A and 0.0210 in B, weighted 0.0247 in both (20,000 points).

**Verdicts for F**
- success: metric positive at all fresh points in all four runs, mean sigma at most 0.0155 and mean weighted sigma below 0.0247 in both villages;
- null: a non-positive point in at least one run of both villages, or mean weighted sigma of 0.0247 or more in both villages;
- otherwise partial.
The place of the extra points is credited only if F has a weighted sigma at least 10% below U, or is positive everywhere where U is not. Otherwise the credit goes to more points in general.
**Checks.** Overlap of fresh points with all training points is counted. If the bad points are not among the lowest 10% in s, the explanation is wrong, and that is reported.
