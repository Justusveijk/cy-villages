# Plan: can the broken points be repaired by training deeper in the near-singular tail? (26 Dec 2026)

Written before the GPU run. Work by Claude (AI) for Justus van Eijk. Follows RESULTS.md, where all 8 village runs at distance 0.2 had 1 to 5 points in 50,000 with a non-positive metric.

**What the broken points share** (CPU, 48x3 network on P's centre shape, 1.5 million new points, 240 of them non-positive; `diagnose24.py`). Half lie in the lowest 0.08% of s = |dp|^2 and 90% in the lowest 0.7%.
They are spread over about 200 separate places. Compared with ordinary points of the same s, none of 12 other local quantities (curvature, Hessian parts, the P1 and P3 shares of the gradient) separates them clearly.
The current recipe takes the lowest 15% of 200,000 candidates, so only 76 of its 75,000 points on P r0.2_0 have s below a tenth of the median. The network has to guess there.

**Repair (arm T).** The same number of extra points, 30,000, spread evenly in log(rank of s) from rank 0.15 down to the deepest of 10 million candidates. That gives 4,110 points below a tenth of the median.
**CPU trial that led to this plan** (48x3 network, P r0.2_0, 32 steps each, one seed, 1.5 million new points): non-positive points 70 with the current recipe and 0 with T; largest error 253 and 0.32;
but the mean error rose from 0.034 to 0.041. One tail design was tried.

**Runs.** Full 96x3 network, villages P and Q, shapes r0.2_0 and r0.2_1, from the village centre network, 750 s, everything else as in PLAN.md.
T with seeds 0 and 1 (8 runs); F, the current recipe, again with seed 0 (4 runs), because its earlier networks were not kept.

**Scores.** (a) cymetric's own model on 50,000 fresh points, as before. (b) A scan of 2 million other new points per network with our own geometry code, unweighted, because the failures are rare.

**Verdicts, fixed now**
1. *Repaired*: no non-positive point among the 50,000 in any of the 8 T runs, and in the scans T has at most a tenth of F's non-positive points, summed over the four seed-0 pairs. *Null*: T has more than half of F's. Otherwise partial.
2. *The recipe now carries over*: verdict 1 holds, and T meets the limits of PLAN.md in both villages (mean sigma at most 0.0155, mean weighted sigma below 0.0247).
3. *Price*: the mean uncorrected sigma of T against F over the four seed-0 pairs. Up to 10% higher is cheap, above 25% is expensive. The uncorrected value is used because a few broken points distort the corrected one.
**Checks.** T's sigma from cymetric must not contradict the scan (a non-positive point in one and none in the other at 40 times more points would be suspicious). Overlap of fresh and training points is counted. All runs are reported.
**Limits known in advance.** No non-positive point among 2 million is not a proof of positivity. Only distance 0.2. The tail measure s is the network's own input, so a failure unrelated to s would not be repaired.
