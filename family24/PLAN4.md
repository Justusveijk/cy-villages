# Plan: both fixes together at full size (26 Dec 2026)

Written before the GPU run. Work by Claude (AI) for Justus van Eijk. Follows RESULTS2.md: the repair points remove the broken points, and the volume constant kappa was 2 to 3.5% too low in all earlier runs on this family.

**Change.** kappa in every training file, the village centres included, is replaced by the value from `kappa24.py` (0.6 million points, standard error below 0.1%). Everything else is as in PLAN2.md: 96x3 network, villages P and Q, shapes r0.2_0 and r0.2_1, 750 s from the village centre, same seeds and points.
**Runs.** T (repair points) with seeds 0 and 1, 8 runs. F (the old recipe's points) with seed 0, 4 runs, to separate the two fixes. Plus 4 centres. About 3 hours on two T4s, 6 GPU hours.
**Scores.** cymetric's model on 50,000 fresh points, and a scan of 2 million other points per network, both against the corrected kappa.

**Verdicts, fixed now**
1. *Positive*: no non-positive point in any of the 8 T runs, in the 50,000 points and in the 2 million.
2. *The recipe carries over*: verdict 1 holds, and T has mean sigma at most 0.0155 and mean weighted sigma below 0.0247 in both villages (the limits of PLAN.md, on the kappa-corrected score as before).
3. *The constant caused the broken points*: F now has at most a tenth of the 539 non-positive points that F had in the scans of PLAN2.md (same four shapes, same scan seed). More than half: no. Otherwise partly.
4. *Price of the repair points*: mean uncorrected sigma of T against F over the four seed-0 pairs. Up to 10% higher is cheap, above 25% expensive.
**Null test.** If the corrected kappa is right, the volume correction c of the T runs must be within 1% of 1 (it was 1.022 to 1.032). If not, the explanation in RESULTS2.md is wrong.
**Limits known in advance.** The weighted score and c still use cymetric's sampling weights, which do not match its sampling on this family. No non-positive point among 2 million is not a proof of positivity. Distance 0.2 only, seeds share points.
