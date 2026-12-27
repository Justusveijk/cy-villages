# Plan: the first physics number (28 Dec 2026)

Written before any Yukawa number was computed. Work by Claude (AI) for Justus van Eijk. Road step 6 of 7.

**Question.** Is a metric trained from a village start good enough for physics? One Yukawa ratio from a village-started metric, from a from-scratch metric, and from an exact calculation that needs no metric.

**Model.** Bicubic divided by Z3 x Z3 (phases 1, w, w^2 and cyclic shifts, the same on both P2 factors), standard embedding. 12 invariant monomial sums, so 11 shape changes and 11 matter families (27s); chi = -18.
This is a toy: 11 families, not three, and the gauge group is E6.

**Number.** Take the shape change x1x2x3 y1y2y3 as the Higgs H. The mass matrix is M_bc = kappa(H,b,c) with all fields normalised by the kinetic matrix K. Its singular values m1 >= m2 >= ... do not depend on the basis.
**Headline: m2/m1.** The other nine ratios m_k/m1 are secondary.

**Three routes**
1. Exact (no metric): kappa from the Jacobian ring by linear algebra; K = Weil-Petersson metric by Monte Carlo from the Kodaira-Spencer map (arXiv 2401.15078, 2407.13836).
2. With a trained metric g: K_ab = integral of <eta_a, eta_b>_g dvol_g, eta harmonic for g, solved by least squares. This is the calculation a general model needs, with the metric used everywhere it can enter.
3. As 2 but with the volume from Omega. For every Kahler metric this must give route 1, whatever sigma is, because it is then the topological norm of a (2,1)-form. So route 3 tests the code and the size of the basis, not the metric.
   In the same way, route 2 only feels the metric through dvol_g/dvol_Omega. **This model is therefore a mild test of a metric; that will be said next to the result.**

**Shapes.** Village centre: random invariant recipe, seed 0. Targets: random invariant directions at distance 0.2 and 0.5. Second village, seed 1, distance 0.2.
**Arms** per target: village network unchanged; trained from the village; trained from scratch. Two seeds. Network 96x3, 45k points, 36 steps, as in transfer/. K also at steps 1, 2, 4, 8, 16, to see how early the ratio is good. Kaggle GPU, at most 6 hours.

**Verdicts for m2/m1**
- agree: village and scratch differ by at most 1%, and both are within 1% of exact, for every target and seed;
- disagree: a difference above 1% that is also above 3 standard errors;
- otherwise inconclusive. Point noise must be below 0.3% on the paired difference and below 0.5% against exact; if not, more points.

**Checks**
1. kappa: Jacobian ring against a direct integral. Within 3 standard errors or 1%.
2. Exact K against finite differences of log(integral of Omega and its conjugate): within 3 standard errors.
3. Route 3 against route 1 for the untrained metric: every eigenvalue of K_exact^-1 K within 1% of 1. If the basis is too small, enlarge it, using this check only.
4. Null tests: a change of coordinates must have zero norm; unsolved forms must miss the exact answer.
5. Sensitivity: the untrained (Fubini-Study) metric in route 2. If it also lands within 1%, the ratio cannot tell a good metric from a bad one, and "agree" is reported as having little weight.
**Boring explanations for agreement:** the number is insensitive (5); the solver, not the metric, fixes the answer (3); the two runs share points (score on points no run has seen).

## Changes, made before any trained metric was looked at (28 Dec)
Found while testing the code on the untrained metric and tiny networks, target c0_0.2:
1. The finite set of trial forms leaves 5 to 10% too much norm in route 3, so check 3's 1% limit is out of reach. The same excess sits in route 2, so it is measured with route 3 on the same points and divided out (`carry` in analyse.py).
   What is left is about excess x sigma, or 0.1 to 0.2%. Check 3 becomes: a larger basis moves route 2's m2/m1 by at most 0.3% for the trained metrics. The uncorrected value is printed too.
2. Points are drawn more often where |dp|^2 is small and reweighted, because the raw integrals have heavy tails there. The exact route uses nearly harmonic representatives, which changes the noise and not the answer.
3. Check 4 done: three coordinate changes have norm 0.0001, -0.0004, 0.0016 (errors 0.0014 to 0.0023), against 0.138 for H. Check 2 done at 200,000 points: 0.135/0.131, 0.445/0.419, 0.269/0.256, errors 4 to 5%.
4. Early look at check 5: the untrained metric misses m2/m1 by roughly 15 to 20%, so the number does feel the metric.
