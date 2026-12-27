# Plan: do villages work on a second family of shapes? (25 Dec 2026)

Written before the GPU run. Work by Claude (AI) for Justus van Eijk.

**Family.** The (2,4) hypersurface in P1 x P3: 105 coefficients, 86 shape directions (the bicubic has 100 and 83). Same Kahler class, (1,1).
Constantin, Lukas and Nutricati (arXiv 2603.12384) trained on this family over the Kahler directions. One web search found nothing on transfer between its complex structures.

**Method, frozen from the bicubic; nothing retuned.** 96x3 network with patch-invariant inputs and the near-singular input, Gauss-Newton on all points (`optimizer/small_gn.py`),
45k points plus the 30k with the smallest |dp|^2 out of 200k new candidates (`singular/PLAN2.md`). A village here is a network trained for 450 s on the centre shape with 45k points.
Changed: 750 s per run instead of 1000 s, to stay under 8 GPU hours; and the 200k candidates come from a fast sampler whose |dp|^2 distribution matches cymetric's.

**Runs.** Two villages, P and Q (random centres, seeds 4 and 5). Per village the shapes r0.2_0, r0.2_1 and r0.8_0, 750 s each:
- V: from the village's own centre network, seeds 0 and 1;
- S: from scratch, seeds 0 and 1, same points and same time;
- X, null test: from the *other* village's centre network, seed 0.
Radius: each centre network (seed 0), untrained, on 2 new shapes at each distance 0.02, 0.05, 0.1, 0.2, 0.4, 0.8 of its own village and, as null test, of the other village (5,000 points each).

**Score.** cymetric's own model on 50,000 fresh points: kappa-corrected sigma (primary), volume-weighted sigma, points where the metric is not positive.

**Verdicts, fixed now**
1. *The recipe carries over*: in both villages the mean V sigma at 0.2 is at most 0.0155, its mean weighted sigma is below 0.0247, and the metric is positive at all fresh points in all V runs at 0.2
   (the limits of `singular/PLAN2.md`). Fails if the mean V sigma is above 0.030 in either village. Otherwise partial.
2. *The village gives a better answer*: V is at least 10% below S at 0.2, averaged over the 8 matched pairs. *It gives a faster answer*: V reaches 1.1 times the final held-out sigma of its matched S run in at most half
   the time S needs, in at least 6 of 8 pairs. The 450 s for the centre is not counted, because it is shared by all shapes of a village; it is reported.
3. *Closeness is what helps*: V reaches that same level in at most half the time X needs, in at least 3 of the 4 shapes at 0.2. If X does as well as V, any trained network is a good start and the village idea is not supported.
4. *Slope, not cliff*: mean zero-shot sigma rises with distance and d ln(sigma)/d ln(distance) is at most 1.5 between all neighbouring distances (a straight line gives 1; the bicubic's largest is about 0.85),
   and at 0.2 the own village is at least two times better than the other one. A cliff is a slope above 2. In between: unclear.

**Boring explanations to test.** The new shapes are simply easier (compare S with bicubic numbers). The score is wrong (geometry checks below). The fresh points leak into training (overlap is counted).
**Checks.** Weighted mean of det g_FS/(kappa Omega) within 1% of 1, which tests the weights, pullbacks and the exact volume (14 for this family). Patch loss below 1e-5. JAX and cymetric must agree on the same points.
**Limits known in advance.** Two villages, three trained shapes each, two seeds sharing the same points, one Kahler class. The old 4x256 network is not run here, so the old README numbers have no (2,4) counterpart.

**Already done on CPU, small networks only.** Geometry check 0.9996 to 1.0025 on 3 samples. JAX, cymetric and finite differences agree to 1e-7 on the metric. A first version of the scorer was 1.4% off:
TensorFlow's second derivative of complex powers is inaccurate; it now uses plain multiplication. The code change leaves the bicubic inputs unchanged (4e-7).
