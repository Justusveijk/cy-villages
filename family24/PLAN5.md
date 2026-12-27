# Plan: the village comparisons again, with the right volume constant (27 Dec 2026)

Written before the GPU run. Work by Claude (AI) for Justus van Eijk. The comparisons in RESULTS.md (speed-up, closeness, slope) were made with a volume constant 2 to 3.5% too low. This run repeats them with the recipe of RESULTS3.md: kappa from `kappa24.py` and the repair points (arm T there).

**Runs** (96x3 network, 750 s each, both villages, shapes r0.2_0 and r0.2_1): V from the own village centre, seeds 0 and 1; S from scratch, seeds 0 and 1; X, the null test, from the other village's centre, seed 0. That is 20 runs plus 4 centres of 450 s, about 3 hours on two T4s, 6 GPU hours. Distance 0.8 is left out to stay under 8 GPU hours.
V is trained again although RESULTS3.md has the same runs, so that V, S and X are timed on the same machine. Zero-shot: each centre network on 2 shapes at each distance 0.02 to 0.8 of both villages, as in PLAN.md.

**Verdicts, fixed now; the limits are those of PLAN.md**
1. *Faster answer*: V reaches 1.1 times the final held-out sigma of its matched S run in at most half the time S needs, in at least 6 of 8 pairs.
2. *Better answer*: V is at least 10% below S on the kappa-corrected fresh sigma, averaged over the 8 pairs.
3. *Closeness is what helps*: V reaches that level in at most half the time X needs, on at least 3 of 4 shapes.
4. *Slope, not cliff*: zero-shot sigma rises with distance, the largest log slope is at most 1.5 (a cliff is above 2), and the own village is at least two times better than the other one at 0.2.
Reported as well: non-positive points among 50,000 for every run, the median time ratio, and the uncorrected and weighted scores.
**What would change the README.** If verdict 1 fails, the sentence that a village start needs about a third of the time is withdrawn for this family.
**Limits known in advance.** Distance 0.2 only for the trained arms, two villages, seeds share points, X has one seed. Time is measured in steps of about 16 to 20 s.
