INCONCLUSIVE (partial by the plan: the village speed-up and the gentle fading with distance hold on the second family; the training recipe does not fully carry over)

*Correction, 26 Dec 2026: the volume constant kappa used in all these runs is 2 to 3.5% too low, and the Fubini-Study check below could not see it. See `RESULTS2.md`, and `RESULTS3.md` and `RESULTS4.md` for the accuracy and the village comparisons with the right constant. The numbers are left as they were.*

# Villages on the (2,4) family in P1 x P3

25 Dec 2026, Kaggle 2x T4, 4 h 42 min. Work by Claude (AI) for Justus van Eijk. Log: `results/kaggle_family24.log`; all numbers below come from `analyse.py`, output in `results/summary.txt`.
Two villages, P and Q. V starts from the village's own centre network, S from scratch, X from the other village's centre. Every run gets the same points and 750 s.

## Verdicts against PLAN.md

| question | limit | result | verdict |
|---|---|---|---|
| 1. Does the recipe carry over (V at 0.2)? | sigma at most 0.0155, weighted below 0.0247, metric positive at all fresh points, in both villages | Q: 0.0153 and 0.0208. P: 0.0272 and 0.0444. All 8 runs have 1 to 5 non-positive points out of 50,000 | **partial; the positivity check failed** |
| 2a. Does the village give a better answer? | V at least 10% below S on average | 6.6% *above* on average, because of one bad run; lower in 7 of 8 pairs, median 8.6% lower | **no** |
| 2b. Does it give a faster answer? | at most half the time in 6 of 8 pairs | 7 of 8; the median run needs 36% of the time | **yes** |
| 3. Is it closeness that helps? | V at most half of X's time in 3 of 4 shapes | 3 of 4 (ratios 0.23, 0.32, 0.44, 0.55) | **yes, just** |
| 4. Slope, not cliff? | log slope at most 1.5; own village twice as good as the other at 0.2 | largest slope 0.93; own village 4.4 and 5.1 times better | **yes** |

## Fresh points, distance 0.2 (means over 2 shapes and 2 seeds)

| village | arm | sigma, kappa-corrected (primary) | uncorrected | weighted by volume | non-positive points per run |
|---|---|---|---|---|---|
| P | V | 0.0272 | 0.0191 | 0.0444 | 4, 4, 3, 5 |
| P | S | 0.0232 | 0.0200 | 0.0367 | 0, 0, 2, 2 |
| Q | V | 0.0153 | 0.0152 | 0.0208 | 2, 1, 4, 2 |
| Q | S | 0.0179 | 0.0171 | 0.0264 | 0, 0, 4, 0 |

At distance 0.8 (4 pairs) V is 20% above S on the primary score and 12% below on the uncorrected one, reaches S's level in at most half the time in 3 of 4 pairs, and is at least twice as fast as X on neither shape.

## Zero-shot sigma against distance (mean of 2 shapes, 5,000 points each)

| applied to | 0 | 0.02 | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|---|---|---|
| P, own centre | 0.019 | 0.021 | 0.035 | 0.059 | 0.112 | 0.200 | 0.327 |
| Q, own centre | 0.020 | 0.023 | 0.035 | 0.052 | 0.095 | 0.174 | 0.286 |
| other village's centre | 0.48-0.50 | 0.48-0.49 | 0.48-0.49 | 0.49 | 0.49 | 0.48-0.50 | 0.49 |

## What it says
- The village picture is not special to the bicubic: help fades gradually with distance, and a nearby start saves about two thirds of the training time. As on the bicubic, it no longer gives a clearly better answer.
- This family is harder for the same recipe: 0.015 to 0.027 here, 0.010 to 0.011 on the bicubic (which had 1000 s instead of 750 s, one shape per village).
- The primary score is fragile here. In one run (P, r0.2_0, V, seed 0) a few points with large weight shift the volume correction by 5.5% and raise sigma from 0.019 to 0.052. The plan's score is kept for the verdicts;
  the uncorrected score (not planned as primary) puts V 7.5% below S, still under the 10% limit. In that run the lowest 1% of |dp|^2 carries 99.9% of the squared error.
- Village runs have more non-positive points than scratch runs (25 against 8, over 8 runs of 50,000 points each). Not planned, so only a lead.
- In village P some non-positive points rank as high as 2% in |dp|^2, not in the lowest 0.1% as on the bicubic. The near-singular measure may miss part of the trouble in this family. Not tested.

## Boring explanations
- *The shapes are easier*: no, scratch runs end higher than on the bicubic.
- *The score is wrong*: weighted mean of det g_FS/(kappa Omega) is 0.998 to 1.001 on all eight shapes, patch loss at most 1.5e-8, and JAX, cymetric and finite differences agree to 1e-7 on the metric (CPU test).
- *Leakage*: no fresh point is among the training points (six coordinates compared to four decimals).

## Limits
- Two villages, three trained shapes each, two seeds that share the same points. The X arm has one seed.
- The 450 s for a centre network is not counted in the speed-up. At about 320 s saved per nearby shape, it pays off from the second shape.
- Time is measured in steps of 16 to 20 s, on held-out points.
- One Kahler class, (1,1). The old 4x256 network was not run on this family.
- 750 s instead of the recipe's 1000 s. The held-out error was still falling slowly, by under 2% in the last 100 s of most V runs, so this explains little of the gap with the bicubic.
