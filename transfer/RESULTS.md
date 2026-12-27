DETECTION (villages are lopsided in all four cases, and one curve describes the gain; the slope test just misses its limit)

# The shape of a village, and one curve for how much it helps

27 Dec 2026, bicubic, villages A to D. Kaggle 2x T4, 3 h 48 min. Work by Claude (AI) for Justus van Eijk. Plan and limits: `PLAN.md`. Log: `results/kaggle_curve.log`; numbers: `analyse.py`, `results/summary.txt`.

![Work against distance, and the effect of direction](../figures/fig_transfer_curve.png)

## Part 1: ball or slice? Neither, lopsided
| village | cost worst / best direction at distance 0.2 | effective dimension, of 166 | spread over the middle 80% of directions |
|---|---|---|---|
| A | 7.1 | 70 | 3.9 |
| B | 7.1 | 69 | 4.0 |
| C | 7.6 | 71 | 4.0 |
| D | 7.4 | 63 | 4.0 |

Cost is the extra RMS error when the village's network is used unchanged. Limits for "lopsided": ratio above 4, dimension 25 or more. **Met in all four villages.** A round village would give 1.19 and 165.
- **Training agrees.** At distance 0.29, a start along the best direction needs 9 to 11% of the steps of scratch; along the worst, 26 to 41%. Best beats worst in all 3 villages tested, as required. In village A the random direction needed slightly more steps than the worst one (one run each).
- **Directions towards other villages are not special** by the plan's limit: 0 of 12 lie outside the range of 200 random directions. All 12 do lie in the upper half (50th to 100th percentile). The 12 are not independent, so this is a lead at most.
- Picking the best coordinates for each neighbour lowers the average cost by only 10% and leaves the shape as lopsided.

Checks: scale and phase cost nothing (1e-7 of an average direction). Two point sets agree within 2%. The linear formula predicts fresh shapes within 5% (worst and average random direction, distance 0.05) and 1% (best direction, 0.2).
In the worst direction at 0.2 the formula is 17 to 29% too high: the small-step picture ends there.

## Part 2: the transfer curve
**Steps from a neighbour / steps from scratch = 0.75 d^1.03 (exponent +- 0.04), for d from 0.11 to 1.31.** Close to proportional: half the distance, half the work. It reaches 1 at d = 1.32, about the distance between two unrelated shapes (1.28 to 1.39).

| test | limit | result | verdict |
|---|---|---|---|
| One curve predicts left-out village pairs | RMS in log at most 0.25, half the variance | 0.17, 96% | **yes** |
| Slope, not cliff | largest log slope between bins at most 1.5 | 1.14, 0.80, 0.95, **1.52** | **just missed** |
| Start from an unrelated third village is worse | all 6 | 6 of 6 (0.88 to 1.14, against 0.06 to 0.10) | **yes** |
| Shuffled distances fit worse | p < 0.01 | 0 of 1000 as good | **yes** |

- The missed slope is in the last step, distance 1.03 to 1.26, where the start is already nearly unrelated. A cliff was defined as above 2. By the plan's words the slope claim is not confirmed over the full range; up to 1.03 it is.
- The saturating form (c) fits equally well only by turning into a straight line, so there is no sign of levelling off.
- The village's own ruler does not improve the curve (0.20 against 0.17).
- Noise: a second scratch run changes the step count by about 5% per run. All 36 starts reached the level. No non-positive metric at 50,000 fresh points in any of the 88 runs.

## Checks added afterwards (`robust.py`, exploratory)
- The exponent stays between 1.01 and 1.06 when any one pair is dropped. It depends somewhat on the accuracy asked for: 1.12, 1.07 and 1.36 at 1.3, 1.6 and 2.5 times the scratch error.
- Neither ruler explains the direction runs. Both miss by about 0.5 in log, in opposite senses: plain distance ignores direction, the village's own ruler overrates it. A ruler in between is the obvious next idea.

## Limits
- One family. One run per transfer. The 36 transfers share 18 targets and 4 centres, so the error on the exponent is probably too small.
- The curve holds for straight lines between random centres. Along special directions the work differs by a factor of 3 to 4 at the same distance.
- Distance is between coefficient lists, not a geometric distance. The cost of training the centre is not counted.
- These runs stop at a fixed accuracy, so they say nothing new about whether a village start ends better.
- Points and kappa come from `geo.py`; these networks were not re-scored in cymetric.
