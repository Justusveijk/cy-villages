DETECTION (all planned limits met: no non-positive point found, and the recipe reaches the planned accuracy in both villages)

# Both fixes together on the (2,4) family

27 Dec 2026, Kaggle 2x T4, 2 h 52 min. Work by Claude (AI) for Justus van Eijk. Log: `results/kaggle_both.log`; the numbers come from `analyse_tail.py`, output in `results/summary_both.txt`. The four seed-0 networks of arm T are in `results/both_weights.npz`.
All runs use the volume constant kappa from `kappa24.py`. T has the repair points, F the old recipe's points. All 12 runs are reported.

## Verdicts against PLAN4.md

| question | limit | result | verdict |
|---|---|---|---|
| 1. Positive? | no non-positive point in any of the 8 T runs | 0 in 50,000 and 0 in 2 million, in all 8 | **yes** |
| 2. Does the recipe carry over? | mean sigma at most 0.0155 and weighted below 0.0247, in both villages | P: 0.0148 and 0.0158. Q: 0.0138 and 0.0146 | **yes** |
| 3. Did the constant cause the broken points? | F at most a tenth of its earlier 539 in the scans | 3 (2, 0, 0 and 1), so 0.6% | **yes** |
| 4. Price of the repair points? | uncorrected sigma up to 10% above F is cheap, above 25% expensive | 0.0140 against 0.0118, 19% higher | **in between** |
| Null test: is the new kappa right? | c of the T runs within 1% of 1 | 0.9988 to 1.0008 (was 1.022 to 1.032) | **passed** |

No fresh point is among the training points.

## Before and after (distance 0.2, mean of four shapes, seed 0)

| | old constant, F | old constant, T | new constant, F | new constant, T |
|---|---|---|---|---|
| sigma, uncorrected | 0.0178 | 0.0286 | 0.0118 | 0.0140 |
| sigma, kappa-corrected | 0.0238 | 0.0208 | 0.0118 | 0.0140 |
| weighted by volume | 0.0398 | 0.0216 | 0.0134 | 0.0148 |
| non-positive points in 4 x 2 million | 539 | 0 | 3 | 0 |
| largest error | 959 | 0.40 | 1.02 | 0.28 |

## What it says
- The wrong constant was the main cause of both problems, the broken points and the higher error. This is stronger than the small test in RESULTS2.md, where 21% of the broken points were left.
- With the right constant the old recipe is the more accurate one on typical points, but it still leaves a few broken points (3 in 8 million) and errors above 0.3 near them. The repair points remove these for 19% more error on typical points.
- The second family now comes close to the bicubic (0.0118 for F here; 0.010 to 0.011 there, with 1000 s instead of 750 s and one shape per village).

## Limits
- Two villages, two shapes each, distance 0.2 only. The two seeds share the same points, and arm F has one seed.
- No non-positive point among 2 million is not a proof of positivity.
- The weighted score and c use cymetric's sampling weights, which do not match its sampling on this family (RESULTS2.md).
- The village comparisons in RESULTS.md (speed-up, slope, own against other village) were made with the old constant. They were repeated afterwards at distance 0.2, see `RESULTS4.md`.
