DETECTION (passed every limit set in PLAN2.md, in both villages and both seeds)

# Extra training points near the almost-singular spots repair the metric and halve sigma

25 Dec 2026, Kaggle 2x T4, 2 h 38 min. Work by Claude (AI) for Justus van Eijk. Log: `results/kaggle_focus.log`. Shape r0.2_0 of each village.
Scores are from cymetric's own model on 50,000 fresh points, kappa-corrected.

| arm | village | sigma, seeds 0 and 1 | weighted by volume | non-positive points | smallest eigenvalue |
|---|---|---|---|---|---|
| **F: 45k + 30k most singular of 200k** | A | **0.0100, 0.0097** | 0.0107, 0.0106 | 0, 0 | 0.028 |
| | B | **0.0111, 0.0112** | 0.0116, 0.0117 | 0, 0 | 0.023 |
| U: 45k + 30k random (control) | A | 0.0178, 0.0165 | 0.0346, 0.0313 | 0, 0 | 0.027 |
| | B | 0.0104, 0.0113 | 0.0144, 0.0151 | 1, 1 | -0.159 |
| earlier: new input, 45k, 600 s (20k fresh points) | A | 0.0246, 0.0121 | 0.0497, 0.0199 | at least one in each | -0.208 |
| | B | 0.0141, 0.0155 | 0.0218, 0.0250 | none | 0.012 |
| earlier: current network, 45k, 600 s (20k fresh points) | A | 0.0204, 0.0203 | 0.0247, 0.0247 | none | 0.024 |
| | B | 0.0215, 0.0205 | 0.0249, 0.0244 | none | 0.027 |

## Against the plan
- Success: metric positive at all 50,000 fresh points in all four F runs; mean sigma 0.0098 in A and 0.0112 in B (limit 0.0155); mean weighted sigma 0.0106 and 0.0116 (limit 0.0247).
- The place of the points gets the credit: F's weighted sigma is 68% below U in A and 21% below in B, and F is positive in B where U is not.
- At a typical point F is no better than U. The gain is at the rare bad points.
- The explanation holds: both non-positive points in U rank in the lowest 0.1% of s, and in A the lowest 1% of s carries 99.9% of U's squared error.

## Checks and limits
- Overlap of fresh and training points, comparing four coordinates to four decimals: 0 in B, 1 in A. The one was not looked at further.
- The current network without the new input was not run with the same extra points and time (1000 s against 600 s), so part of the halving comes from more points and time. The split was not measured.
- Two villages, one shape each, two seeds, all at distance 0.2 from the base. Positive at 50,000 points is not a guarantee everywhere.
- Kappa from the 50k sample is off by about 0.9% in village B. Without the correction F's sigma there is 0.0135.
- The number of extra points and the input constants were picked once and not tuned.
