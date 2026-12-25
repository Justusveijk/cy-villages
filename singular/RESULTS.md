INCONCLUSIVE (partial by the plan: 29% gain in village B, 10% in village A, and the metric is not positive everywhere in village A)

# An input that marks near-singular spots lowers the typical error by over a third, but breaks at rare points

25 Dec 2026, Kaggle 2x T4, 2 h 12 min. Work by Claude (AI) for Justus van Eijk. Log: `results/kaggle_singular.log`. Shape r0.2_0 of each village, 45k points, 600 s from that arm's own village base.
Fresh scores are from cymetric's own model on 20,000 points never used in training.

| run | fresh, kappa-corrected (primary) | fresh, uncorrected | fresh, weighted by volume (corrected) | held-out 5,000, uncorrected | smallest eigenvalue, fresh |
|---|---|---|---|---|---|
| A, current, seed 0 | 0.0204 | 0.0205 | 0.0247 | 0.0201 | 0.024 |
| A, current, seed 1 | 0.0203 | 0.0204 | 0.0247 | 0.0199 | 0.024 |
| A, new input, seed 0 | 0.0246 | 0.0133 | 0.0497 | 0.0114 | **-0.208** |
| A, new input, seed 1 | 0.0121 | 0.0118 | 0.0199 | 0.0111 | **-0.026** |
| A, wrong shape's input | 0.0216 | 0.0217 | 0.0264 | 0.0211 | 0.024 |
| B, current, seed 0 | 0.0215 | 0.0220 | 0.0249 | 0.0216 | 0.027 |
| B, current, seed 1 | 0.0205 | 0.0207 | 0.0244 | 0.0207 | 0.027 |
| B, new input, seed 0 | 0.0141 | 0.0133 | 0.0218 | 0.0135 | 0.023 |
| B, new input, seed 1 | 0.0155 | 0.0139 | 0.0250 | 0.0128 | 0.012 |
| B, wrong shape's input | 0.0248 | 0.0241 | 0.0323 | 0.0227 | 0.026 |

## Against the plan
- Gain on the primary score: village A 10%, village B 29%. Success needed 25% in both. Verdict: partial.
- Control: the wrong shape's input makes things slightly worse (6% in A, 18% in B). So the gain comes from the right information, not from extra inputs.
- Check on village A's current network: passed (0.0204, 0.0203). Patch agreement: passed (about 1e-8).
- **Check that the metric is positive on fresh points: failed in village A, both seeds.** At least one of the 20,000 points has a negative eigenvalue. All other runs pass.

## What it says
- At a typical point the gain is larger than the primary score shows: 39% in A and 36% in B on the uncorrected score (not the planned one).
  In village A seed 0 the volume correction itself is thrown off by 2%, which raises the corrected error at every point. A few bad points with a large weight would do that.
- The likely cause is that the new input is steep near singular spots and training points are rare there, so the network guesses. This has not been checked point by point.
- The 5,000 held-out points did not show the failure. Small held-out sets can hide it.
- Volume-weighted error barely improves or gets worse. For physics averages that matters more than the plain average, so this version should not replace the current network yet.

## Limits
Two villages, one shape each, two seeds (one for the control). The three constants in the input were picked once and not tuned.
