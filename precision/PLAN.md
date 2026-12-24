# Plan: do more points and a second network bring sigma below 0.02? (24 Dec 2026)

Written before the GPU run. Work by Claude (AI) for Justus van Eijk.

**Why.** The 96x3 network of `optimizer/` has 20,545 weights and 45,000 training points. On village A's base shape its training error (RMS) was 0.011
against 0.022 (mean) on unseen points, so it looks limited by data. Separately, Lüst, Ruehle and Schreyer (arXiv 2607.18402) froze a first network
at about 2e-2 and trained a second one on top, reaching about 2e-3 on a one-parameter quintic with 100k points.

**Shape.** Village A, r0.2_0. Same network, inputs and Gauss-Newton settings as `optimizer/RESULTS.md`; nothing retuned.

| arm | points | start | time | seeds |
|---|---|---|---|---|
| A, current setup | 45k | village base network | 600 s | 0, 1 |
| B, more points | 445k | A | 3600 s | 0, 1 |
| C, second network | 445k | frozen B + new 96x3 network | 3600 s | 0 |
| D, control for C: same time, no second network | 445k | B, continued | 3600 s | 0 |
| E, second network without more points | 45k | frozen A + new 96x3 network | 600 s | 0 |

**Kappa.** The constant kappa in sigma = mean abs(1 - det g/(kappa Omega)) comes from a Monte Carlo estimate. Two 20k-point samples of this shape gave values
0.7 to 0.9% apart, so at 50k points it is only good to about half a percent, which would put a floor near 0.005 under sigma. The volume is topological, so the
weighted mean of the ratio must be 1. Arms B to E correct kappa this way from their training points, once, before training. Every arm is scored both ways.

**Primary measure:** kappa-corrected sigma (README's plain average) in cymetric's own model on 20,000 fresh points, seed 777, never used in training.
Also reported: uncorrected, weighted by volume, held-out points, patch loss, smallest eigenvalue.

**Success:** the best of B and C is at most 0.010. **Null:** both above 0.015. In between: partial.
**The second network helps** only if C is at least 10% lower than D. **More points help** only if B is at least 10% lower than A in both seeds.
**Checks:** A must land in 0.018 to 0.022, or something broke. Metric positive on all fresh points. No fresh point among the first 45k training points
(the extra chunks use other seeds; their overlap is checked too).
**Limits known in advance:** one shape, one village, C, D and E with one seed. Single precision throughout.
CPU checks before this run: 24- and 48-wide networks, 85k points, only to test that the code runs and that JAX and cymetric agree.
