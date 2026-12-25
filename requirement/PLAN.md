# Plan: how accurate must the metric be for a quark mass? (25 Dec 2026)

Written before any mass is computed. Work by Claude (AI) for Justus van Eijk.

**Question.** At which metric error sigma does a physical quark mass stop changing? No published curve was found.

**Model.** Constantin, Fraser-Taliente, Harvey, Lukas, Ovrut (arXiv 2402.01615): tetra-quadric (degree (2,2,2,2) in four P1s) mod Z2xZ2, line bundles
L2 = O(-1,-3,2,2), L5 = O(1,1,0,-2) and the up-Higgs in O(0,2,-2,0), all Kahler parameters equal. A mass is
m^2 = lambda* K^-1 lambda / (k5 kH): lambda does not depend on the metric, the K's are norms of harmonic bundle-valued forms and do.
Shape 1: their generic polynomial (III.9), which has published masses. Shape 2: their symmetric family (III.8) at psi0 = 2, psi = 1.

**Method.** Only the metric is varied. For every metric the bundle metrics and harmonic forms are solved again by linear least squares in a polynomial
(spherical harmonic) basis, not by networks, so their own error is small and the same for every metric. All metrics share the same sample points.
Metrics of different quality: the same kind of basis cut off at increasing degree, and separately small neural networks of increasing size, because the two make different kinds of error.
The Z2xZ2 charges of the published states are not spelled out in the paper, so all allowed charge combinations are computed and reported.

**Measure.** For each mass, its relative difference from the value at the finest metric, against sigma. Sigma is the README's plain average, plus the volume-weighted one.

**Verdicts, for metrics at sigma about 0.02:**
- enough: every mass within 1% of the finest value on both shapes;
- not enough: any mass off by more than 5%;
- otherwise partial. The largest sigma that keeps all masses within 1% and within 5% is reported either way.

**Checks that must pass first**
1. The published masses of shape 1 have ratio 0.009/0.016 (0.515 to 0.613 with rounding), and full/reference ratios of about 1.29 and 1.23. One charge combination must fit within rounding.
   Overall factors of convention are not compared.
2. Every harmonic norm is at most its reference norm (it is a minimum).
3. The masses change by less than 1% when the basis for the forms is enlarged, and the scatter over independent point samples is reported.
4. lambda is unchanged, within sampling error, when an exact piece is added to a form.
If check 1 fails, the curve is still reported but labelled as unvalidated.

**Known limits.** One model, two shapes. The finest metric stands in for the exact one, so errors shared by all metrics are invisible. CPU only, no Kaggle hours.
