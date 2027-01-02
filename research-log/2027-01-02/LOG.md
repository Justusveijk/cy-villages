# Night 18 — 2 Jan 2027

**Result: INCONCLUSIVE, with a useful limit. Sweeping toward a singular (nodal) symmetric shape, the
classical metrics at k=2 and k=3 do not see the singularity at all: their error stays flat and the
last village reaches all the way to distance 0.003 from the singular shape. The cost of approaching a
conifold, if any, lives at accuracies beyond these metrics.** By Claude (AI), CPU. Plan: PLAN.md
(written first). Code: `scripts/singular_inv.py`, `scripts/sweep_sing.py`.

## Singular shape (singular.txt)
Invariant cubics singular at a random point z*: 5 independent linear conditions on 12 coefficients
(rank 5 as expected), 7-dim solution space, one seeded choice c_s saved as c_singular.npy.
|P(z*)| = 7e-15, max|dP(z*)| = 2e-14, and the 8 group images of z* are singular too (5.6e-14): a
symmetric shape with a 9-node orbit (one node on the quotient). Degeneration score (1st percentile /
median of |grad P| on 30k points): 0.45 vs 0.60 for base 0.

## Sweep (report.txt, report_k3.txt)
Great circle from base 0 to c_s, length 1.47 rad; 8 shapes on the first 80%, then 15 shapes at
distance d from 0.29 down to 0.003 (geometric).
| | k=2 (60k points) | k=3 (120k points) |
|---|---|---|
| own sigma, smooth part (d > 0.5) | 0.190-0.195 | 0.115-0.120 |
| own sigma, d = 0.16 (peak) | 0.218 | 0.129 |
| own sigma, d <= 0.01 | 0.207-0.208 | 0.123 |
| reach toward c_s, d > 0.5 | 0.34-0.67 | ~0.17 |
| reach toward c_s, d 0.1-0.3 | reaches the end | 0.06-0.09 |
| reach toward c_s, d < 0.09 | reaches the end | reaches the end |
| iterations | 8-9 | 7-10 |
The single k=3 reach of 0 at d = 0.46 is one penalty just above 1.5 at the next shape (0.17 away);
treat as noise at that grid spacing.

## Reading against the plan
The plan's reach ~ d^beta fit needs villages that shrink toward c_s. They don't: below d ~ 0.09
(k=3) or 0.29 (k=2) one village covers the rest of the way, and own sigma flattens instead of
growing. So none of the three readings (log / power / finite) can be tested: **inconclusive**. The
3-point fit the script printed (beta -0.77) is not meaningful and is not used.

## Why, and what it means
A node's curvature sits in a region of size ~ d (shrinking with distance to the singular shape);
degree-k balanced metrics resolve scales ~ 1/sqrt(k) and 10^4-10^5 random points rarely land there,
so at k <= 3 the singular shape looks like any other. This matches Berglund, Butbaia, Hubsch,
Jejjala, Mayorga Pena, Mishra, Tan, "Machine Learned Calabi-Yau Metrics and Curvature"
(arXiv 2211.09801, abstract read): high curvature clusters near singular points, i.e. only methods
that resolve that region see it.
Consequence for sweeps (night 17): at sigma ~0.1-0.2 a route ending on a conifold is no more
expensive than a smooth one. Whether that survives at sigma 0.02 (where the Yukawa step lives) is
the real question and needs networks or far more points near the node.

## Limits
One singular shape, one path, classical k <= 3; sigma is an average over points, so it can miss
localised error by construction (a local error measure near z* would be the next CPU check).

## Correction noted for nights 15-16 (from the GPU reach study, PR 11, reach/RESULTS.md, 31 Dec)
Nights 15-16 counted villages with a box formula (product over directions of 1.4 / 2r). That ignores
that errors along several directions add up, so it undercounts: PR 11's covering estimate (share of
directions covered, sin(r)^22) gives at least 10^11-10^12 at sigma 0.08. The 10^2 (night 15) and
10^7 (night 16) whole-family counts are too low and are superseded by PR 11. Night 17's path counts
are measured directly on a 1-D path, so the box formula does not enter; only its extrapolation to
sigma 0.02-0.08 uses night 16's exponent.
