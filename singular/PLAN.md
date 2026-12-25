# Plan: does an input that knows where the shape is nearly singular help the villages? (25 Dec 2026)

Written before any GPU run. Work by Claude (AI) for Justus van Eijk. Follows the side result in requirement/RESULTS.md.

**Idea.** s = |dp|^2 (the size of the gradient of the shape's own polynomial, scale-free) is small where the shape is nearly singular, and that is where the metric changes fastest.
The network (96x3, optimizer/small_gn.py) gets three extra inputs log(s/s0 + c), c = 0.02, 0.2, 1, with s0 the typical s on the training points. Nothing else changes.

**Arms**, each a village base (450 s) and then shape r0.2_0 started from that base (600 s), 45k points, Kaggle T4:
- N: current network;
- S: with s of the shape itself;
- W: control, with s of an unrelated polynomial. Same cost and size, but the information is wrong.
Villages A and B. N and S with seeds 0 and 1, W with seed 0. Ten chains, about 1.5 to 2 hours of one Kaggle session.

**Score.** Kappa-corrected sigma on 20,000 fresh points in cymetric's own model (optimizer/rescore.py). Arm means over seeds.

**Verdicts** (gain = 1 - sigma_S/sigma_N on r0.2_0):
- helps: gain at least 25% in both villages, and W gains less than half of what S gains;
- null: gain below 10% in both villages;
- otherwise partial.
**Checks.** N on village A must land in 0.018 to 0.023 (earlier 0.0204). Metric positive on the fresh points. The new input must agree between coordinate patches (patch loss below 1e-5).
All chains are reported, failed ones too. CPU smoke tests may fix bugs but not choose settings.
