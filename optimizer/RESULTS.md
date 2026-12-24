DETECTION (passed pre-registered threshold and the re-score; by the plan's rule the gain is credited mainly to the new network, not to Gauss-Newton)

# A smaller network with built-in symmetry roughly halves sigma

Village A, 24 Dec 2026. Kaggle T4, 45k training and 5k held-out points per shape, sigma as in the README. Work by Claude (AI) for Justus van Eijk.
Network: 96x3 tanh (20,545 weights), inputs z_i conj(z_j)/|z|^2 per P2 so phi agrees between patches by construction, trained with
Levenberg-Marquardt on all points. Size chosen on the base shape only (64x2 0.046, 128x2 0.032, 64x3 0.029, 96x3 0.022).

| shape | current method, scratch | current method, warm | new, scratch (603-610 s) | new, from village (606-609 s) | new, from village after 1 step (10 s) |
|---|---|---|---|---|---|
| eps 0.2, #0 | 0.053-0.059 | 0.040 | 0.0202 | **0.0194** | 0.037 |
| eps 0.2, #1 | 0.053 | 0.038 | 0.0216 | **0.0196** | 0.036 |
| eps 0.8, #0 | 0.057 | 0.053 | 0.0220 | **0.0210** | 0.158 |

Current-method numbers are best-epoch values from README section 3 and the CPU/T4 reproductions; new numbers are final values.

## What it says
- Success threshold (0.030 at eps 0.2) passed on both shapes, and eps 0.8 reaches the same level.
- The village still helps, mostly with speed: sigma 0.0275 after 2 steps (21 s), which scratch needs roughly 200 to 250 s for.
- With this method scratch nearly catches up inside the village (0.020-0.022 against 0.019-0.020). README section 3 says it does not catch up; that
  looks like a property of the old setup, not of the shapes.

## Limits
- Sections above: village A, three shapes, one seed each. The four-village section below adds B, C, D and a second seed.
- Training loss is well below held-out loss, so it overfits. More points should help; not tested.
- The network and the optimiser changed together. The Adam control below separates them, but the loss also changed (squared error here, absolute error in the repo recipe), and that is not separated.
- First test (Gauss-Newton on the old 4x256 network, CPU): null, 0.0536 after 445 s.
- Settings tried: 3 for the first test; 32x2, 48x3 and 64x2 on CPU; 4 sizes on GPU; about 13 runs in total before the final arms.
- sigma is the README's plain average over sampled points, not weighted by volume.

## Checks
- The JAX geometry matches cymetric point by point (largest difference 1e-6) for specialist A.
- `rescore.py` puts a trained network in cymetric's own model. For the small 64x2 CPU network: sigma 0.0585 on 10,000 fresh points against
  0.0575 held-out, patch loss 3e-8 (old network 1e-3), metric positive everywhere sampled.
- Second T4 job, r0.2_0, 96x3 network, scored in cymetric's own model:

| training | sigma held-out | sigma, 10,000 fresh points | weighted, fresh | smallest eigenvalue, fresh |
|---|---|---|---|---|
| Gauss-Newton from village, 308 s | 0.0194 | 0.0205 | 0.0261 | 0.024 |
| Adam from village, 300 s | 0.0240 | 0.0256 | 0.0311 | 0.024 |
| Adam from scratch, 600 s | 0.0298 | 0.0304 | 0.0374 | 0.024 |

Re-score: passed. The metric is positive at every sampled point, and patch loss is about 1e-8 against 1e-3 for the old network.

Control: Adam from scratch reaches 0.0298, just inside 0.030, so by the rule fixed in PLAN.md the gain comes from the network. In numbers for this shape:
old setup 0.053-0.059 from scratch and 0.040 warm; new network with Adam 0.030 and 0.024; new network with Gauss-Newton 0.020 and 0.019. The network gives
roughly three quarters of the improvement and Gauss-Newton the rest. Adam used one untuned learning rate per arm, so its numbers could improve.
The Adam village arm started from a base network trained with Gauss-Newton.

## Four villages, two seeds (24 Dec 2026, one T4 per run, 4 h 4 min for the whole job)

Verdict by the plan: **holds in all four villages.** Mean held-out sigma; eps 0.2 is 2 shapes x 2 seeds, eps 0.8 is 1 shape x 2 seeds.

| village | eps 0.2, from village (240 s) | eps 0.2, scratch (480 s) | eps 0.8, from village | eps 0.8, scratch |
|---|---|---|---|---|
| A | 0.0205 | 0.0224 | 0.0232 | 0.0223 |
| B | 0.0205 | 0.0226 | 0.0225 | 0.0216 |
| C | 0.0197 | 0.0218 | 0.0230 | 0.0234 |
| D | 0.0224 | 0.0240 | 0.0243 | 0.0243 |

- Every from-village run at eps 0.2 lies between 0.0193 and 0.0234 (threshold 0.030). Two seeds differ by 0.0005 on average.
- **Village vs scratch at eps 0.2:** the village run is lower in all 16 matched pairs, by 8.5% on average (standard error 0.5, treating pairs as independent),
  with half the training time. That is under the 10% set in advance, so "scratch does not catch up" is dropped for this setup. At eps 0.8 there is no gain (1.6% higher, 8 pairs).
- **Speed:** from the village, one step (11 to 13 s) gives 0.033 to 0.038 at eps 0.2 and two steps give 0.026 to 0.029. Scratch needs about 20 to 30 steps (4 to 6 min) for that.
- **Re-score in cymetric:** all 12 from-village seed 0 networks on 10,000 fresh points: 0.0201 to 0.0236 at eps 0.2, 0.0225 to 0.0242 at eps 0.8, metric positive everywhere sampled.
- Not covered: a converged old-setup baseline exists only for village A, so the factor of about two is measured there only. The two seeds share the same sampled points.
