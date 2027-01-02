# Ideas backlog

Status: [done] tried, see the dated log; [next] queued; [later] needs GPU, cymyc, or a supervisor's input.

## Tried
- [done 16 Dec] **Donaldson control.** Does "slope, not cliff" hold for the classical balanced-metric
  method, which has no neural network and a unique fixed point? See 2026-12-16/LOG.md.

- [done 17 Dec] **Solution-manifold width (balls vs slices, classical method).** Effective dimension
  ~17 of 60 sampled directions; stiffest direction costs ~15x more than the softest. See 2026-12-17/LOG.md.
- [done 17 Dec] k=4 finished: penalty grows with k at every eps >= 0.1.

- [done 18 Dec] **Coordinate changes removed.** Soft directions are not gauge; lopsidedness survives
  (PR 19, ~9x spread). Pure coordinate changes cost as much as real moves. See 2026-12-18/LOG.md.

## Queued (CPU-feasible)
- [done 19 Dec] **Stiff subspace across bases: partly shared** (overlap 0.42-0.46 vs chance 0.17,
  ceiling 0.99); lopsidedness itself is the same at every base. See 2026-12-19/LOG.md.
- [done 20 Dec] **Overlap vs distance:** 0.93 / 0.77 / 0.61 at 0.1 / 0.3 / 0.6; half-way ~0.4.
- [done 21 Dec] **Coverage estimate:** lopsided 10^29-10^105 villages vs isotropic 10^90-10^171.
  Whole-family covering is out of reach; target physically relevant regions. See 2026-12-21/LOG.md.
- [done 22 Dec] **Target region:** X^{3,3} (three-generation, split-bicubic Z3xZ3 quotient, 3 moduli)
  needs ~10-1000 villages; the (2,11) bicubic quotient ~10^4-10^11. See 2026-12-22/LOG.md.
- [done 23 Dec] **Bicubic CPU sampler**, validated (intersection-number test + two samplers agree).
- [done 24 Dec] **Balanced metrics on the bicubic:** penalty steepens with k toward the network curve.
- [done 25 Dec] **Radius vs sigma:** classical radius ~ sigma^1.7-1.9; networks ~3x above the trend.
- [done 26 Dec] **Fair comparison:** pooled village fit widens the classical radius only 1.03x; the
  networks' advantage is not the training set.
- [next, GPU] Zero-shot radius of the new network setup (sigma 0.02) vs the classical sigma^1.8 trend.
- [done 27 Dec] **Lopsidedness on the bicubic:** PR 21 of 60, ~6x spread; random moves near the stiff end.
- [done 28 Dec] **Z3xZ3-invariant family built** (11 moduli, free). 29 Dec: generators corrected, freeness redone.
- [done 29 Dec] **Lopsidedness inside the invariant family:** complete spectrum, PR 8.5 of 22, softest
  direction free, stiffest +47%; in-family moves ~16% cheaper than generic. See 2026-12-29/LOG.md.
- [done 30 Dec, SUPERSEDED by PR 11: box formula undercounts; >=10^11 at sigma 0.08] **Coverage of the 11-modulus family:** ~10^2 classical villages (10^1-10^3); ~10^11 if
  radii shrink to network accuracy (rough). Stiff directions partly shared at a second base (0.40 vs
  chance 0.10). See 2026-12-30/LOG.md.
- [next, GPU] Network lopsidedness and radius inside the invariant family (replaces the 0.22 guess).
- [done 31 Dec] **Radius vs k inside the family:** k=3 radii 0.45x (stiff) and 0.34x (middle) of k=2,
  matching the sigma^1.8 trend; count 10^2 -> 10^7; slab gets rounder with accuracy. See 2026-12-31/LOG.md.
- [done 31 Dec] Needed sigma taken from the precision-gap thread (0.02-0.08): whole family 10^14-10^41.
- [done 1 Jan] **Path across the family:** 1 village (k=2), 4 (k=3); extrapolated ~10-100 at sigma
  0.02-0.08. Sweeps are cheap, atlases are not. See 2027-01-01/LOG.md.
- [next, GPU] A real sweep: chain of warm-started network villages along this path, count vs prediction.
- [next, CPU] Which paths matter physically: the conifold route from the (2,11) quotient to X^{3,3}
  (Triadophilia 0706.3134) as the sweep target.
- [done 2 Jan] **Sweep toward a nodal symmetric shape:** inconclusive; k=2,3 metrics don't see the node
  (flat sigma, last village reaches d=0.003). See 2027-01-02/LOG.md.
- [next, CPU] Local error near the node: sigma restricted to points within distance r of z*
  (importance-sample near z*) vs d. Tests whether the average sigma hides a local blow-up.
- [next, GPU] Same sweep with networks at sigma ~0.02.
- [done 28 Dec] **Z3xZ3-invariant family built and verified** (11 moduli, free action). scripts/z3z3.py.
- [next, CPU] Lopsidedness inside the invariant family (11 directions only, so all of them can be measured).
- [next, GPU] **Lopsidedness in the real networks:** 20-30 directions on the bicubic, specialist A,
  zero-shot sigma along classical-stiff vs classical-soft directions. Can the cheap classical axes
  predict where the networks are fragile? That would make the CPU method a planning tool.
- [next] **Canonical form for recipes** (fix PGL(3)xPGL(3) on the bicubic) and check that the router
  fingerprint is invariant under coordinate changes. CPU part now; network part needs the GPU.
- [next] **Anisotropic tiling estimate:** combine the stiff/soft spectrum with the radius to estimate how
  many villages cover a region, vs. the isotropic count.
- [was next] **Solution-manifold width (from engineering: reduced-basis methods / Kolmogorov n-width).**
  Compute balanced h-matrices for ~50 shapes around a base, SVD them, and ask how many directions
  the family of solutions really uses. Answers Magdalena's "balls vs slices" for the classical method,
  and gives a cheap estimate of how many villages cover a region. Compare random directions vs
  directions between village centres.
- [next, started 16 Dec: k=3,4 show the penalty growing with k] **Higher-k Donaldson to see if the flat zero-shot region shrinks as accuracy improves.**
  If the flat region scales with the truncation error, the NN "linear from the start" decay is just
  what happens at higher accuracy, not an NN artefact.
- [next] **Coverage estimate.** From the measured radius, count how many villages of radius r cover the
  bicubic coefficient sphere (mod phase and the PGL(3)xPGL(3) action, which removes 16 of 100 dims),
  as an order of magnitude with stated assumptions.
- [next] **Linear mode connectivity (from deep learning, Frankle et al. 2020).** Are a specialist and its
  warm-started child in the same loss basin (no barrier on the straight line between weights), while
  a scratch network is in another? This would explain why warm-start *ends* better at eps 0.2.
  Small networks on CPU first.

## Later
- Second family (2,4) in P1xP3, balls vs slices with the real networks, transfer curve: need GPU (compute thread).
- Yukawa ratio on the Z3xZ3 bicubic quotient with cymyc: warm-started vs scratch metric.
- Track C (DESI dark energy vs swampland slope) and black-hole superradiance from public LVK spins:
  CPU-feasible public-data runs, outside cy-villages.
- Symbolic regression of the transfer curve itself (the method of 2603.12384 / 2606.28487 applied to
  "warm-start gain vs distance").

## Papers checked (arXiv pages read)
- 2603.12384 Constantin, Lukas, Nutricati: Kahler moduli only; complex structure fixed; warm-start from
  neighbouring t1/t2 point: first run 240 epochs, later runs 10 epochs. Calls complex-structure
  extension "highly desirable" future work.
- 2606.28487 Constantin, Lee, Lukas, Nutricati (26 Jun 2026): analytic metrics with complex-structure and
  Kahler dependence via ansatz + symbolic regression; tested on a one-parameter bicubic family. No warm-start.
- 2611.33311 Jejjala, Mayorga Pena (review): has a section "Metrics across moduli space"; the parts read
  contain no statement on warm-start transfer across complex structure.
- 2602.07834 Eng: Fermat quintic only; "transfer" is across degree k, not across shapes.
- 2511.02481 NOWS (neural operator warm starts for iterative PDE solvers): other-field analogue of the
  village idea, a cheap learned guess handed to a classical solver.
