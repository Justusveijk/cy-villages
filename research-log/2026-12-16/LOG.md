# Night 1 — 16 Dec 2026

**Result: REPLICATION-style control, INCONCLUSIVE on the bigger question (reasons below).**
Runs done by Claude (AI) on a 4-core CPU, no GPU. Plan written first: `PLAN.md`.

## What was asked
Does the cy-villages finding ("transfer fades as a slope, not a cliff") need neural networks, or does
the classical balanced-metric method (Donaldson 2005) show it too? The classical method has a unique
answer per shape, so it separates "geometry" from "training".

## Reading (checked against arXiv pages tonight)
- Closest prior work is still Kahler-moduli warm-starting (2603.12384: 240 epochs for the first point,
  10 for each next one, complex structure fixed and named as future work) and symbolic-regression
  metrics on a one-parameter bicubic family (2606.28487). Nothing found that measures transfer across
  complex structure in many directions. The Northeastern student's work was not found in public.
- Other-field analogue: neural-operator warm starts for classical PDE solvers (NOWS, 2511.02481).

## Experiment
Generic quintics, base + eps*noise, 3 shapes per eps, Omega-weighted T-operator, 40-50k training points,
30k validation points per shape. Self-check: Fermat quintic Fubini-Study sigma = 0.374 (published
value about 0.375), and balanced sigma falls with k (0.28, 0.20, 0.13 for k = 2, 3, 4).

Zero-shot penalty = sigma of the base's metric on the new shape / sigma of the shape's own metric.
Mean over 3 shapes (k=4 at eps 0.4 is one shape; eps 0.8 missing, see below):

| eps | k=3 (sigma ~0.21) | k=4 (sigma ~0.15) | neural specialist, bicubic (sigma ~0.045, README sec. 2) |
|---|---|---|---|
| 0.02 | 1.01 | 1.01 | 0.8 |
| 0.05 | 1.00 | 1.02 | 1.0 |
| 0.1  | 1.03 | 1.10 | 1.6 |
| 0.2  | 1.15 | 1.33 | 2.8 |
| 0.4  | 1.36 | 1.85 | 5.1 |
| 0.8  | 1.82 | — | 8.4 |
| null: stranger's metric on an eps-0.1 shape | 2.40 | — | |

Iterations to converge (relative change < 1e-4): cold 10-13, warm 8-12. Warm-start saves 1-2
iterations (about 15%) up to eps 0.2 and nothing from eps 0.4. Stranger start: 1 iteration *more*.
Final sigma warm = cold to 4 digits in every run (unique fixed point, prediction P1 held).
Monte Carlo noise: base sigma over 3 point sets 0.211-0.215 (k=3), 0.151-0.155 (k=4).

## What it says
1. **Slope, not cliff, holds for the classical method too** (P2 held): the penalty rises smoothly,
   and a stranger's metric is worse than plain Fubini-Study. So the smooth fade is at least partly
   geometry, not a quirk of the networks.
2. **The penalty grows as the method gets more accurate.** At eps 0.2 the penalty goes 1.15 -> 1.33
   from k=3 to k=4, and the networks (far more accurate) sit at 2.8. Consistent with: the more precise
   the metric, the sooner a neighbour's metric stops being good enough. Two k values only, different
   families, so this is a trend to test, not a result.
3. **Warm-start cannot end better in the classical method** (unique fixed point). The cy-villages
   finding that warm-start *ends* better at eps 0.2 (0.039 vs 0.055) therefore has to come from the
   network's training, not from the geometry. That sharpens the question for the linear-mode-
   connectivity idea in IDEAS.md.
4. Warm-starting Donaldson barely saves time (its iterations are cheap and few); the cost there is in
   k and point count. Warm-starting pays off for networks because training is the expensive part.

## Limits
Quintic, not the bicubic; k = 3, 4 only (sigma 0.15-0.21, far above the networks' 0.045); one base
shape; 3 shapes per eps. The k=4 run was cut at eps 0.4 (1 of 3 shapes) when the cloud machine
restarted; eps 0.8 at k=4 is missing. The h-matrix itself carries about 9% Monte Carlo noise
(`init_gap` at eps 0.02), which caps how small a warm-start benefit can be seen.

## Trials
2 (k=3 full, k=4 partial) plus one k=2 smoke test, which had a bug in the null (stranger warm-started
onto itself); fixed before the logged runs.

## Next
Finish k=4 at eps 0.4-0.8 and add k=5 (126 sections) in the background, then the solution-manifold
width test from IDEAS.md.
