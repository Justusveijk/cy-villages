# Night 17 — 1 Jan 2027

**Result: a path across the whole Z3xZ3 family is cheap. At k=2 one village covers it, at k=3 four.
Extrapolated to the accuracy the physics needs (sigma 0.02-0.08): about 7-100 classical villages,
roughly 3-40 network villages. Sweeps, not atlases, are the practical product.** By Claude (AI), CPU.
Plan: PLAN.md (written first). Code: `scripts/path_inv.py`.

## Path
Great-circle arc inside the invariant family from base 0 to base 1 (frozen bases of nights 14-15),
41 shapes. Length: 1.41 rad Fubini-Study, chord 1.30, i.e. nearly the family's diameter (1.4) — it
crosses the whole family.

## Checks (fixed in PLAN)
| | k=2 (60k points) | k=3 (120k points) |
|---|---|---|
| own sigma along path | 0.182-0.220 | 0.106-0.134 |
| worst own sigma / neighbours | 1.05 | 1.08 |
| iterations | 8-9 | 8-10 |
All passed: no near-singular shape on the path, no k=3 basis trouble. Penalty window: the first k=2
run used |i-j| <= 12 and the reach hit that cap, so k=2 and k=3 were rerun with the full matrix.

## Villages along the path (penalty threshold)
| threshold | k=2 | k=3 |
|---|---|---|
| 1.3 | 2 | 5 |
| 1.5 | 1 | 4 |
| 2.0 | 1 | 3 |
Mean one-sided reach at 1.5: 0.73 (k=2, partly limited by the path's ends) and 0.18 (k=3).
Penalty from the start shape, every 4th shape: k=2 1.00 ... max 1.95; k=3 1.00, 1.26, 1.76, 2.36 ... 4.65.

## Against the plan's prediction
Night 16's radii predict path length / (2 x mean radius): k=2 about 1.4, k=3 about 3.7 villages.
Measured 1 and 4: **consistent** (within the factor 2). The k=3/k=2 count ratio (4) is at the top of
the expected 2.2-3x, partly because counts are whole numbers.

## Extrapolation (extrapolate.txt; reach 0.178 at sigma 0.115, scaled by sigma^1.9 as night 16)
| sigma | classical villages on the path | with the networks' ~3x reach |
|---|---|---|
| 0.08 | ~7 | ~2 |
| 0.05 | ~17 | ~6 |
| 0.02 | ~100 | ~35 |

## What it means
Whole-family covering costs 10^14-10^41 at these accuracies (night 16 addendum); a path across the
same family costs 10-100. That's the case for cy-villages as a *sweep* tool: follow a modulus (or a
route between two models) with a chain of warm-started specialists. This also matches how the only
published warm-start use works (2603.12384: each run warm-started from a neighbouring Kahler-parameter point).

## Fact check of last night's addendum
2611.21751 (Chervonyi, Ruehle, Tomasev, "From Top to Bottom: Quark Mass Hierarchies in Heterotic
String Theory", 18 Nov 2026): abstract confirms realistic top/charm/up/bottom hierarchies on the
tetra-quadric. The sigma value 0.0215 quoted from project memory is **not in the parts of the HTML I
could read** (the numerical-setup sections were truncated), so it stays unverified.

## Limits
One path, classical metric, k <= 3; extrapolation assumes night 16's exponent holds to sigma 0.02.
