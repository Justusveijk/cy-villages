INCONCLUSIVE (small gain near the village centre, below the pre-registered 5% bar; no gain further out)

# Fixed coordinate form for recipes: does it make villages bigger?

18 Dec 2026. Runs by Claude (AI) on a 4-core CPU, zero-shot only, specialist A from `weights/`,
20 000 points per shape. Plan and thresholds: `PLAN.md` (written first). Raw log:
`results/canon_zeroshot_log.csv`; table: `results/summary.txt`.

## What was built
`canon.py`: `align(c, base)` finds the coordinate change x -> A x, y -> B y on P2 x P2 that brings a
recipe as close as possible to the village centre (same manifold, by construction). `group='U'`
restricts to rotations. Checks: the coordinate action is exact (3e-14), the coordinate directions
span 16 + 1 dimensions as they should, and shapes moved by a known coordinate change are aligned
back to distance < 1e-6 (6 of 6).

## Results

**1. Shapes written in different coordinates: big win (injection test passed).**
Three village-A shapes put through a random coordinate change of size 0.3:

| shape | original | coordinates changed | changed, then aligned |
|---|---|---|---|
| A_0 | 0.051 | 0.267 | 0.050 |
| A_1 | 0.050 | 0.323 | 0.052 |
| A_2 | 0.056 | 0.393 | 0.053 |

The specialist is 5-8x worse on the same manifold in other coordinates, and alignment fully recovers it.

**2. Ordinary village growth: small.** Radius shapes of README section 2 (same seeds), mean of 3 per eps,
zero-shot sigma:

| eps | raw | full alignment | rotations only | R full | R rot. | recipe dist raw -> full |
|---|---|---|---|---|---|---|
| 0.1 | 0.0783 | 0.0749 | 0.0777 | 1.045 | 1.007 | 0.100 -> 0.092 |
| 0.2 | 0.1308 | 0.1259 | 0.1300 | 1.041 | 1.006 | 0.198 -> 0.181 |
| 0.4 | 0.2337 | 0.2306 | 0.2320 | 1.015 | 1.007 | 0.381 -> 0.345 |
| 0.8 | 0.3800 | 0.4328 | 0.3794 | 0.882 | 1.002 | 0.673 -> 0.585 |

Point-sampling noise: 1.0% per shape (4 seeds), about 0.8% on R. Rule from the plan: "bigger" needs
R >= 1.05 at eps 0.2 and 0.4. Not met (1.041, 1.015). "No gain" needs R within 1.7% of 1 at both:
not met at 0.2. So: inconclusive, a real but small gain near the centre. In radius terms the village
grows about 5% at eps 0.2 (the aligned sigma equals the raw sigma at distance about 0.19 instead of 0.20).
Rotations only: no gain within noise at any eps.

## Why the gain is small
A random perturbation puts only about 19% of its weight in coordinate directions, so alignment
removes 5-15% of the distance. Removing the rest of the coordinate freedom (the non-rotation part)
also changes the Fubini-Study reference metric the network corrects, which costs accuracy; at eps 0.8
that cost wins (alignment there needs changes with condition number up to 1.4).

## What this means for cy-villages
1. **Use it at the door.** Any recipe that comes from another source (CICY lists, papers, another
   coordinate convention) must be aligned to the village centre before routing and zero-shot use;
   otherwise the specialist is up to 8x worse on a shape it already knows. Cheap: about 3 s per recipe.
2. **It does not make villages much bigger** for shapes generated as base + noise: about 4% at eps <= 0.2,
   nothing at 0.4, worse at 0.8. Night 3's "bigger for free" was too optimistic.
3. Not worth GPU hours to retrain specialists on aligned shapes: village members (eps 0.05) carry even
   less coordinate weight.

## Not checked
Warm-start (fine-tuning) after alignment; the router fingerprint on coordinate-changed shapes (it
uses the Fubini-Study sigma, which also depends on coordinates, so it likely needs the same alignment);
other villages than A; a global canonical form (Kempf-Ness minimal norm) instead of village-relative
alignment.

## Trials
One injection run, one radius run with two alignment arms (the rotations arm added after seeing the
first, logged in PLAN.md), noise checked once (first attempt broken, fixed and rerun).
