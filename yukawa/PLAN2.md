# Plan 2: repair the metric where the shape is almost singular, then ask again (28 Dec 2026)

Written after RESULTS.md and before any repaired network was trained. Work by Claude (AI) for Justus van Eijk.

**Why.** In the first run village and scratch agreed, but on target c0_0.5 both missed the exact m2/m1 by 8 to 9%. `tail.py` puts the whole miss in the 0.1% of points where |dp|^2 is smallest:
there the trained metric has half to nine tenths of the true volume, and those points carry 17 to 30% of K. The training set has about 45 such points.

**Arms**, all else as before (96x3, 36 steps, seeds 0 and 1, village and scratch, same three targets, new village bases per arm):
- P: 30,000 extra training points from the lowest 15% of |dp|^2 in a pool of 3 million, evenly spread in log(rank), as in family24/tail24.py;
- S: the same points, and log(|dp|^2/s0 + c) as three extra inputs, as in singular/RESULTS2.md.
The first run is the control. Scoring points, solver and exact numbers are the same as in the first run; no scoring point is a training point.

**Verdicts per arm, on m2/m1**
- repaired: for all three targets and both seeds, village and scratch within 1% of each other and both within 1% of exact;
- not repaired: any final network on c0_0.5 still off by more than 4%;
- otherwise partial.
All ten ratios are reported as well. Two arms are tried; both are reported. The village's saving is read from the step 4 networks against the final scratch ones.
**Cost.** About 3.5 hours of Kaggle; 14 hours are left this week.
