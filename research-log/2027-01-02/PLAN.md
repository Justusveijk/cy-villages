# PLAN — Night 18 (2 Jan 2027): a sweep toward a singular shape in the Z3xZ3 family

Written before any code ran. Night 17: sweeping a path through smooth shapes is cheap. But the
physically interesting routes (e.g. the conifold transition from the (2,11) quotient towards X^{3,3},
Triadophilia 0706.3134) end at singular shapes. How fast do villages shrink as a sweep approaches one?

## Build a singular invariant shape
- Pick a point z* in P2xP2 (seeded). Invariant cubics with P(z*) = 0 and all partials zero at z*
  (in the affine patch: P and 4 derivatives; Euler makes the rest follow): 5 linear conditions on the
  12 invariant coefficients -> a 7-dim solution space. Take one (seeded) and normalise: c_s.
- Check: |P(z*)| and max|dP(z*)| ~ round-off; the 8 images g z* are also singular points (symmetry);
  sampling c_s gives points with |dP| -> 0 (compare degeneration score with base 0).

## Sweep
- Great-circle path from base 0 (frozen, night 14) to c_s. Shapes at distance d from c_s (FS angle):
  8 shapes evenly spaced on the first 80% of the path, then 16 geometric d from 0.2x to 0.002x the length.
- k=2 balanced metric (60k points), validation 10k; full penalty matrix between all shapes.
- Local reach at each shape: largest |d_i - d_j| with penalty < 1.5 over all j on each side, taking
  the reach toward the singular end.

## Reading (fixed now)
- Fit reach ~ d^beta on the geometric part. If beta in [0.8, 1.2]: villages needed to reach distance
  d_min grow like log(1/d_min) ("log-divergent": sweeps to a conifold stay cheap, one village per
  factor e). beta > 1.2: power-law divergent (expensive). beta < 0.8: finite.
- Also report own sigma vs d: if sigma itself blows up near c_s, note the k=2 metric stops being a
  fair proxy (then the result is a lower bound on difficulty).
- Null check: penalty matrix diagonal = 1; own sigma on the smooth part matches night 17's range.
