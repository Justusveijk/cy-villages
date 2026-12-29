# PLAN — Night 14 (29 Dec 2026): lopsidedness inside the Z3xZ3-invariant family

Written before any code ran. Uses night 13's verified invariant family (scripts/z3z3.py, a = 1) and
the night-12 machinery (balanced k=2 on the bicubic upstairs, 36 sections, CPU).

## Question
Inside the 11-modulus physical family (the (2,11) quotient's shapes), is the balanced metric's
response still lopsided? And are moves that stay in the family cheaper or dearer than generic moves?

## Method
- Base: a random invariant bicubic (seed 0), normalised. No continuous coordinate change preserves
  the family except overall scale (the Z3xZ3 Heisenberg action on C^3 is irreducible), so nothing
  needs projecting out besides the base itself.
- All 22 real directions: an orthonormal basis of the 11 complex invariant directions orthogonal to
  the base, each taken with factor 1 and i. Step 0.15. Same random lines (CRN) for every shape, 60k points.
- Control: 22 generic directions (all 100 coefficients) at the same base with gl(3)+gl(3) removed,
  same step, same points.
- Noise: 4 invariant directions repeated with a second line set.
- Symmetry sanity check: the base's balanced h must be invariant under the group acting on the 36
  sections: |g h g^H - h| / |h| small compared with the sampling noise between two line sets.

## Statistics
- Complete spectrum (22 of 22 directions): participation ratio (PR) and directions for 90%,
  vs a Gaussian 22-row reference. Stiffest/softest penalty at distance 0.2 (both signs) and one random
  invariant direction.
- Invariant vs generic: mean response per shape, and penalty at 0.2 for random members of each.

## Reading (fixed now)
- Noise must be < 1/3 of the response per shape, else INCONCLUSIVE.
- "Lopsided" if top/bottom excess-penalty ratio > 4 and PR < 11 (half of 22). "Round" if PR > 16 and
  ratio < 2. Otherwise intermediate.
- Invariant moves "cheaper" if their mean response is below the generic mean by more than the noise
  (> 3 noise-se), "dearer" if above; else "same".
