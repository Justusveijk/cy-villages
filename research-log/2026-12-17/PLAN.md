# PLAN — Night 2 (17 Dec 2026): balls or slices, for the classical method

Written before any code ran. Idea from engineering (reduced-basis methods, Kolmogorov n-widths;
Cohen & DeVore, arXiv 1502.06795: holomorphic maps inherit fast width decay from their parameter set).

## Question
When the quintic's coefficients move in a random direction, does the balanced metric (k=3, 35x35
matrix h) move in a few shared directions ("slices": a village is long along most input directions and
short along a few) or in as many directions as there are inputs ("ball")?

## Method
- Base c0 = recipe(0) as on night 1. 60 random unit directions d_i in coefficient space (126 complex).
  Shapes c0 + 0.05 d_i, renormalised (small step, near-linear regime).
- Variance reduction (from Monte Carlo practice, "common random numbers"): every shape uses the same
  random lines for its points, so sampling noise largely cancels in differences.
- Response vector r_i = h(c_i) - h(c0) (real and imaginary parts of the upper triangle). Stack into R (60 rows).
- Noise floor: h of the base from 8 independent point sets (no common numbers), and the residual noise
  with common numbers measured by repeating 4 shapes with a second line set.

## Statistics (fixed now)
1. Singular values of R. Effective dimension = participation ratio (sum s^2)^2 / sum s^4, and the number of
   components for 90% of the variance. Reference: the same numbers for a 60 x 1190 Gaussian matrix.
2. Operational test: build the input direction of the top and the bottom singular vector
   (d = sum_i v_i d_i, normalised), and two random directions. Move eps = 0.2 along each and measure the
   zero-shot penalty (sigma of base metric / sigma of own metric), 2 signs each.

## Predictions / thresholds
- "Slices" if participation ratio < 10 AND the zero-shot penalty along the bottom direction is
  < 1/2 of that along the top direction (excess over 1). "Ball" if PR > 30 and penalties within 30%.
  Anything else: "intermediate", reported as such.
- If the response is not above the noise floor (top singular value < 3x the noise level), the result is
  INCONCLUSIVE.

## Trials
One base, one k, one step size for the main result.
