# PLAN — Night 8 (23 Dec 2026): a CPU sampler for the bicubic, with a correctness test

Written before any code ran. Nights 1-5 used the quintic because its sampler is textbook. To test
anything on the bicubic (and its Z3xZ3 quotient, night 7's target) without cymetric/GPU, I need my own
point sampler on X in P2 x P2 with correct weights.

## Method
- Sampler A: x Gaussian in C^3 (Fubini-Study-uniform on the first P2); a random line in the second P2;
  the 3 roots of the cubic in the line parameter. By Crofton's formula a random line meets the plane
  cubic C_x = {y : P(x,y) = 0} uniformly in FS length, so the points have density omega1^2 ^ omega2
  restricted to X. Weight to integrate against |Omega|^2: w = |Omega|^2 / (omega1^2 ^ omega2).
- Sampler B: the same with the factors swapped; density omega1 ^ omega2^2.
- Mixed volume forms computed in local coordinates from det(A + tB) (polynomial in t).

## Correctness test (fixed now)
sigma of the Fubini-Study metric J = J1 + J2 on 3 random bicubics (same construction as radius.py),
with 100k points: A and B must agree within 3 combined standard errors (standard error from 5 batches).
Power check: using the wrong density (J^3) in sampler A must disagree with B by more than that.
Cross-check (weak): README says FS sigma is about 0.3-0.4 on these shapes.
