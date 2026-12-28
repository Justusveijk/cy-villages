# PLAN — Night 13 (28 Dec 2026): build the Z3xZ3-invariant bicubic family and verify it

Written before any code ran. Night 7's target (2,11) is the bicubic divided by a freely acting Z3xZ3
(Candelas-Davies 0809.4681, Hodge numbers checked there). The generators are not in the parts of
0809.4681 or 1010.1878 I could read tonight, so I construct the standard candidate and verify it
myself rather than trust memory:
  g1: x_i -> x_{i+1}, y_i -> y_{i+1};   g2: x_i -> w^i x_i, y_i -> w^{a i} y_i  (w = e^{2 pi i/3}, a = 1 or 2).

## Checks (fixed now); the candidate counts as verified only if all pass
1. Invariant cubic count: dimension D of polynomials invariant up to a common character, for every
   character sector. h21 of the quotient = D - 1 (continuous symmetry left is only the overall scale,
   since each factor's group action is irreducible). Need 11, i.e. D = 12.
2. Freeness: every one of the 8 non-identity elements has its fixed points in P2xP2 off a generic
   invariant X (|P| at each fixed point well above round-off, for 5 random invariant P).
3. Smoothness spot-check: dP != 0 at sampled points of a random invariant X (min |dP| over 20k points).
