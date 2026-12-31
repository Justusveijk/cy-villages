# Plan: do trained networks keep their reach inside the symmetric family?

31 Dec 2026, written before any measurement. Work by Claude (AI) for Justus van Eijk.
**Question.** Night 16 (`research-log/2026-12-31`) counted villages for the 11-parameter Z3 x Z3 family with the classical method. At sigma 0.08 it gives 10^14 villages, or about 10^3 *if* networks keep the 3 times larger reach seen on
general bicubics. That bonus was never measured in this family, and never with the present networks. Both are measured here.

## Shapes and networks
- Four centres in the family: n0, n1 (the two bases of nights 14 to 16) and c0, c1 (the two villages of the mass calculation, `yukawa/`). n and c shapes use two versions of the same family that differ by phases of the y coordinates.
- Recipe S of `yukawa/PLAN2.md` (96x3, 45k + 30k points, log|dp|^2 input, 36 steps), two seeds per centre. Control: the plain recipe N on n0 and c0.
- Every step is stored, so a *loose* network is the first step with held-out sigma at most 0.08 (or 0.05). *Sharp* is step 36.
- Sigma here is weighted with the Omega volume, the definition of nights 8 to 16. Zero-shot: the centre's network used unchanged on the new shape (recipe S reads the new shape's polynomial, no training).
- Distance e is a coefficient step before renormalising, as in nights 14 to 16.

## Part 1. The bonus (n0, comparable one to one with night 16)
Reach = distance where zero-shot sigma is 1.5 times the network's own, on night 14's classical directions 0 (stiffest) and 8 (middle), mean over both signs, log interpolation on e = 0.025, 0.05, 0.1, 0.2, 0.4, 0.8.
Classical trend at own sigma s: 0.106 (s/0.1149)^1.62 and 0.244 (s/0.1149)^2.19. Bonus = reach / trend at the network's actual s.
- **Holds**: loose (0.08) S networks have a bonus of at least 2 in both directions and both seeds.
- **Lost**: below 1.5 in either direction (mean of seeds). Otherwise **partial**.
Own sigma is taken at the centre. Check: two shapes at e = 0.2 (directions 0 and 8) trained from scratch must have own sigma within 25% of the centre's.

## Part 2. The count, measured directly
A village covers all shapes on which its sharp network has sigma at most T, untrained. Main T = 0.08; also 0.03, 0.05, 0.12.
The family is CP^11 (coefficient lists up to scale), so the covered fraction is p = mean over directions u of sin(r(u))^22, with r(u) the angle at which sigma passes T. **N = 1/p is the smallest possible number of villages**; random placement needs 3/p for 95%.
Directions are drawn from the village's own ellipsoid (matrix G from finite differences) with the exact weight back to uniform: 300 pilot directions, then 400 from the ellipsoid refitted to the pilot reaches (these give the answer); 10 angles from 0.03 to 1.4, 4,000 points.
- *About a thousand is right*: geometric mean of N over the four centres between 10^2 and 10^4. *Wrong*: above 10^5. Otherwise *open*.
- Night 15's box formula (product of 1.4/(2r) over 22 axes) is reported too. It ignores that errors along different axes add up: a corner of such a box lies far outside the village. So I expect N to be larger than the box count.

## Part 3. Is sigma 0.08 good enough for masses here?
The 1% at sigma 0.08 comes from another manifold. In this family the runs of 28 Dec already show untrained village networks 1 to 4% off in m2/m1 at sigma 0.06 to 0.12 (distance 0.2).
New: m2/m1 for the S networks of c0 and c1, untrained, at distances 0.05 and 0.1 along the same line. Result: the largest sigma at which every tested point (old and new) is within 1%. The count is then also given at that sigma. No pass limit.

## Checks that must pass, or the part is INCONCLUSIVE
1. Estimator on a made-up village (known ellipsoid, 22 dimensions): p within 25%.
2. Zero-shot at distance 0 equals own sigma within 5%; a global phase change costs nothing (below 1%).
3. Null: the network of another centre must be above T = 0.12 on this centre.
4. 200 uniformly random directions: the share with sigma at most 0.08 at fixed angles must agree with the weighted estimate within 3 standard errors.
5. Effective sample size of the weighted directions at least 40 of 400.
6. The metric stays positive: number of non-positive points is reported for all shapes counted as covered.

## Cost
About 2.5 hours of Kaggle (2x T4); 11.2 of 30 weekly hours are left. Stops itself at 5 hours.

## Follow-up after the first results (31 Dec, written before it was run)
Two checks of Part 2 failed: the effective sample is 8 to 55 instead of 40 at T = 0.08, and at small angles the weighted directions missed the stiff side of the village (check 4). By the rules above Part 2 is INCONCLUSIVE as first run.
`recount.py` repeats it (n0, c0 on CPU; n1, c1 on Kaggle) with the stored networks (seed 0) and a wider mixture of directions: 5 x 300 new directions per centre, drawn from the fitted ellipsoid with its axis costs raised to the powers 1, 0.75, 0.5, 0.25 and 0 (0 is uniform), all weighted by the one mixture density.
T = 0.08 only, new points, none of the old directions. Same limits: effective sample at least 40 in all centres, check 4 within 3 standard errors at angles 0.15, 0.21 and 0.3, and the verdict limits 10^4 and 10^5 unchanged.
