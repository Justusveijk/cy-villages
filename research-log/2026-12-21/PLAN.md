# PLAN — Night 6 (21 Dec 2026, small night): how many villages would cover the space?

Written before computing. Arithmetic only, from nights 1-5 (quintic, classical metric).
Statistic: log10 of the number of villages needed to cover the moduli space (unit sphere mod phase,
coordinate changes removed: 101 complex = 202 real dimensions for the quintic, 83 complex = 166 real
for the bicubic) at a fixed allowed zero-shot penalty, isotropic vs lopsided.
Inputs: village radius r (distance where the penalty reaches the allowed level), number of stiff real
dimensions m, and how much farther the soft directions tolerate (s). Ranges, not point values:
r in {0.2, 0.4}; m from PR ~19 of 60 scaled to the full space (~32 complex = 64 real); s = 3 (penalty
quadratic in distance) or 9 (linear), from night 3's 9x penalty spread.
Covering number of a d-ball of radius R by r-balls ~ (R/r)^d (order of magnitude, ignores constants).
