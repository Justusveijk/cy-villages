# PLAN — Night 16 (31 Dec 2026): does better accuracy shrink villages inside the Z3xZ3 family?

Written before any code ran. Night 15 counted ~10^2 villages at classical k=2 accuracy (sigma ~0.19)
and guessed ~10^11 at network accuracy by borrowing night 10's generic-bicubic ratio. Tonight measures
one step of that scaling inside the family, with no networks: balanced k=3 (sigma ~0.12).

## Method
- Base 0 of night 14 (invariant, seed 0). k=3 upstairs: 99 sections, dropping the degree-(3,3)
  monomial where the base's coefficient is largest (the relation P = 0; night 9's fix, here keyed to
  this base instead of recipe(0)). 120k points (memory), 2 workers.
- Directions: night 14's k=2 principal directions 0 (stiffest) and 8 (middle), same signs as night 15.
- Penalty at distance 0.1, 0.2, 0.4, 0.8; radius at penalty 1.5 by log-linear interpolation (night 15).
- Checks: k=3 sigma at the base must be below k=2's (night 9: 0.19 -> 0.12); warm == cold at the base
  (unique fixed point); iterations > 5 (night 9's singular-matrix symptom was 2 iterations).

## Reading (fixed now)
- Night 10's trend r ~ sigma^1.7-1.9 predicts the k=3/k=2 radius ratio (sigma3/sigma2)^1.8.
  "Trend holds in the family" if the measured ratio for direction 0 is within a factor 1.3 of that
  prediction; "shrinks faster/slower" otherwise.
- Count update: rescale night 15's radii by the measured ratio (direction 0 and 8 separately, others
  by the nearer one), recount with D = 1.4, and extrapolate to sigma 0.045 (networks, README sec. 2)
  with the measured exponent. Labelled as extrapolation.
