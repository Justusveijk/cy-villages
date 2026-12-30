# PLAN — Night 15 (30 Dec 2026): how many villages cover the 11-moduli Z3xZ3 family?

Written before any code ran. Replaces night 7's borrowed-from-the-quintic guess (10^4-10^11) with
numbers measured inside the family (night 14's complete 22-direction spectrum, balanced k=2, 240k points).

## Part A: radius along each principal direction (base 0 of night 14)
- Directions: principal directions 0 (stiffest), 2, 8, 14, 21 (softest) of night 14's spectrum.
- Penalty (zero-shot sigma / own sigma) at distance 0.1, 0.2, 0.4, 0.8, one sign; validation 30k points.
- Radius r = distance where penalty reaches 1.5 (night 10's threshold), log-linear interpolation;
  ">0.8" if never reached.
- Fit r against the singular value s (log-log line through the measured points) to give a radius
  for all 22 directions.
- Count = product over 22 real directions of max(1, D / (2 r_i)), D = 1.4 (sphere diameter mod phase,
  night 6). Directions with r > 0.8 count as 1 (village spans them). Report the count and a range
  from changing the threshold to 1.3 and 2.0.

## Part B: are the stiff directions the same at a second base?
- Base 1: another random invariant bicubic (seed 1). Same 22-direction spectrum, same method.
- Overlap: mean cos^2 of principal angles between the top-2 (and top-4) stiff subspaces of bases 0
  and 1, in the real 200-dim coefficient space after removing each base's own direction.
- Chance level: k/22 (0.09 for k=2, 0.18 for k=4).
- Reading (fixed now): "shared" if top-2 overlap > 0.6; "unrelated" if < 3x chance (0.27); else
  "partly shared". Noise rule as night 14 (noise < 1/3 of response, else INCONCLUSIVE). Base 1's
  PR also checked against night 14's lopsided threshold (PR < 11).

## Why it matters
If the stiff pair is shared, one tiling plan (dense only along a fixed 2-dim direction) works across
the family; the count from Part A then applies family-wide.
