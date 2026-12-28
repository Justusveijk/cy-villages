# PLAN — Night 11 (26 Dec 2026): is the networks' 3x radius just the village training set?

Written before any code ran. Night 10: networks (sigma 0.045) keep ~3x more radius than the classical
trend predicts. Boring explanation: specialists are trained on 12 shapes (base + 0.05 noise), the
classical metric on one.

## Method (bicubic, balanced k=3, code of nights 9-10)
- "Village" classical metric: T-operator fixed point with the integrals pooled over 12 shapes
  base + 0.05*noise (10k points each, equal weight per shape).
- Zero-shot penalty of the pooled metric and of the single-shape metric on the same new shapes at
  eps 0.1, 0.15, 0.2, 0.3 (one shape each, same recipes as night 10), each divided by the shape's own sigma.
- Radius at penalty 1.5, interpolated as on night 10.

## Reading (fixed now)
- If the pooled radius is >= 2x the single-shape radius (0.17), the village training set explains most
  of the networks' advantage.
- If < 1.3x, it does not; the advantage is then likely in the network/training.
- Note: pooling also costs accuracy at the centre; report the pooled metric's sigma on the base.
