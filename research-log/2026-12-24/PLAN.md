# PLAN — Night 9 (24 Dec 2026): balanced metrics on the bicubic and the zero-shot penalty

Written before any code ran. Uses night 8's validated sampler.

## Method
- Sections of O(k,k): monomials of degree k in x times degree k in y (k=1: 9, k=2: 36).
  Omega-weighted T-operator, as on the quintic (night 1). 60k training, 30k validation points.
- Base = recipe(0) (village A's base construction in scripts/radius.py). Perturbed shapes
  base + eps*noise, renormalised, eps in {0.02, 0.05, 0.1, 0.2, 0.4, 0.8}, 2 shapes each.
- Zero-shot penalty = sigma(base metric on new shape) / sigma(own metric); iterations cold vs warm.

## Checks (fixed now)
- sigma falls from k=1 to k=2; k=1 balanced sigma is close to (not above) Fubini-Study.
- Final sigma warm == cold (unique fixed point).

## Comparison
Penalty curve vs the networks' zero-shot/specialist ratio from README sec. 2 (same family and eps
grid, different method and accuracy). Prediction from nights 1-2 (quintic): classical penalty much
flatter than the networks', and steeper at higher k.
