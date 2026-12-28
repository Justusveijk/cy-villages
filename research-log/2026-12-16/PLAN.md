# PLAN — Night 1 (16 Dec 2026): does "slope, not cliff" hold without neural networks?

Written before any code was run.

## Question
cy-villages found that a neural metric trained on one shape warm-starts nearby shapes well, and that the
benefit fades smoothly with recipe distance. Is that a property of the *geometry* (the Ricci-flat metric
varies smoothly with complex structure) or of *neural network training*? Donaldson's balanced-metric
algorithm (2005; numerics Douglas-Karp-Lukic-Reinbacher 2006, Braun et al. 0712.3563) has no training
noise and a unique fixed point, so it is a clean control that runs on a CPU.

## Setup
- Family: quintic hypersurfaces in P^4 (126 complex coefficients, unit norm). Quintic instead of the
  bicubic because uniform point sampling by random lines is textbook for P^n and needs no extra package.
- Shapes: base c0 (seed 0); perturbed c = c0 + eps*noise, renormalised; eps in {0.02,0.05,0.1,0.2,0.4,0.8},
  3 shapes per eps. Same construction as cy-villages radius.py.
- Method: Omega-weighted T-operator on degree-k monomials, k = 3 (35 sections). Main run k=3; k=4 if time.
- Accuracy: sigma measure on a separate validation set of points.

## Statistics (fixed now)
1. Zero-shot sigma(eps): sigma of the base's balanced metric applied unchanged to the perturbed shape.
2. Iterations to converge (relative change in h below 1e-4 in Frobenius norm) from identity (cold) vs from
   the base's fixed point (warm).
3. Final sigma cold vs warm.

## Predictions / what counts as what
- P1: final sigma warm == cold within Monte Carlo noise (unique fixed point). If not, it is a bug.
- P2: zero-shot sigma rises smoothly with eps (no jump of more than 2x between neighbouring eps beyond
  the trend). A "cliff" would be a sudden jump to the cold-start (FS) level.
- P3: warm needs fewer iterations than cold for small eps; gain fades with eps.
- Interpretation fixed in advance: if P1-P3 hold, then the *smoothness* of transfer is geometric, while the
  NN finding that warm-start ends at a *better* sigma (0.039 vs 0.055 at eps 0.2) cannot come from the
  geometry and must come from the optimisation landscape of the network.

## Null test
Warm-start from the fixed point of an unrelated random quintic (seed 99). Should behave like eps ~ 1 or worse.
Monte Carlo noise: repeat base sigma with 3 independent point sets.

## Trials
One family, one k for the main result. Anything extra is logged as an extra trial.
