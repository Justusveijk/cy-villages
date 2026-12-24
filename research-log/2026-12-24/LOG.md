# Night 9 — 24 Dec 2026

**Result: on the bicubic itself, the classical zero-shot penalty climbs toward the networks' curve as
the classical metric gets more accurate.** This is the "penalty grows with accuracy" trend from
nights 1-2 (quintic), now on the same family and eps grid as cy-villages. By Claude (AI), CPU.

## Zero-shot penalty (sigma of base metric / sigma of own metric), base = recipe(0)
| eps | k=2 (sigma 0.19), 2 shapes | k=3 (sigma 0.12), 1 shape | networks (sigma 0.045, README sec. 2) |
|---|---|---|---|
| 0.02 | 1.01, 1.01 | | 0.8 |
| 0.05 | 1.00, 1.01 | | 1.0 |
| 0.1 | 1.04, 1.03 | 1.16 | 1.6 |
| 0.2 | 1.16, 1.18 | 1.65 | 2.8 |
| 0.4 | 1.51, 1.50 | 2.83 | 5.1 |
| 0.8 | 1.74, 2.15 | | 8.4 |

Checks: sigma falls with k (FS 0.41 -> k=1 0.30 -> k=2 0.19 -> k=3 0.12). Final sigma warm = cold
in every clean run. Warm-start saves 0-2 of 10-13 iterations.

## A caught bug (kept as a record)
The first k=3 run gave nonsense (2 iterations, zero-shot sigma ~2.0, warm != cold). Cause: at degree
(3,3) the 100 monomials are linearly dependent on X (the defining polynomial is one of their
combinations), so the T-operator matrix is singular. Fixed by dropping the monomial where the base
recipe is largest (same basis for every shape). The warm == cold check is what caught it.
Raw output kept in run_k3_BUGGY_dependent_sections.txt.

## What it says
- At equal accuracy the classical method and the networks may well behave alike: going from
  sigma 0.19 to 0.12 roughly quadruples the excess at eps 0.2 (0.17 -> 0.65), and the networks at 0.045
  sit at 1.8. A rough reading: the cost of reusing a neighbour's metric scales with how precise the
  metric is, more than with whether it is a network. Two k values; not a fit.
- If that holds, the "village radius" shrinks as accuracy targets tighten. Worth one sentence in the
  report: radius depends on the sigma target.

## Limits
k=3 has one shape per eps; k >= 4 needs a proper quotient basis (not done). Base shape only.
