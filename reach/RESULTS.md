NULL (no small atlas: covering the family with untrained villages takes at least 10^11 to 10^12 of them at sigma 0.08, not a thousand)

# Networks keep most of their extra reach in the symmetric family, but the village count was far too low

31 Dec 2026, Kaggle 2x T4 (2 h 43 min, then 26 min for the follow-up). Work by Claude (AI) for Justus van Eijk. Plan: `PLAN.md`, written first. Numbers: `verdicts.py`, `results/verdicts.txt`; log: `results/kaggle_reach.log`.

![Mass error and village count](../figures/fig_reach.png)

## Part 1. Does the reach hold? Mostly: partial by the plan, one of four readings just misses
Reach compared with the classical trend at the same accuracy (centre n0; the limit was 2 in all four):

| own sigma | stiffest direction, seeds 0 and 1 | middle direction |
|---|---|---|
| about 0.08 (0.084, 0.072) | **1.93**, 2.19 | 2.91, 3.07 |
| about 0.05 | 2.44, 2.45 | 3.66, 3.68 |

- The hoped-for factor 3 is there in the middle direction, about 2 in the stiffest one.
- It belongs to the better recipe (extra points and log|dp|^2 input). The plain recipe has only 1.1 to 1.5 at sigma 0.08.
- Two shapes at distance 0.2 trained from scratch reach held-out sigma 0.0111 and 0.0117, against 0.0108 to 0.0111 at the centre, so own sigma hardly changes with the shape.

## Part 2. How many villages? At least about 5 x 10^11 at sigma 0.08
Sharp networks (own sigma 0.010 to 0.014), used untrained. Smallest possible number of villages, as powers of ten:

| allowed sigma | n0 | n1 | c0 | c1 | mean |
|---|---|---|---|---|---|
| **0.08** (follow-up, 1,500 new directions) | 12.3 | 11.7 | 11.0 | 11.6 | **11.7** |
| 0.08, first run | 12.3 | 11.9 | 11.1 | 11.6 | 11.7 |
| 0.12, first run | 8.3 | 7.8 | 7.2 | 7.5 | 7.7 |
| 0.05, first run | 17.2 | 16.7 | 15.8 | 16.3 | 16.5 |
| 0.03, first run | 22.7 | 22.5 | 21.2 | 21.6 | 22.0 |

"About a thousand" needed 10^2 to 10^4; above 10^5 counts as wrong. **It is wrong by about eight powers of ten.** Where the difference comes from:
1. The earlier 10^3.4 used the box formula and allowed 1.5 times sigma 0.08, so 0.12. With the reaches measured here that formula gives 10^4.0 to 10^5.3.
2. The box formula ignores that errors along the 22 axes add up. Measured directly: 10^7.7 at 0.12.
3. Asking for sigma 0.08 itself gives 10^11.7.

The same box formula was used on nights 15 and 16, so their counts (10^2 and 10^7) are also too low.

## Part 3. Is sigma 0.08 enough for masses within 1%? Not here
m2/m1 with a village network used untrained, S recipe, two seeds:

| village | distance | sigma | miss in m2/m1 | worst of ten ratios |
|---|---|---|---|---|
| 0 | 0.05 | 0.018 to 0.019 | 0.6 to 0.7% | 0.8% |
| 0 | 0.1 | 0.031 | 0.6 to 0.7% | 1.0% |
| 1 | 0.05 | 0.029 | **1.3%** | 1.5% |
| 1 | 0.1 | 0.053 | 1.9 to 2.0% | 2.6% |
| 0 | 0.2 (28 Dec) | 0.059 | 3.5% | 3.5% |
| 1 | 0.2 (28 Dec) | 0.098 | 1.1% | 13.7% |
| 0 | 0.5 (28 Dec) | 0.158 | 25 to 26% | 33% |

The largest sigma up to which every tested point is within 1% is about 0.019. That is stricter than the 0.03 row above, so the count for 1% masses is above 10^21.

## What it means
- An atlas of the whole family, used without training, is not possible. More GPU time does not change that.
- Villages remain useful as a starting point: on 28 Dec a village start at distance 0.2 was within 0.4% on m2/m1 after 4 training steps (75 s), and a shape from scratch takes about 11 minutes. So train the shapes you need, starting from a neighbour, instead of storing all shapes.

## Checks
| check | result |
|---|---|
| 1. Made-up village | passed: 0.89 of the true value (limit 25%). Follow-up method on 40 made-up villages: 0.91 to 1.08 (`planted.py`). One earlier test with a deliberately wrong starting ellipsoid gave 0.56 at the same sample size and 1.05 with many more directions |
| 2. Distance 0, global phase | passed: phase change costs nothing |
| 3. Network of another centre | passed: sigma 0.21 to 0.39, above 0.12 |
| 4. Share of directions inside, counted against weighted | **failed in the first run** at angles 0.15 and 0.21; passed in the follow-up, all within 1.7 standard errors |
| 5. Effective sample at least 40 | **failed in the first run** (8 to 55 at 0.08); passed in the follow-up (51 to 72) |
| 6. Positive metric | no non-positive points inside at 0.08; one at 0.12 |

After the first run Part 2 was INCONCLUSIVE by the plan. The follow-up was written down before it ran, uses only new directions and points, and kept the limits. Its answer moved by less than 0.2 powers of ten in every centre.
The rows for 0.03, 0.05 and 0.12 come from the first run only (all its directions pooled). The 0.12 row has a small effective sample (7 to 26) and is rough.

## Limits
- The count is a lower bound: villages overlap, and random placement needs about 3 times more for 95%. It assumes the four centres are typical.
- "Whole family" weighs shapes evenly over coefficient space. Shapes that are the same after relabelling coordinates are counted separately; that could lower the count by a factor of hundreds at most (estimate, not checked), not by eight powers of ten.
- Bonus measured at one centre and in two directions. The classical trend itself rests on two accuracies.
- The mass test is a toy with 11 families in which the metric enters only through its volume. Mass ratios include the finite-basis correction of `yukawa/RESULTS2.md`.
