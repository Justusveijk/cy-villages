REPLICATION (agrees: with extra points and the |dp|^2 input, village, scratch and exact give the same ratio within 1% on all three shapes)

# Repairing the almost-singular spots repairs the physics number

28 Dec 2026, Kaggle 2x T4, 3 h 25 min. Work by Claude (AI) for Justus van Eijk. Plan: `PLAN2.md`, written before the run. Log: `results/kaggle_repair.log`; numbers: `paired.py`, `results/paired_repair.txt`.

m2/m1 against the exact value, seeds 0 and 1:

| target (exact value) | start | run 1: usual 45k points | P: + 30k points near the almost-singular spots | S: the same + log\|dp\|^2 as input |
|---|---|---|---|---|
| village 0, distance 0.2 (0.6856 +- 0.0020) | village | +1.4, +1.6% | +0.2, +0.2% | **0.0, +0.1%** |
| | scratch | +1.2, +1.3% | +0.2, +0.1% | **0.0, -0.1%** |
| village 0, distance 0.5 (0.6398 +- 0.0027) | village | -8.5, -9.2% | -2.1, -2.5% | **-0.8, -0.7%** |
| | scratch | -8.4, -9.3% | -2.8, -2.6% | **-0.3, -0.4%** |
| village 1, distance 0.2 (0.5332 +- 0.0025) | village | -0.1, -0.2% | -0.1, -0.1% | **0.0, 0.0%** |
| | scratch | +0.5, +0.3% | -0.2, -0.2% | **0.0, 0.0%** |

Errors on these differences are 0.02 to 0.12% for S and 0.03 to 0.35% for P (`paired.py`, corrected 28 Dec after review). The exact values themselves are uncertain by 0.3 to 0.5%, but that error cancels here, because the finite-basis correction (`carry`) uses the same exact K. So these columns test the trained metric, not the exact value. At distance 0.5 the misses of S are therefore real, though below 1%.

Without that correction the S ratios are 1.5 to 1.7%, 0.9 to 1.4% and 2.7% from exact on the three shapes in table order. A separate estimate with the true volume in the same basis is off by nearly the same amount (1.6, 0.6 and 2.7%), so most of that is the basis and not the metric.

## Against the plan
- **S: repaired.** All 12 networks are within 1% of exact, and village and scratch differ by at most 0.5% in all six pairs. Largest miss over all ten ratios: 1.1%.
- **P: partial.** Fine on two shapes, 2 to 3% off on the third. Village and scratch differ by at most 0.7%.
- Sigma would not have told: on the bad shape it is 0.022 to 0.025 in run 1 and 0.021 to 0.024 in P, while the miss drops from 9% to 2.5%. In S it is 0.011 to 0.012.

## Does the village save time?
S, 36 steps of about 18 s each. After 4 steps (about 75 s):

| target | village | scratch |
|---|---|---|
| village 0, distance 0.2 | +0.05, +0.1% | -1.6, -3.7% |
| village 1, distance 0.2 | -0.2, -0.3% | -6.7, -0.3% |
| village 0, distance 0.5 | -1.9, -0.8% | +1.6, -0.5% |

At distance 0.2 the village start is within 0.4% of exact after 4 steps in every case, while scratch is mostly not. At 0.5 there is no clear advantage at this point.
Scratch at 4 steps has sigma near 0.1, so its two good values are probably luck. Steps 5 to 35 were not scored in this run, so the saving in steps is not measured exactly.
Using the village network without any training is not enough: 1 to 4% off at 0.2, 25% at 0.5.

## Limits
- All limits of RESULTS.md still hold: a toy with 11 families, and a model in which the metric enters only through its volume.
- S changes two things against run 1, the points and the input. P separates them on these shapes; the input without the points was not run.
- S also has more training points and time (665 s against 390 to 470 s), as has P.
- On the third shape S's village runs are 0.3 to 0.5% below scratch, more than the point noise of 0.1%. Small, but not explained.
- Three shapes, two villages, two seeds. The second arm was chosen before seeing results; both are reported.
