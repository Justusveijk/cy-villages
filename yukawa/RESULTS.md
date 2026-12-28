INCONCLUSIVE (village and scratch agree everywhere; both miss the exact value by 8 to 9% on one shape of three)

# The first physics number: one mass ratio from a village-started metric

28 Dec 2026. Z3 x Z3 quotient of the bicubic, standard embedding, 11 families. Work by Claude (AI) for Justus van Eijk. Kaggle 2x T4, 2 h 5 min. Plan: `PLAN.md`. Log: `results/kaggle_yukawa.log`.

m2/m1, second-heaviest over heaviest family. Errors are Monte Carlo errors. The last two columns compare on the same calibration, see Limits; the exact value's own error is in the third column.

| target | seed | exact | village / scratch - 1 | village / exact - 1 | scratch / exact - 1 |
|---|---|---|---|---|---|
| village 0, distance 0.2 | 0 | 0.6856 +- 0.0020 | +0.20 +- 0.07% | +1.4 +- 0.2% | +1.2 +- 0.2% |
| | 1 | | +0.29 +- 0.08% | +1.6 +- 0.2% | +1.3 +- 0.2% |
| village 1, distance 0.2 | 0 | 0.5332 +- 0.0025 | -0.54 +- 0.07% | -0.1 +- 0.2% | +0.5 +- 0.2% |
| | 1 | | -0.51 +- 0.05% | -0.2 +- 0.2% | +0.3 +- 0.2% |
| village 0, distance 0.5 | 0 | 0.6398 +- 0.0027 | -0.10 +- 0.07% | **-8.5 +- 0.7%** | **-8.4 +- 0.7%** |
| | 1 | | +0.16 +- 0.17% | **-9.2 +- 0.7%** | **-9.3 +- 0.8%** |

## Against the plan
- Village against scratch: within 1% in all six pairs. Over all ten ratios the largest difference is 1.4%.
- Both within 1% of exact: only for village 1. So the verdict is not "agree"; nor is it "disagree", since village and scratch do not differ by 1%.
- The untrained metric misses by 12%, 25% and 18%, so the ratio does feel the metric (check 5).
- At distance 0.2 the village start is within 0.1 to 0.9% of its own final value after 4 steps. Scratch is still 1 to 5% away after 8 steps and within 0.6% after 16.

## Why both miss on one shape (`tail.py`, looked at afterwards)
All trained metrics have an average error sigma of about 0.02, also on the bad shape, so sigma does not warn. The error sits where the shape is almost singular (|dp|^2 small):

| village 0, distance 0.5: points ranked by \|dp\|^2 | metric volume / true volume | share of the true volume | share of the Higgs norm K[H,H] |
|---|---|---|---|
| lowest 0.001% | 0.51 | 0.03% | 10% |
| next, to 0.01% | 0.72 | 0.1% | 9% |
| next, to 0.1% | 0.90 | 0.5% | 11% |
| other 99.9% | 0.99 to 1.00 | 99% | 70% |

Using the true volume for the lowest 0.1% only, and the trained metric elsewhere, moves m2/m1 from 0.602 to 0.666, against 0.664 for the true volume everywhere (small basis, first order). So the miss comes from there.
A training set of 45,000 points has about 45 points in that region. Repair run: `PLAN2.md`.

## Checks
1. Ring kappa against the direct integral: rms pull 0.5, 1.2, 1.0. The integral is too noisy for the 1% test, so this passes on the 3-error limit only.
2. Exact K against finite differences: agrees within errors of 4 to 5%, done on one target. Three coordinate changes have zero norm within 0.002.
3. Larger basis (2927 instead of 1631 columns), changed limit 0.3%: m2/m1 moves by 0.05% and 0.04%. Passed. The original 1% limit on route 3 was not met (excess 1 to 19%), see the changes in PLAN.md.
4. Unsolved forms miss: K too large by 14 to 111%. For m2/m1 itself the miss is 3 to 12%.
5. On the bad shape a separate estimate with the true volume (route 3, finite basis) gives 0.636 +- 0.015, which supports the exact 0.640 and not 0.585.

## Limits
- A toy: 11 families, no Higgs selection, group E6. No claim about real particles.
- In this model the metric enters only through its volume, because the rest is topological. A general model has more ways to go wrong.
- The finite-basis error is divided out with route 3 (`carry`); without that the values move by 0.6 to 2.7%, the same way for village and scratch. The correction uses the exact K, so "against exact" tests the trained metric's volume and is not an independent check of the exact value. An error in the exact K mostly cancels in those columns (it adds at most 0.02%).
- Corrected 28 Dec after review: the first version of the last two columns added the exact value's error as if it were independent, which made the errors too large. No central value or verdict changed.
- Point noise against exact is 0.2 to 0.8%, above the 0.5% the plan asked for in some rows.
- Literature check by search only (arxiv.org is blocked here): normalised couplings for the quintic, Tian-Yau and other shapes exist (2401.15078, 2407.13836, 2410.19728); none found for this quotient, and none on warm starts.
