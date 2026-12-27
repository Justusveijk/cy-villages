INCONCLUSIVE (the repair removes every broken point found, but accuracy misses the limit and the planned price is high; a wrong volume constant, found afterwards, affects both)

# Repairing the broken points on the (2,4) family

26 Dec 2026, Kaggle 2x T4, 2 h 54 min. Work by Claude (AI) for Justus van Eijk. Log: `results/kaggle_tail.log`; the numbers come from `analyse_tail.py`, output in `results/summary_tail.txt`. The four seed-0 networks of arm T are in `results/tail_weights.npz`.
T is the repair (30,000 extra points spread evenly in log-rank of |dp|^2), F the current recipe. All 12 runs are reported.

## Verdicts against PLAN2.md

| question | limit | result | verdict |
|---|---|---|---|
| 1. Repaired? | no non-positive point in 50,000 in all 8 T runs; in the scans at most a tenth of F's | 0 in all 8 T runs (F: 4, 4, 2, 4). In 2 million points per network: T 0 on every shape, F 160, 178, 108 and 93 | **repaired** |
| 2. Does the recipe carry over now? | mean sigma at most 0.0155 and weighted below 0.0247, in both villages | P: 0.0227 and 0.0235. Q: 0.0191 and 0.0198 | **no; the weighted limit is met, sigma is not** |
| 3. Price? | uncorrected sigma up to 10% above F is cheap, above 25% expensive | 0.0286 against 0.0178, 60% higher | **expensive** |

Checks: the cymetric score and the scan agree on where the metric is positive. No fresh point is among the training points.

## Rare points, 2 million new points per network (seed 0, mean of four shapes)

| | F | T |
|---|---|---|
| mean error, lowest 0.01% of \|dp\|^2 | 11.3 | 0.024 |
| mean error, 0.01% to 0.1% | 0.78 | 0.017 |
| mean error, upper 85% | 0.016 | 0.030 |
| largest error | 959 | 0.40 |

## Found afterwards: the volume constant was wrong

In all 8 T runs the volume correction c is 1.022 to 1.032, although the volume is fixed by topology and c should be 1. `kappa24.py` computes the constant kappa in det g = kappa |Omega|^2 in an independent way, from the known density of random lines. It returns the exact volume, 14, to 0.01%.

| shape | kappa used in training | kappa from `kappa24.py` | ratio | c of the T runs (seeds 0, 1) |
|---|---|---|---|---|
| P r0.2_0 | 0.0008555 | 0.0008804 | 1.029 | 1.027, 1.027 |
| P r0.2_1 | 0.0008810 | 0.0009118 | 1.035 | 1.032, 1.032 |
| Q r0.2_0 | 0.0006775 | 0.0006929 | 1.023 | 1.022, 1.022 |
| Q r0.2_1 | 0.0007243 | 0.0007423 | 1.025 | 1.024, 1.025 |

The T networks never saw the second value, and they agree with it to 0.3%.

**Where the error comes from.** cymetric draws equally many points from its two kinds of lines, but its weights belong to a 2 to 1 mixture on this family (fitted on 45,000 points, agreement 6e-8). Correcting that closes two thirds of the gap on P r0.2_0 and three quarters on P r0_0.
The rest may come from how it picks one root per line; that is not tested. The bicubic is symmetric in its two factors, so the mixture error cancels there. Its repaired networks in `singular/RESULTS2.md` have c of 1.003 (village A) and 1.009 (village B), so any error there is below 1%.

**Why the first check missed it.** RESULTS.md quotes a weighted mean Fubini-Study ratio of 0.998 to 1.001. That number uses the same points and weights as kappa itself, so it could not see this error.

**What it changes.**
- Verdict 3 compares both arms with a wrong constant. T is charged for finding the right volume. On the kappa-corrected score T is 13% below F (0.0208 against 0.0238), but a few broken points distort F's value, so this is not a clean comparison either.
- Verdict 2 stands: the kappa-corrected score does not depend on the constant used for scoring. Training did use the wrong one.
- The same constant was used in all 34 runs of RESULTS.md. The comparisons between arms there used the same constant for every arm; the absolute errors and the broken points need to be measured again.

## Did the wrong constant cause the broken points? (PLAN3.md)

**Partly.** One small network (48x3, P r0.2_0, one seed) was trained again with the current recipe and only the constant corrected. Both networks are scored on the same 1.5 million points against the corrected constant (`results/kappa_test.log`).

| | old constant | corrected constant |
|---|---|---|
| non-positive points | 75 | 16 |
| largest error | 89 | 1.6 |
| mean error | 0.0325 | 0.0256 |

The limit for "supported" was a tenth of the old count; it is 21%, so partial. The 16 left all lie in the lowest 0.02% of |dp|^2, where the current recipe has almost no points. That fits two causes, the constant and the missing points, but it is one shape and one seed.
Not tested: the corrected constant together with the repair points, at full size. That was done next, see `RESULTS3.md`.

## Limits
- No non-positive point in 2 million is not a proof of positivity.
- Two villages, two shapes each, distance 0.2 only. The two seeds share the same points.
- The volume constant was looked at after seeing the results. The planned verdicts above are unchanged by it.
