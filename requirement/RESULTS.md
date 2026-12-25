INCONCLUSIVE (the curve itself is clear and inside the pass limit, but the required check against the published masses failed)

# How accurate must the metric be for a quark mass?

25 Dec 2026. Work by Claude (AI) for Justus van Eijk. Plan: PLAN.md, committed before any mass was computed. Ran on CPU, no Kaggle hours.

## Result
Worst change over the 12 possible masses, compared with the finest metric on the same points (forms solved to level 2):

| Shape | Metric error sigma | Worst mass change (volume from the metric) | Same, volume from Omega |
|---|---|---|---|
| symmetric (finest 0.0046) | 0.376 (untrained) | 4.7% | 5.6% |
| | 0.148 | 1.3% | 1.9% |
| | 0.095 (small network) | 0.8% | 1.2% |
| | 0.048 | 0.3% | 0.5% |
| | 0.023 | 0.08% | 0.10% |
| lopsided (finest 0.011) | 0.398 (untrained) | 5.6% | 4.9% |
| | 0.184 | 1.2% | 2.4% |
| | 0.083 (small network) | 0.2% | 0.5% |
| | 0.068 | 0.3% | 0.3% |
| | 0.039 | 0.1% | 0.4% |
| | 0.021 | 0.09% | 0.2% |

At sigma about 0.02 every mass is within 0.25% of the finest value, well inside the 1% limit. The largest sigma that kept all masses within 1% was 0.083 on both volume choices
(0.095 if the volume is taken from the metric). A second set of points gives the same picture (results/tables.txt).

Skipping the harmonic forms costs far more: with the finest metric but the unsolved reference forms, the masses come out 20 to 40% too low.

## Checks
1. **Published masses: FAILED.** For the lopsided polynomial (III.9) of arXiv 2402.01615 the paper has two masses with ratio about 0.56. Here every pair with the same Higgs has ratio 0.88 or higher.
   The disagreement is already there in the untrained reference calculation (0.96 here, about 0.54 there), so it is not about metric accuracy. Cause unknown.
   Possible causes: the polynomial as printed is not the one used (the text says coefficients between 0 and 100, the printed ones include negative numbers), a different choice of states, or a mistake here.
   What does agree: on the symmetric shape the two masses are equal, as the paper requires, and full over reference is 1.25 to 1.42 on the symmetric shape and 1.20 to 1.42 on the lopsided one,
   against "within 25%" and about 1.2 to 1.3 in the paper. Overall factors were not compared.
2. Harmonic norms are below the reference norms in all cases: passed.
3. Larger basis for the forms (level 3): worst change 0.7% on the symmetric shape (passed), 1.0 to 1.1% on the lopsided shape (just missed the 1% limit). The mass-against-sigma numbers do not move (0.09% and 0.08 to 0.16% at sigma 0.02).
4. lambda unchanged when exact pieces are added: passed, to about 0.001 (3 combinations looked at). It also does not depend on the shape, as theory says for this model.

A different set of points moves the masses by up to 2.5%. That is much more than the metric error does, so in absolute terms the masses here are good to a few percent.

## Side result: a much better metric for the same size
Adding a few functions of s = |dp|^2 (small where the shape is nearly singular) to the polynomial basis (rich.py):

| Basis | Parameters | Lopsided shape, sigma on fresh points |
|---|---|---|
| polynomials, degree 4 | 317 | 0.069 |
| polynomials, degree 6 | 2225 | 0.039 |
| degree 4 plus 3 functions of s | 320 | 0.039 |
| degree 4 plus s-functions times degree 2 | 398 | 0.031 |
| degree 4 plus s-functions times degree 4 | 1271 | 0.021 |
| degree 6 plus s-functions times degree 4 | 3179 | 0.011 |

On the symmetric shape 277 parameters reach 0.0046. This was not in the plan. It is one family (tetra-quadric), one fit each. Whether it helps on the bicubic villages is untested.

## Limits
One model, two shapes. Only masses, which are averages over the whole shape; a quantity that depends on single points could need a finer metric. The finest metric stands in for the exact one.
The metric fits use smooth functions, plus two small networks as a different kind of error. One polynomial fit per setting.

## Runs
25 mass runs in results/masses.jsonl, 2 without solved forms in results/noforms_*.json, and about 10 short set-up and convergence runs that were not kept. One run stopped on a rounding error in solve.py and was repeated after the fix.
