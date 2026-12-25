INCONCLUSIVE (partial by the plan: best sigma 0.0116, between the success limit 0.010 and the null limit 0.015)

# More points cut sigma by a third; a second network adds about a tenth

Village A, r0.2_0, 24 Dec 2026, Kaggle 2x T4, 3 h 8 min. Work by Claude (AI) for Justus van Eijk. Log: `results/kaggle_precision.log`.
Scores are from cymetric's own model on 20,000 fresh points.

| arm | seed | points | time | sigma, kappa-corrected (primary) | uncorrected | weighted by volume, corrected | training error (RMS) |
|---|---|---|---|---|---|---|---|
| A, current setup | 0 | 45k | 600 s | 0.0204 | 0.0205 | 0.0250 | 0.012 |
| A, current setup | 1 | 45k | 600 s | 0.0205 | 0.0205 | 0.0269 | 0.012 |
| B, more points | 0 | 445k | A + 3600 s | 0.0136 | 0.0140 | 0.0169 | 0.017 |
| B, more points | 1 | 445k | A + 3600 s | 0.0137 | 0.0141 | 0.0167 | 0.017 |
| C, frozen B + second network | 0 | 445k | B + 3600 s | **0.0116** | 0.0120 | 0.0148 | 0.015 |
| D, B continued (control) | 0 | 445k | B + 3600 s | 0.0129 | 0.0133 | 0.0160 | 0.016 |
| E, frozen A + second network | 0 | 45k | A + 600 s | 0.0227 | 0.0228 | 0.0267 | 0.007 |

## Against the plan
- **Success (at most 0.010): not reached. Null (above 0.015): also ruled out.** Partial.
- **More points help: yes.** B is 33% below A in both seeds. B also ran six times longer than A; A had nearly stopped improving, but a 45k run at equal time was not done.
- **The second network helps: only just.** C is 10.1% below its equal-time control D, and the limit was 10%. One seed, so treat this as a lead.
- **A second network without more points hurts.** E's training error fell to 0.007 while its error on fresh points rose to 0.023. That is overfitting.

## What it says
- At 45k points the network was limited by data. At 445k the training RMS (0.015 to 0.017) is no longer below the fresh-point mean, so the limit is now network size or training time.
- C was still falling when time ran out (held-out 0.0130 at step 20, 0.0118 at step 30, 0.0116 at the end), after about 20 steps with almost no progress.
- The factor of ten that arXiv 2607.18402 reports for a second network on a symmetric quintic did not show up here.

## Checks
- A landed at 0.0204 and 0.0205, inside the required 0.018 to 0.022.
- Metric positive on all fresh points in every arm (smallest eigenvalue 0.023). Patch loss about 2e-8.
- All 445,000 training points are distinct. No fresh point is among the first 45k; overlap of the fresh points with the 400k extra points was not checked, although
  the plan said it would be. They use different seeds.
- Kappa: the eight 50k samples gave values from 0.000898 to 0.000906, a spread of 0.9%. The correction lowers B, C and D by about 0.0004 and matters little for A.

## Limits
One shape in one village. C, D and E have one seed. Single precision throughout.
