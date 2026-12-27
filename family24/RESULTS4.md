DETECTION (three of the four planned limits met: faster start, closeness, and a gradual fade; a better final answer again just misses its limit)

# The village comparisons with the right volume constant

27 Dec 2026, Kaggle 2x T4, 3 h 40 min. Work by Claude (AI) for Justus van Eijk. Log: `results/kaggle_compare.log`; the numbers come from `python analyse.py results/kaggle_compare.log`, output in `results/summary_compare.txt`.
This repeats RESULTS.md at distance 0.2 with kappa from `kappa24.py` and the repair points. V starts from the village's own centre, S from scratch, X from the other village's centre. All 20 runs are reported.

## Verdicts against PLAN5.md

| question | limit | result | verdict |
|---|---|---|---|
| 1. Faster answer? | at most half of S's time in 6 of 8 pairs | 7 of 8; the median run needs 19% of the time | **yes** |
| 2. Better answer? | V at least 10% below S on average | 7.3% below; lower in 7 of 8 pairs, median 8.2% | **no** |
| 3. Is it closeness that helps? | V at most half of X's time on 3 of 4 shapes | 4 of 4 (ratios 0.29, 0.23, 0.20; on P r0.2_1 X never reaches the level) | **yes** |
| 4. Slope, not cliff? | largest log slope at most 1.5; own village twice as good at 0.2 | largest slope 0.94; own village 4.5 and 5.2 times better | **yes** |

## Fresh points, distance 0.2 (means over 2 shapes; V and S over 2 seeds, X has one)

| village | arm | sigma, kappa-corrected | weighted by volume | non-positive points in 50,000 |
|---|---|---|---|---|
| P | V | 0.0149 | 0.0158 | 0 in all 4 runs |
| P | S | 0.0158 | 0.0167 | 0 in all 4 runs |
| P | X | 0.0157 | 0.0166 | 0 in both runs |
| Q | V | 0.0139 | 0.0148 | 0 in all 4 runs |
| Q | S | 0.0153 | 0.0161 | 0 in all 4 runs |
| Q | X | 0.0153 | 0.0161 | 0 in both runs |

## Zero-shot sigma against distance (mean of 2 shapes, 5,000 points each)

| applied to | 0 | 0.02 | 0.05 | 0.1 | 0.2 | 0.4 | 0.8 |
|---|---|---|---|---|---|---|---|
| P, own centre | 0.014 | 0.018 | 0.031 | 0.057 | 0.109 | 0.198 | 0.321 |
| Q, own centre | 0.013 | 0.016 | 0.027 | 0.049 | 0.093 | 0.172 | 0.285 |
| other village's centre | - | 0.48-0.49 | 0.48-0.49 | 0.48-0.49 | 0.48-0.49 | 0.47-0.50 | 0.48-0.49 |

## What it says
- Every verdict of RESULTS.md on these questions comes out the same with the right constant, and more evenly: no single run dominates the averages any more, because there are no broken points.
- The time saving is larger than before: 19% of scratch's time, against 36%. The constant, the extra points and the machine all changed, so the cause of the difference is not known.
- Scratch runs now have no non-positive points either. The earlier lead that village runs have more of them than scratch runs is gone.

## Limits
- Two villages, two shapes each, distance 0.2 for the trained arms. Distance 0.8 was not repeated.
- The seeds share the same points, and X has one seed. V against S on the final answer compares runs of 750 s; S was not trained longer.
- The 450 s for a centre is not counted. At about 440 s saved per shape on average, it pays off from the second shape.
- Time is measured on held-out points in steps of about 16 to 20 s.
