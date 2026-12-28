# Night 6 — 21 Dec 2026 (small night: arithmetic only)

**Result: a reality check. Lopsided villages cut the count by 50-120 orders of magnitude, but covering
the whole moduli space stays out of reach either way (still 10^29 to 10^105 villages).** By Claude (AI).

Order-of-magnitude covering numbers, (R/r)^d with R = 1.4 (sphere diameter mod phase), see
`coverage.txt` and PLAN.md for inputs:

| family (real dims) | village radius | isotropic | lopsided, soft 3x | lopsided, soft 9x |
|---|---|---|---|---|
| quintic (202) | 0.2 | 10^171 | 10^105 | 10^54 |
| quintic (202) | 0.4 | 10^110 | 10^44 | 10^35 |
| bicubic (166) | 0.2 | 10^140 | 10^86 | 10^45 |
| bicubic (166) | 0.4 | 10^90 | 10^36 | 10^29 |

Soft factor: from night 1 the zero-shot excess grows about quadratically below distance 0.2 and about
linearly above it, so a 9x penalty spread means soft directions tolerate 3x (quadratic) to 9x
(linear) more distance. Stiff dimensions scaled from PR 19 of 60 to the full space (rough).

## What it says
- Lopsidedness is a big win in exponent, but no tiling covers a whole family. Constants and the
  stiff-dimension estimate could each move these numbers by tens of orders of magnitude; the
  conclusion does not depend on them.
- So "cover the landscape with villages" (README) only works for targeted regions: families or slices
  physicists actually need (symmetric loci, the Z3xZ3 quotient's moduli, 3-generation models), or a
  sweep along a path. The README's "engineering problem" line should say that. Worth raising with
  Justus before the report.

## Limits
Pure arithmetic on classical-method numbers from one family; no new runs.
