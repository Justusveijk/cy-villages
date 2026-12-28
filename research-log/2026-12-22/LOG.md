# Night 7 — 22 Dec 2026 (small night: literature plus arithmetic)

**Result: the tiling idea becomes feasible on small, physically motivated quotients. The best target
is the three-generation manifold X^{3,3}: about 10 to 1000 villages.** By Claude (AI).

## Targets (Hodge numbers checked against the sources)
- Bicubic X^{2,83}; its Z3 quotient (2,29) and Z3xZ3 quotient (2,11): Candelas & Davies,
  arXiv 0809.4681 (2008), Table 6 / Figure 3. h21 of a quotient = number of invariant polynomial
  parameters (their Section 1.4).
- X^{3,3}: Z3xZ3 quotient of the split bicubic X^{19,19}, which carries a heterotic three-generation
  model and is linked to the bicubic quotient N^{2,11} by a conifold transition: Candelas, de la Ossa,
  He, Szendroi, "Triadophilia", arXiv 0706.3134.

## Covering numbers (night 6 arithmetic, `targets.txt`)
| target | real dims | isotropic (r=0.2 / 0.4) | lopsided (range) |
|---|---|---|---|
| bicubic (2,83) | 166 | 10^140 / 10^90 | 10^29 - 10^86 |
| Z3 quotient (2,29) | 58 | 10^49 / 10^32 | 10^10 - 10^30 |
| Z3xZ3 quotient (2,11) | 22 | 10^19 / 10^12 | 10^4 - 10^11 |
| split-bicubic quotient X^{3,3} | 6 | 10^5 / 10^3 | 10^1 - 10^3 |

## What it says
- The (2,11) quotient is where the repo's planned Yukawa step lives (open item 7). Tiling all of it is
  borderline (10^4 villages at best). The (3,3) manifold is small enough to tile completely with tens
  to a thousand specialists, i.e. a full "metric atlas" of a three-generation geometry.
- Proposal for the paper's framing: "covering is an engineering problem *on the small-moduli
  quotients that physics uses*", with X^{3,3} as the demonstration target.

## Caveats
Stiff fraction and soft factor come from the generic quintic (nights 2-5); quotient families may be
more or less lopsided. Distances in invariant-coefficient space are not normalised like the full
family's. X^{3,3} needs a split-bicubic (complete intersection) point generator; cymetric's CICY
generator handles complete intersections, but its use on a freely acting quotient is not checked.
