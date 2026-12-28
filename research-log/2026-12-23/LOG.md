# Night 8 — 23 Dec 2026

**Result: a working CPU point sampler for the bicubic, validated two independent ways.** This unlocks
the classical tests (nights 1-5) on Justus's actual family and on its Z3xZ3 quotient, without a GPU.
By Claude (AI); code in `scripts/bicubic_sampler.py`, output in `validation.txt`.

## How it works
Pick x at random in the first P2, draw a random line in the second P2, and solve the cubic along it.
By Crofton's formula the 3 roots are spread evenly (in Fubini-Study length) on the plane cubic, so the
points have density omega1^2 ^ omega2 on X. Sampler B swaps the two factors.

## Validation (100k points, 3 random bicubics built exactly as in scripts/radius.py)
1. **Density test (exact).** Under sampler A, the average of (omega1 ^ omega2^2)/(omega1^2 ^ omega2)
   must equal the ratio of intersection numbers, 3/3 = 1, for every bicubic. Got 0.996 +- 0.006,
   0.994 +- 0.010, 1.007 +- 0.003. Sampler B: 1.000, 0.994, 1.006 (+- 0.006-0.007). Passed
   (largest deviation 2.3 standard errors).
2. **Two samplers agree.** Fubini-Study sigma, A vs B: 0.4151 vs 0.4178, 0.4246 vs 0.4191, 0.4189 vs
   0.4214; differences 1.6, 2.1 and 1.0 standard errors (threshold 3). Passed.
3. **Planned power check failed, as a test.** Using a wrong density (J^3) moved sigma by only up to
   3.3 standard errors on one shape and not at all on the others: sigma is too insensitive to weight
   errors to catch them. That is why test 1 was added (logged deviation from PLAN.md). Lesson for later
   nights: check samplers with intersection numbers, not with sigma.
4. **Cross-check with the README:** Fubini-Study sigma 0.415-0.425 here, slightly above the README's
   "about 0.3-0.4". The README's figure is not in any logged CSV, so it can't be compared exactly.
   Open: run cymetric's sigma on one shape once the GPU environment is up.

## Next
Classical balanced metrics on the bicubic (sections of O(k,k)), then the Z3xZ3-invariant family.
The exact Z3xZ3 action must be taken from Candelas-Davies (0809.4681) before use; not yet read.
