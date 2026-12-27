# cy-villages

**Warm-starting Calabi–Yau metric networks across a moduli space: one network per neighbourhood, not one per shape and not one for everything.**

Justus van Eijk · Numina Labs · September 2026 · MIT

---

## TL;DR

Training a neural Calabi–Yau metric (cymetric, PhiFS ansatz) on a *neighbourhood* of similar shapes gives you a "village specialist" that transfers to unseen shapes nearby:

- **Inside the village (ε ≈ 0.2):** one epoch of fine-tuning from the specialist reaches the accuracy that training from scratch reaches after ~185 epochs. At convergence, the warm-started network is still **1.4× better** (σ ≈ 0.039 vs 0.055) — scratch does not catch up *with this network and optimiser* (see the correction in Section 3).
- **At the village edge (ε ≈ 0.8):** warm-start and scratch converge to the same σ ≈ 0.05; warm-start just gets there 2–3× sooner.
- **The edge is a slope, not a cliff.** Zero-shot accuracy degrades smoothly with recipe distance, and warm-start beats an equal-budget scratch run at every radius we tested.
- **One network for the whole space does not work** at this scale: a shared generalist stalls at σ ≈ 0.45 whether initialised randomly or from a specialist. "Best-of-specialists" plus a router is the generalist.
- **Difficulty is distance, not degeneration.** None of the 118 shapes used here is near the discriminant locus (all sit inside the band spanned by random bicubics), so nearness to a singular shape explains neither which shapes are hard nor the ε = 0.8 tie.

Covering a moduli space is therefore an engineering problem — tile it with villages — not a modelling problem.

---

## Setup

- **Family:** bicubic hypersurface in ℙ² × ℙ² (bidegree (3,3)). A "recipe" is the vector of 100 complex coefficients, normalised to unit norm.
- **Model:** cymetric `PhiFSModel`, 4 × 256 GELU MLP on the 12 real ambient coordinates, Adam (legacy), two-phase epochs (batch 64 without volume-form learning, then one full-batch step with it).
- **Metric:** σ — the Ricci-flatness / Monge–Ampère error on 50 000 held-out sample points per shape. Lower is better. Fubini–Study is ≈ 0.3–0.4 on these shapes.
- **Villages:** four groups A–D, each 12 shapes generated as `base + 0.05·noise` around a random base recipe. One specialist network is trained for 25 epochs on all 12 shapes of a group.
- **Router:** each shape gets a six-number fingerprint — Fubini–Study σ, the spread of the sampling weights and of Ω, the max/mean weight ratio, and two statistics of the gradient of the defining polynomial at sampled points — and is routed to the village whose fingerprint centre is nearest. 12/12 correct on held-out shapes (three per village); strangers far from every village are flagged as such.
- **Perturbed shapes:** for the radius and convergence experiments, new recipes are generated as `base + ε·noise`, renormalised, with ε the perturbation radius. Recipe distance is reported modulo the overall phase.

Everything runs on a single Colab L4. Point sampling is CPU-bound and done once per shape; training is ~18 s/epoch.

---

## Results

### 1. Specialists work; a shared generalist does not

| | σ on own village | σ on unseen shape (warm-start, 10 ep) | σ on unseen shape (scratch, 10 ep)[^1] |
|---|---|---|---|
| Specialist (per village) | ≈ 0.045 | ≈ 0.025 | ≈ 0.16 |
| Shared generalist (all villages) | ≈ 0.45 | — | — |

The shared generalist stalls at σ ≈ 0.45 from both random init and specialist warm-start — roughly Fubini–Study, i.e. it has learned nothing shape-specific. Earlier attempts (v1/v2) to feed the recipe as an input to one network memorised the training shapes and did not transfer. Best-of-specialists via the router is the working generalist.

![Transfer: specialist vs generalist on held-out shapes](figures/fig1_transfer.png)

### 2. How far does a village extend?

Zero-shot σ (specialist applied directly to a perturbed shape) and warm-start best-of-10-epochs, village A, two shapes per radius:

| ε | recipe dist | zero-shot | warm-start (10 ep) | scratch (10 ep) |
|---|---|---|---|---|
| 0.02 | 0.020 | 0.037 | 0.024 | 0.17 |
| 0.05 | 0.050 | 0.047 | 0.025 | 0.16 |
| 0.1 | 0.10 | 0.073 | 0.029 | 0.16 |
| 0.2 | 0.20 | 0.128 | 0.040 | 0.16 |
| 0.4 | 0.38 | 0.23 | 0.060 | 0.16 |
| 0.8 | 0.66 | 0.38 | 0.088 | 0.16 |

Village D replicates this to within noise. Zero-shot beats scratch out to ε ≈ 0.2–0.25; warm-start beats scratch at every radius tested. The degradation is smooth — there is no radius at which the specialist suddenly becomes useless.

![Village radius: zero-shot and warm-start vs scratch, villages A and D](figures/fig2_radius_AD.png)

At a 30-epoch budget the picture is the same: warm-start stays 1.6–3× ahead of scratch across ε = 0.05–0.4.

![Equal budget: warm-start vs scratch at 30 epochs](figures/fig3_equal_budget.png)

**A correction to the scratch column.** The 10-epoch scratch value of σ ≈ 0.16 was obtained under a fast learning-rate decay (halving every ~3 epochs) that hurts a randomly-initialised network far more than a warm-started one: under a slower decay, scratch reaches 0.12–0.13 by epoch 10, while warm-start is ≈ 0.04 at epoch 10 under either schedule. The equal-budget comparisons above are therefore tilted in warm-start's favour. Section 3 is the comparison that should be read instead.

### 3. Does scratch catch up if you stop capping epochs?

This was the obvious objection to Section 2, so we ran it. Every arm trained with early stopping (patience 15 epochs, min-delta 10⁻⁴, ceiling 300 epochs) under the same LR-decay *shape* stretched over the 300-epoch ceiling. Two shapes at ε = 0.2, two at ε = 0.8, village A. Best σ (epoch stopped):

| shape | scratch | warm-start | warm + shrink-perturb |
|---|---|---|---|
| ε=0.2, #0 | 0.056 (184) | **0.040** (71) | 0.045 (96) |
| ε=0.2, #1 | 0.053 (189) | **0.038** (43) | 0.041 (170) |
| ε=0.8, #0 | 0.057 (172) | 0.053 (151) | 0.053 (177) |
| ε=0.8, #1 | 0.053 (176) | 0.051 (170) | 0.050 (194) |

**Inside the village (ε = 0.2), scratch does not catch up.** It plateaus at σ ≈ 0.055 after ~185 epochs. The warm-started network plateaus at σ ≈ 0.039 after 40–70 epochs — a better solution, not merely a faster one. Warm-start at *epoch 1* (σ = 0.053–0.055) already matches scratch's fully converged value.

**A correction (Dec 2026).** This gap belongs mostly to the setup, not to the shapes. With a smaller network whose inputs are patch-invariant, trained with Gauss-Newton, scratch reaches σ ≈ 0.022–0.024 in 8 minutes on a T4 and the village start σ ≈ 0.020–0.022 in 4 minutes (ε = 0.2, villages A–D, two shapes and two seeds each). The village start is still 8.5% lower on average, but it mainly saves time. See [`optimizer/RESULTS.md`](optimizer/RESULTS.md).

**At the edge (ε = 0.8), it's a tie.** All arms converge to σ ≈ 0.05–0.057, within shape-to-shape noise (scratch alone spans 0.053–0.057 across the four shapes). Warm-start still reaches any given σ 2–3× sooner, but the quality advantage is gone. Somewhere between ε = 0.2 and 0.8 the village stops giving a better answer and only gives a faster one.

**No inherited-basin pathology.** Warm-starting can trap an optimiser in a poor basin inherited from the source task (Ash & Adams, *On warm-starting neural network training*, NeurIPS 2020). We checked with their proposed fix — shrink weights by 0.5 and add N(0, 0.01) noise before fine-tuning. It never beat plain warm-start: worse at ε = 0.2, tied at ε = 0.8. The specialist's weights are a genuine head start, not a trap.

![Convergence: scratch vs warm-start vs shrink-perturb, ε=0.2 and ε=0.8](figures/fig4_convergence.png)

### 4. Are the hard shapes the near-singular ones?

A natural worry about Sections 2–3 is that some perturbed shapes are hard not because they are far from the village but because they happen to lie close to the discriminant locus, where the bicubic becomes singular (p = 0 and all six partials ∂p/∂z_j vanish at the same point). As a proxy for distance to the discriminant we sample ~24 000 points on each shape with the same line-intersection construction cymetric uses, normalise each ℙ² factor to unit norm, and take the 1st percentile of |∇p| over its median. A shape close to a singular one has a tail of points where the gradient nearly vanishes, so its score drops. The same statistic computed on cymetric's own 50 000 sampled points agrees at Spearman 0.87 over the 90 shapes with a cached dataset, and 40 fresh random bicubics give the reference distribution.

**Nothing is near-degenerate.** All 118 experiment shapes (4 bases, 48 training shapes, 12 held-outs, 48 radius shapes, 6 strangers) fall inside the band spanned by the 40 random bicubics (0.48–0.55 vs 0.47–0.56), and the smallest gradient found on any shape is 0.2–0.3× the median, never the orders-of-magnitude collapse a near-singular shape would show. The score is essentially a per-village constant (each village's shapes cluster within ±0.005 of their base) and has no relation to held-out difficulty across villages: C has the lowest score and the best zero-shot σ.

**Difficulty is ε.** Over the 24 radius shapes of villages A and D, σ tracks ε at Spearman 0.98 (zero-shot) and 0.97 (warm-start). After removing the ε trend a weak correlation with the low-gradient tail remains (≈0.6 on 24 shapes; the shape with the fatter tail is the slightly harder member of its pair in 5 of 6 pairs that differ by more than the sampling and Monte-Carlo noise), and the same score correlates with scratch difficulty (+0.4), which does not depend on ε at all. We read this as intrinsic shape difficulty — where curvature concentrates — rather than degeneration; the σ differences involved are 0.001–0.04. Neither the ε = 0.8 tie nor the ranking of hard shapes is explained by nearness to the discriminant.

![Degeneration check: score vs random bicubics, and score vs σ](figures/fig5_degeneration.png)

### 5. Does it hold on a second family?

Partly (Dec 2026). On the (2,4) hypersurface in ℙ¹ × ℙ³, with two villages and the newer small network (not the setup of Sections 1–4): zero-shot error again rises smoothly with distance, and a village start reaches scratch's final accuracy in about a third of the time (median of 8 pairs at ε = 0.2). It does not give a clearly better final answer. In that first run accuracy was worse than on the bicubic (σ ≈ 0.015 and 0.027), and every village run at ε = 0.2 had a few points in 50 000 where the metric was not positive. See [`family24/RESULTS.md`](family24/RESULTS.md).

Both problems came mainly from the volume constant κ, which cymetric's sampling puts 2 to 3.5% too low on this family (by less than 1% on the bicubic). With the right constant and extra training points deep in the near-singular region, σ is 0.015 and 0.014 at ε = 0.2, and no point where the metric is not positive was found among 2 million per network. The comparisons between village and scratch starts above were made with the old constant and have not been repeated. See [`family24/RESULTS2.md`](family24/RESULTS2.md) and [`family24/RESULTS3.md`](family24/RESULTS3.md).

---

## What this means

1. **Tile the landscape.** A village of radius ε ≈ 0.2 in recipe space gives converged-quality metrics for any shape inside it after a handful of fine-tuning epochs. Coverage is a question of how many villages you can afford to seed, not whether transfer works.
2. **Don't build one big model yet.** At this capacity the shared generalist learns nothing. Whether a much larger network or a different conditioning scheme changes that is open; the router-plus-specialists design sidesteps it.
3. **Report converged baselines.** The 10-epoch scratch numbers in Section 2 overstate the gap by a factor of ~3. The honest gap is 1.4× at convergence inside the village and ~200× in epochs-to-reach-it. Both are worth having; only the second is large.

---

## Limitations

- Sections 1–4 cover one family (bicubic), one village studied to convergence (A), two shapes per radius. Village D replicates the fixed-budget results only.
- The village boundary is bracketed (between ε = 0.2 and 0.8), not located.
- "Recipe distance" is Euclidean on normalised coefficients modulo phase; it is not a moduli-space metric and is not invariant under the full symmetry group of the ambient space. Of the 100 coefficient directions, 16 are PGL(3)×PGL(3) reparametrisations and one is overall scale, so ε overstates the distance moved in the 83-dimensional complex-structure moduli space.
- The degeneration proxy (Section 4) sees only sampled points; a singular locus with a very small basin could be missed by the percentile statistic, though the minimum-gradient statistic never collapsed either.
- σ measures Ricci-flatness on sample points; nothing here is validated against a known exact metric or a downstream physical quantity.
- No hyperparameter search on the specialist architecture.

---

## Reproduce

```
scripts/moduli_net_v5.py   # villages A–D, specialists, router, held-out tests (Section 1)
scripts/radius.py          # Section 2 (--base=A|B|C|D, --long for the 30-epoch budget)
scripts/convergence.py     # Section 3 (--base=A; early stopping, 300-epoch ceiling)
scripts/degeneration.py    # Section 4 (numpy only, CPU, ~6 min; run in the folder with the CSV logs)
results/*.csv              # the logs behind every table above
```

Each script caches sampled points under `moduli_data_*/` and appends to a CSV log, so an interrupted run resumes. Sampling 50 000 points per shape is the slow step and is CPU-bound; training is ~18 s/epoch on an L4.

Environment: cymetric from GitHub in a Python 3.11 venv with CUDA 11 pip wheels — see `notebooks/` for the exact pins.

---

## Next

- Repeat the village against scratch comparison on the second family with the corrected volume constant (see Section 5).
- Locate the village boundary (ε = 0.3, 0.4, 0.5, 0.6 to convergence).
- Report distances in the Weil–Petersson metric on complex-structure moduli space rather than in coefficient space, so "village radius" is a statement about the geometry rather than the parametrisation.
- Downstream: Yukawa couplings / mass ratios on a three-generation ℤ₃×ℤ₃ quotient of the bicubic, where the metric's accuracy actually cashes out.

Contact: justus@numinalabs.app

[^1]: 10-epoch scratch under the fast LR-decay schedule; this overstates the gap. See the correction at the end of §2 and the converged comparison in §3.
