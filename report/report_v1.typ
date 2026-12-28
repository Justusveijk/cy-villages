// Report v1. Build from the repo root: python report/build.py
#set document(title: "How far does a Calabi-Yau metric network transfer?", author: "Justus van Eijk")
#set page(paper: "a4", margin: (x: 2.4cm, y: 2.3cm), numbering: "1", header: context if counter(page).get().first() > 1 [#set text(8pt, fill: luma(110)); How far does a Calabi–Yau metric network transfer? #h(1fr) Draft v1, updated 28 December 2026])
#set text(font: "New Computer Modern", size: 10.3pt, lang: "en", region: "gb")
#set par(justify: true, leading: .62em, spacing: .95em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.5em, below: .8em, text(13pt, it))
#show heading.where(level: 2): it => block(above: 1.2em, below: .7em, text(11pt, it))
#show figure.caption: it => block(width: 100%, align(left, text(8.8pt)[*#it.supplement #context it.counter.display(it.numbering).* #it.body]))
#show figure.where(kind: table): set figure.caption(position: top)
#set figure(placement: auto)
#show figure: set block(above: 1.3em, below: 1.3em)
#show link: set text(fill: rgb("#1c5cab"))
#show cite: set text(fill: rgb("#1c5cab"))
#set table(stroke: none, inset: (x: 5pt, y: 3.4pt))
#let tab(cols, ..c, al: auto) = { set text(8.8pt); set par(justify: false); table(columns: cols, align: al, table.hline(stroke: .8pt), ..c, table.hline(stroke: .8pt)) }
#let mid = table.hline(stroke: .4pt)
#let PP = $PP$

#align(center)[
  #text(17pt, weight: "bold")[How far does a Calabi–Yau metric network transfer?]
  #v(-.3em)
  #text(12pt)[Villages in complex-structure moduli space]
  #v(.3em)
  Justus van Eijk \
  #text(9.3pt)[Numina Labs / University of Amsterdam] \
  #text(9.3pt)[Draft v1, updated 28 December 2026. Not peer reviewed.]
]

#block(inset: (x: 1.1cm, y: .3em))[
  #set text(9.5pt)
  *Abstract.* Neural networks can approximate the Ricci-flat metric of a Calabi–Yau threefold, but they are usually trained for one shape at a time. We measure how much of that work carries over to nearby shapes when the complex structure moves in random directions. A _village_ is a neighbourhood of shapes around a centre, served by a network trained there. On generic bicubics in $PP^2 times PP^2$ and generic $(2,4)$ hypersurfaces in $PP^1 times PP^3$ the error of a reused network rises gradually with distance. Starting from a trained neighbour mainly saves time. On the bicubic the training steps needed, as a fraction of those from scratch, are close to $0.75 d$ for a neighbour at distance $d$, and the help is gone at $d approx 1.3$, where shapes are unrelated. The planned test for a gradual fade was met up to $d approx 1$ and just missed in the last interval (slope 1.52, limit 1.5). The final error is only 7 to 9% lower than from scratch, under the 10% limit set in advance. Villages are lopsided: at equal distance the worst direction costs 7 to 8 times as much extra error as the best. In a toy model with 11 families, metrics from a village start and from scratch give the same ratio of two masses within 0.7%. They match a calculation that needs no metric within 1%, but only after extra training near almost-singular points and a correction for the finite set of trial forms. The evidence is limited to two families, few villages, and one or two random seeds per run.
]

= Introduction

Superstring theory in ten dimensions gives four-dimensional physics after six dimensions are curled up, often on a Calabi–Yau threefold. Masses and couplings then depend on the Ricci-flat metric of that threefold. Yau's theorem guarantees that this metric exists @yau, but no closed formula is known for a compact threefold, so it has to be approximated numerically.

There are many candidate shapes. The Kreuzer–Skarke list alone contains 473,800,776 reflexive polytopes @ks, and each geometry comes with continuous parameters, its moduli. If every shape needs its own training run from nothing, a broad search is slow. This report asks a narrow question about that cost:

#align(center, block(width: 88%)[_If a network already knows the metric of one shape, how much does that help on another shape at a given distance in complex-structure moduli space?_])

We call the neighbourhood in which the help is useful a _village_. The main findings are:

+ One shared network for unrelated shapes failed at the sizes we tried, while one network per neighbourhood works (@sec-spec).
+ Transfer fades gradually with distance on both families tested (@sec-dist). On the bicubic one curve describes the work saved for all pairs of villages (@sec-curve).
+ A village start saves a large part of the training time. With a good training setup it changes the final error by less than 10% (@sec-catch, @sec-second).
+ Villages are lopsided: some directions of change cost far more than others (@sec-shape). Both the fade and the lopsidedness also appear for Donaldson's classical method (@sec-classical).
+ In a toy model, a village start gives the same mass ratio as training from scratch. The average error $sigma$ does not show whether that ratio is right (@sec-yukawa).

We also correct two earlier statements of this project: that training from scratch never catches up, and that covering a whole moduli space with villages is only a matter of engineering (@sec-disc).

= Related work

*Numerical metrics.* Donaldson's balanced metrics gave a practical algorithm @donaldson, developed further for threefolds in @dklr and by energy minimisation in @headrick. Machine learning entered with @ashmore, followed by networks that learn the metric or its Kähler potential directly @anderson @dlq @jejjala. The package `cymetric` @cymetric1 @cymetric2 covers complete intersections and toric hypersurfaces and is the basis of this work. `cyjax` @cyjax and `cymyc` @cymyc are alternatives built on JAX.

*Dependence on moduli.* Anderson et al. @anderson were the first to learn metrics with complex-structure dependence, on a one-parameter family of quintics. Lee and Lukas @leelukas fitted analytic Kähler potentials on one-parameter quintic and bicubic families. Constantin, Lukas and Nutricati @cln treated the Kähler moduli of a symmetric bicubic and a symmetric $(2,4)$ hypersurface, the same two families as here. They start each network from the nearest point already solved, and report that 10 epochs then suffice after a first run of 240. Their complex structure is fixed. A follow-up covers 2037 points in the combined moduli space of a one-parameter bicubic family @clln.

*What is different here.* These papers move along one to three chosen parameters, mostly on symmetric shapes. We move in random directions of the full coefficient space of generic shapes (83 and 86 complex-structure directions), and measure how the benefit depends on distance. In the searches we did up to 28 December 2026 we found no earlier work that measures this. Those searches do not amount to a systematic review.

*Physical couplings.* Normalised Yukawa couplings have been computed with learned metrics for several models with standard embedding @yuk1 @yuk2 @cymyc. In that setting the matter-field normalisation is also known without a metric, which gives us an exact value to compare with (@sec-yukawa).

*Warm starts in general.* Starting a network from earlier weights can also harm the final result @ash. We tested for this with the remedy proposed there (@sec-catch).

= Setup

== Shapes, distance and villages

A bicubic is the zero set of a polynomial $p$ of bidegree $(3,3)$ in $PP^2 times PP^2$. It has 100 complex coefficients, and we call the coefficient vector, scaled to unit length, the _recipe_. Of these 100 directions, 16 only change coordinates and one is an overall scale, which leaves $h^(2,1) = 83$ true shape directions. The second family is the $(2,4)$ hypersurface in $PP^1 times PP^3$, with 105 coefficients and $h^(2,1) = 86$. We fix the Kähler class to $(1,1)$ in both.

A village has a random centre recipe $c_0$. A shape at distance $epsilon$ is $c_0 + epsilon n$, rescaled to unit length, where $n$ is a random unit vector. The bicubic villages are called A, B, C and D, and the $(2,4)$ villages P and Q. For small $epsilon$ the distance between recipes, up to an overall phase, is close to $epsilon$; at $epsilon = 0.8$ it is about 0.66. Two unrelated random recipes are about 1.3 to 1.4 apart. This distance is simple but not intrinsic (@sec-limits).

== Error measure

The metric is $g = g_"FS" + partial overline(partial) phi$, where $g_"FS"$ is the Fubini–Study metric and $phi$ is the network output. For a Ricci-flat metric, $det g = kappa |Omega|^2$ with a constant $kappa$ fixed by the volume. The error is
$ sigma = lr(chevron.l abs(1 - (det g) / (kappa |Omega|^2)) chevron.r), $
a plain average over sampled points that were not used in training. It is zero for the exact metric; lower is better. Untrained networks in this report start at about 0.45 to 0.55. The average is not weighted by volume unless stated. In the later runs $kappa$ is corrected so that the volume is exact, and we also check that $g$ is positive at every sampled point.

== Two training setups

The project used two setups, and the difference between them matters for the conclusions (@tab-setup). The first follows common `cymetric` practice. The second was built in December 2026. Its inputs are the products $z_i overline(z)_j \/ |z|^2$ in each projective factor, so $phi$ agrees between coordinate patches by construction. It is small enough for Levenberg–Marquardt, a damped Gauss–Newton method that uses all training points in each step.

#figure(caption: [The two training setups. The last column is the second setup with the additions used on the $(2,4)$ family.],
tab((auto, 1fr, 1fr, 1.15fr), al: left, [], [*First setup*], [*Second setup*], [*Second setup, (2,4) runs*], mid,
[Network], [4 layers of 256, GELU], [3 layers of 96, tanh], [3 layers of 96, tanh],
[Weights], [about 201,000], [20,545], [21,025],
[Inputs], [12 real coordinates], [patch-invariant products], [same, plus $log(|dif p|^2 + "const")$],
[Optimiser], [Adam], [Levenberg–Marquardt], [Levenberg–Marquardt],
[Training points], [45,000], [45,000], [45,000 + 30,000 near-singular],
[Budget per shape], [up to 300 epochs, early stopping], [240 s (village), 480 s (scratch)], [750 s in every arm],
[Hardware], [Colab L4], [Kaggle T4], [Kaggle T4]))<tab-setup>

In the first setup the village network, the _specialist_, is trained for 25 epochs on 12 shapes at $epsilon = 0.05$ around the centre. In the second it is trained for 450 s on the centre shape only. A _village start_ continues from those weights on the new shape. _From scratch_ means random weights.

From December on, each experiment had a written plan with its success limits before it ran, and the verdicts below use those limits. The September experiments (the first setup) had no such plan and should be read as exploratory.

= Results

== One network per neighbourhood <sec-spec>

We first tried a single network for many shapes. Networks that received the recipe as an extra input improved on their 16 training shapes and got worse on unseen ones. A network shared by all four villages without that input stalled at $sigma approx 0.45$, about the level of no training at all, even when it started from a good specialist. These runs are described in the project note, but their logs are not in the repository. They rule out only the sizes and designs we tried.

One specialist per village does work (@tab-spec). A new shape can be sent to the right village by recipe distance alone: the nearest village centre was correct for all 12 held-out shapes. This is an easy test, because the shapes lie 0.05 from their own centre and about 1.3 from the others.

#figure(caption: [Transfer to unseen shapes at $epsilon = 0.05$, first setup, one run per entry. Ranges are over 12 shapes, three per village (first two rows), and over six random shapes that belong to no village (last row). "Best" is the lowest $sigma$ in 10 epochs.],
tab((1fr, auto, auto), al: (left, center, center), [*Start*], [*$sigma$ before training*], [*Best $sigma$ in 10 epochs*], mid,
[Own village's specialist], [0.043–0.059], [0.024–0.026],
[From scratch], [0.48–0.55], [0.159–0.181],
[Shape without a village, from a specialist], [0.54–0.62], [0.101–0.114]))<tab-spec>

The from-scratch column needs care. Ten epochs with a fast learning-rate decay treat a random start badly, and with a slower decay scratch reaches 0.12 to 0.13 at epoch 10. @sec-catch gives the fair comparison.

== Help fades gradually with distance <sec-dist>

@fig-dist shows the error against distance. On the bicubic, a specialist applied without any training goes from 0.037 at $epsilon = 0.02$ to 0.36 at $epsilon = 0.8$, averaged over villages A and D. There is no distance at which it suddenly stops working. On the $(2,4)$ family the same test gives 0.017 to 0.30. The steepest local slope of $log sigma$ against $log epsilon$ there is 0.94; the plan called a slope above 2 a cliff. The centre network of the other village gives 0.47 to 0.50 at every distance, so what helps is closeness and not merely having been trained.

#figure(image("figures/fig1_distance.svg", width: 100%), caption: [Error against distance. Left: bicubic, first setup, mean of four shapes per distance (two each in villages A and D). Right: $(2,4)$ family, second setup, networks applied without training, mean of two shapes per distance and village.])<fig-dist>

== Does training from scratch catch up? <sec-catch>

*First setup: no.* In village A we trained two shapes at each of two distances until early stopping (@fig-conv). At $epsilon = 0.2$ the village start ended at 0.040 and 0.038, scratch at 0.056 and 0.053. After one epoch the village start had already matched the best value scratch ever reached. At $epsilon = 0.8$ the results were 0.053 and 0.051 against 0.057 and 0.053: a small difference, reached sooner. Repeating the first shape on a CPU and on a Kaggle T4 gave 0.040 on both for the village start, and 0.059 and 0.053 for scratch. The remedy of @ash, shrinking the old weights and adding noise, never clearly beat a plain village start, so we saw no sign that the old weights were a trap.

#figure(image("figures/fig2_convergence.svg", width: 100%), caption: [First setup, village A, trained until early stopping. One run per curve.])<fig-conv>

*Second setup: nearly.* With the smaller network and Gauss–Newton steps, scratch itself improves by more than a factor of two, and most of the gap closes (@tab-four, @fig-final). At $epsilon = 0.2$ the village start is lower in all 16 matched pairs, by 8.5% on average (standard error 0.5 if the pairs are treated as independent). It does so with half the training time, but it stays under the 10% we had set as the limit for "a better answer". At $epsilon = 0.8$ there is no gain: the village start is 1.6% higher on average over 8 pairs. The advantage is speed. One step of 11 to 13 seconds from the village gives $sigma$ of 0.033 to 0.038 and two steps give 0.026 to 0.029, for which scratch needs about 4 to 6 minutes.

#figure(caption: [Second setup on the bicubic: mean final $sigma$ on 5,000 held-out points. Near: two shapes with two seeds. Far: one shape with two seeds.],
tab((1fr, auto, auto, auto, auto), al: (left, center, center, center, center), [], table.cell(colspan: 2)[*Near, $epsilon = 0.2$*], table.cell(colspan: 2)[*Far, $epsilon = 0.8$*],
[*Village*], [village start, 240 s], [scratch, 480 s], [village start, 240 s], [scratch, 480 s], mid,
[A], [0.0205], [0.0224], [0.0232], [0.0223],
[B], [0.0205], [0.0226], [0.0225], [0.0216],
[C], [0.0197], [0.0218], [0.0230], [0.0234],
[D], [0.0224], [0.0240], [0.0243], [0.0243]))<tab-four>

So the statement that scratch does not catch up described the first setup, not the shapes. A control run on one shape separates the causes. The new network trained with Adam reached 0.030 from scratch and 0.024 from the village, against 0.020 and 0.019 with Gauss–Newton. About three quarters of the improvement therefore comes from the network and the rest from the optimiser. This is one shape and one seed, with an untuned Adam learning rate, and the form of the loss changed too. All 12 village networks of the first seed were scored again in `cymetric` on 10,000 fresh points: 0.020 to 0.024, with a positive metric at every point.

#figure(image("figures/fig3_final.svg", width: 100%), caption: [Final error at $epsilon = 0.2$, second setup. Each grey line joins a matched pair: same shape, same seed. The bicubic values are on held-out points, the $(2,4)$ values on 50,000 fresh points. The two families used different budgets and training points, so compare within a panel, not between them.])<fig-final>

== A second family <sec-second>

The $(2,4)$ family tests whether this is a peculiarity of the bicubic. Two villages with two shapes each at $epsilon = 0.2$ were trained from their own centre, from scratch, and from the centre of the _other_ village as a null test. The limits were fixed in advance (@tab-second, @fig-curves).

#figure(caption: [Second family at $epsilon = 0.2$: planned limits and results. "Level" is 1.1 times the final held-out $sigma$ of the matched scratch run.],
tab((1.15fr, 1.4fr, 1.6fr, auto), al: left, [*Question*], [*Limit set in advance*], [*Result*], [*Met*], mid,
[Faster?], [reaches the level in at most half of scratch's time, 6 of 8 pairs], [7 of 8 pairs; median 19% of the time], [yes],
[Better final answer?], [at least 10% lower $sigma$ on average], [7.3% lower; lower in 7 of 8 pairs], [*no*],
[Is it closeness?], [at most half the time of the other village's start, 3 of 4 shapes], [4 of 4 shapes], [yes],
[Slope, not cliff?], [largest log slope at most 1.5; own network twice as good as the other at 0.2], [0.94; 4.5 and 5.2 times as good], [yes]))<tab-second>

Mean errors on 50,000 fresh points were 0.0149 (P) and 0.0139 (Q) from the village, against 0.0158 and 0.0153 from scratch. No sampled point had a non-positive metric in any of the 20 runs. The 450 s spent on the centre is not included in the time ratio. A village start saved about 440 s per shape on average, so the centre pays for itself from the second shape on. Distance 0.8 was not repeated with the corrected setup described next.

#figure(image("figures/fig4_curves.svg", width: 100%), caption: [Second family, $epsilon = 0.2$, first seed. All arms use the same points and 750 s. The own-village start drops fastest on all four shapes, and the curves approach each other at the end.])<fig-curves>

*A wrong volume constant.* These are the second set of runs. The first set used the value of $kappa$ that `cymetric` estimated from its samples, which on this family came out 2 to 3.5% too low. We traced about two thirds to three quarters of that, on two shapes, to the sampling: points are drawn in equal numbers from two kinds of lines, while the weights fit a 2 to 1 mixture. The rest is unexplained. In the bicubic the two factors play the same role and this error cancels; there any error is below 1%. An independent calculation of $kappa$, which reproduces the exact volume of 14 to 0.01%, fixed it. With the old constant, four networks had 539 non-positive points among 8 million; with the new one and the same training points, 3; with 30,000 extra training points near almost-singular spots, none. The village verdicts were the same before and after. Our first check could not see the error, because it used the same points and weights as $kappa$ itself. We have not yet confirmed this diagnosis with the authors of `cymetric`.

== One curve for the work saved <sec-curve>

The tests so far compare a few fixed distances. To get a curve we took all six pairs of bicubic villages and placed three shapes on the straight line between the two centres, at 10%, 30% and 50%. Each shape was trained from scratch and from both ends, which gives 36 transfers at distances $d$ from 0.11 to 1.31. We count training steps until the error is within 10% of the final value from scratch, and write $R$ for the steps from the neighbour divided by the steps from scratch. All runs use the second setup without additions. The best power law is
$ R = 0.75 thin d^(1.03 plus.minus 0.04), $
so half the distance means about half the work (@fig-curve, left). It reaches 1 at $d approx 1.3$, the distance between two unrelated shapes. At $d = 0.2$ it gives 14%, close to the 19% of the time measured on the $(2,4)$ family.

#figure(image("figures/fig6_curve.svg", width: 100%), caption: [Work needed from a trained neighbour, bicubic, second setup, one run per point. Left: 36 transfers between pairs of villages, with the fitted power law, and six starts from an unrelated third village. Right: the same measure at distance 0.29 along the best, a random and the worst direction, in three villages.])<fig-curve>

@tab-curve gives the planned tests. The slope test was *just missed*. It asked that $log R$ never rise more than 1.5 times as fast as $log d$ between neighbouring distance bins, and the last interval, from 1.03 to 1.26, gave 1.52. We had defined a cliff as a slope above 2, so this is not a cliff, but a gradual fade is confirmed only up to $d approx 1$.

#figure(caption: [The transfer curve on the bicubic: planned limits and results.],
tab((1.35fr, 1.5fr, 1.5fr, auto), al: left, [*Question*], [*Limit set in advance*], [*Result*], [*Met*], mid,
[Does one curve predict a village pair left out of the fit?], [error in $log R$ at most 0.25; at least half the variance explained], [0.17; 96%], [yes],
[Gradual at every distance?], [largest log slope between bins at most 1.5], [1.14, 0.80, 0.95, *1.52*], [*just missed*],
[Is it closeness?], [an unrelated third village is worse for all 6 shapes], [6 of 6: $R$ of 0.88 to 1.14, against 0.06 to 0.10], [yes],
[Does distance matter?], [shuffled distances fit as well in under 1% of cases], [0 of 1000], [yes]))<tab-curve>

The exponent depends somewhat on the accuracy asked for: between 1.07 and 1.36 when the target is 1.3 to 2.5 times the final error from scratch. The 36 transfers share 18 target shapes and 4 centres, so the quoted uncertainty is probably too small. These runs stop at a fixed error, so they say nothing about which start ends better.

== The shape of a village <sec-shape>

Is a village a round ball, or a thin slice that is long in some directions? For a small move the error of a reused network is linear in the move, so a single matrix describes every direction at once. We computed it for the four bicubic centre networks, with coordinate changes removed, which leaves 166 real directions. We then checked it on fresh shapes. At a distance of 0.05 it predicts the extra error within 5% for the worst and the random directions. At 0.2 it is 17 to 29% too high in the worst direction, so the ratios below are measured, not predicted.

The answer is neither: villages are _lopsided_. At distance 0.2 the worst direction costs 7.1 to 7.6 times as much extra error (root mean square) as the best, in all four villages. The effective number of directions (participation ratio) is 63 to 71 out of 166; a round village would give 165. Both meet the limits set in advance for "lopsided", a ratio above 4 and at least 25 directions. The directions towards the other villages are not special by the planned test.

Training agrees (@fig-curve, right). At distance 0.29 a start along the best direction needs 9 to 11% of the steps from scratch, and along the worst 26 to 41%, with one run each in three villages. In village A the random direction needed slightly more steps than the worst one. So the curve above holds for typical directions, and direction can change the work by a factor of 2 to 4 at the same distance. A distance that weights directions by their cost did not repair this: it overstates the effect about as much as plain distance ignores it.

== Are difficult shapes nearly singular? <sec-sing>

Perhaps distant shapes are hard only because some lie near a singular shape. As a proxy we used the first percentile of the gradient norm $|nabla p|$ over sampled points, divided by its median. All 118 shapes of the first setup fall between 0.48 and 0.55, inside the band of 40 fresh random bicubics (0.47 to 0.56). None is close to singular by this measure, although a very small singular region could be missed. Over the 24 shapes of the distance test, the untrained error follows $epsilon$ almost perfectly (Spearman 0.99). In these samples difficulty is distance.

== How low the error goes <sec-low>

The value of a village depends on the accuracy wanted, so we also pushed the error down on the bicubic (@tab-low). More training points helped. So did an input that marks where the shape is almost singular, but only when extra training points were placed there. Without them the metric was not positive at some fresh points in village A.

#figure(caption: [Lowering the error on the bicubic at $epsilon = 0.2$, all from a village start. One shape per village, two seeds unless marked. Fresh points, corrected $kappa$. Time is per shape, after the centre was trained.],
tab((1fr, auto, auto, auto), al: (left, center, center, center), [*Training*], [*Points*], [*Time*], [*$sigma$*], mid,
[Second setup, village A], [45,000], [600 s], [0.0204, 0.0205],
[More points, village A], [445,000], [4,200 s], [0.0136, 0.0137],
[More points and a second network on top, village A], [445,000], [7,800 s], [0.0116 (one seed)],
[Near-singular input and extra points there, village A], [75,000], [1,000 s], [0.0100, 0.0097],
[Near-singular input and extra points there, village B], [75,000], [1,000 s], [0.0111, 0.0112]))<tab-low>

The gain in the last two rows also includes 400 s more time and more points than the first row, and that share was not measured. The bicubic comparison of village start and scratch (@tab-four) was not repeated at this accuracy.

== The same question without neural networks <sec-classical>

Is the gradual fade a property of the networks or of the geometry? Donaldson's balanced metrics @donaldson have a unique answer for each shape and degree $k$, so they contain no training effects. We computed them on generic quintics and bicubics and reused the centre's metric on nearby shapes.

*The fade is there too.* The error rises smoothly with distance, and faster for the more accurate metric (@fig-classical, left). At $epsilon = 0.2$ on the bicubic, reuse costs 17% at $k = 2$ and 71% at $k = 3$. The networks of the first setup, more accurate still, continue the trend. If the trend holds, a village shrinks as the accuracy target tightens, so its size should always be quoted together with an error level. Two values of $k$ and one centre are not enough for a law. Because the balanced metric is unique, a warm start cannot end better there, and it saved at most two of about ten to thirteen iterations.

*Lopsided here as well.* We moved the centre shape along 60 random directions, after removing pure coordinate changes, and looked at how strongly the metric responds. The effective number of directions (participation ratio) is 19 on the quintic and 21 on the bicubic, where a uniform response would give about 57. At distance 0.2 the stiffest direction costs roughly 9 times as much extra error as the softest on the quintic and 6 times on the bicubic (@fig-classical, right). On three unrelated quintics the stiff directions overlap only in part. This agrees with the network result of @sec-shape, although the numbers of directions cannot be compared one to one, because this test sampled only 60.

#figure(image("figures/fig5_classical.svg", width: 100%), caption: [Classical control. Left: error of the reused centre metric divided by the error of the shape's own metric, on the bicubic. $k = 2$ is the mean of two shapes; $k = 3$ is two shapes at 0.1 and 0.2 and one elsewhere. The network curve divides by a fixed 0.045, the specialists' typical error, so it can fall below 1. Right: extra error after a move of 0.2 along the stiffest, a random, and the softest direction, coordinate changes removed, one centre each.])<fig-classical>

== A first physics number <sec-yukawa>

Is a metric from a village start good enough for physics? We tested one number in a toy model: the bicubic divided by $ZZ_3 times ZZ_3$, with standard embedding. It has 11 shape parameters and 11 matter families, not three, and its gauge group is $E_6$. One of the 11 matter fields plays the role of the Higgs. The number is $m_2 \/ m_1$, the ratio of the second-heaviest to the heaviest mass after all fields are normalised. In this model the ratio can also be computed without any metric, from algebra and the Weil–Petersson metric, up to a sampling error of 0.3 to 0.5%. We call that value exact.

We used three shapes in two villages of this symmetric family, two seeds each. The plan asked that village start and scratch agree within 1%, and that both lie within 1% of the exact value.

*First run: inconclusive.* With the usual 45,000 training points the two starts agreed within 0.6% on every shape, but on one shape both missed the exact value by 8 to 9% (@tab-yukawa). The average error did not warn of this: $sigma$ was 0.022 to 0.025 there, about the same as on the other two. The miss came from the 0.1% of points where the shape is closest to singular. There the metric has only half to nine tenths of the correct volume, and those points carry 30% of the Higgs normalisation.

*Second run: agreement.* We then planned a repair with two recipes, both reported here. Adding 30,000 training points near the almost-singular spots brought the miss down to 2 to 3%. Adding the near-singular input of @tab-setup as well brought all 12 networks within 1% of the exact value, and village and scratch within 0.5% of each other. The largest miss over all ten mass ratios was 1.1%.

#figure(caption: [$m_2 \/ m_1$ in the toy model: deviation from the exact value in per cent, seeds 0 and 1, after the finite-basis correction described in the text.],
tab((1.25fr, auto, 1fr, 1fr, 1fr, 1fr), al: (left, center, center, center, center, center), [], [], table.cell(colspan: 2)[*First run, 45,000 points*], table.cell(colspan: 2)[*Extra points and input*],
[*Shape*], [*Exact*], [village start], [scratch], [village start], [scratch], mid,
[Village 0, distance 0.2], [0.686 ± 0.002], [+1.4, +1.6], [+1.2, +1.3], [0.0, +0.1], [0.0, −0.1],
[Village 0, distance 0.5], [0.640 ± 0.003], [*−8.5, −9.2*], [*−8.4, −9.3*], [−0.8, −0.7], [−0.3, −0.4],
[Village 1, distance 0.2], [0.533 ± 0.003], [−0.1, −0.2], [+0.5, +0.3], [0.0, 0.0], [0.0, 0.0]))<tab-yukawa>

*Time.* With the second recipe a village start at distance 0.2 was within 0.4% of the exact value after 4 of 36 steps, about 75 seconds, in all four runs. From scratch the miss at that point was 0.3 to 6.7%. At distance 0.5 there was no clear advantage at 4 steps. Using the village network without any training is not enough: it misses by 1 to 4% at 0.2 and by about 25% at 0.5.

*How much this shows.* It is a mild test, for two reasons. First, the matter normalisation in this model is topological, so the metric enters only through its volume. An untrained metric still misses by 12 to 25%, so the number does feel the metric, but a general model has more ways to go wrong. Second, our finite set of trial forms leaves an error of its own. We measured it with the true volume on the same points and divided it out, and that correction uses the exact normalisation. Without it the second-recipe networks miss the exact value by 0.9 to 2.7%, in the same way for village start and scratch. The agreement between the two starts is therefore the stronger result, and the agreement with the exact value mainly tests the volume of the metric.

= Discussion <sec-disc>

*What a village is good for.* Its main use is saving time. If several shapes are needed in one region, one centre network cuts the work per shape a lot: at distance 0.2, to about a seventh of the steps from scratch on the bicubic and a fifth of the time on the second family. This holds if an error within 10% of the scratch result is enough. If only one shape is needed, train it from scratch. A better final metric is not a reason to use villages: with a good setup the gain was below 10% in both families.

*A lesson about baselines.* At $epsilon = 0.2$ on the bicubic, the gap in final error went from a factor of about 4 (first setup, ten epochs), to 1.4 (first setup, converged), to 1.09 (second setup). The first step came from giving scratch enough time, the second from a better network and optimiser for both. Similar claims about warm starts should be tested against a strong from-scratch baseline.

*Covering moduli space.* An earlier version of the project page called full coverage an engineering problem. We withdraw that for whole families. With villages of radius 0.2 to 0.4 in 83 complex dimensions, simple counting gives between $10^29$ and $10^86$ villages for the bicubic, even if the lopsidedness is used. These exponents are very rough, but no plausible correction makes the number practical. Small families are different. The same counting gives roughly 10 to 1000 villages for the three-parameter quotient of the split bicubic that carries a three-generation model @triad. It gives $10^4$ to $10^11$ for the $ZZ_3 times ZZ_3$ quotient of the bicubic with $h^(2,1) = 11$ @cd. The counting borrows its lopsidedness from the classical test on the quintic. It has not been redone with the network values of @sec-shape, or tested on either quotient.

*Is the accuracy enough for physics?* In the toy model of @sec-yukawa it is, but $sigma$ is the wrong thing to look at. Two networks with nearly the same $sigma$ missed the mass ratio by 9% and by 2.5%, depending on whether the almost-singular spots had been sampled well. A metric meant for physics should be checked there, not only on average. For realistic models we cannot say yet. A recent calculation of quark masses used a network metric with a validation Monge–Ampère error of 0.0215 @chervonyi, near the level reached here, though the definitions may differ. Our own test on the tetra-quadric model of @quark changed the masses by at most 0.25% between $sigma approx 0.02$ and our finest metric. However, it did not reproduce the published ratio of two masses (0.56 in the paper, at least 0.88 here), and we do not know why. We therefore treat that test as inconclusive.

= Limitations <sec-limits>

@tab-ledger lists what each claim rests on. Beyond the small numbers, these limits matter most:

- *Seeds share data.* The two seeds of a shape change the initial weights, not the sampled points. The spread between them understates the full uncertainty, and pairs that share a shape are not independent.
- *Distance is not intrinsic.* Coefficient distance includes coordinate changes. In village A, rewriting a shape in other coordinates raised the specialist's error 5 to 8 times on the same manifold, and undoing the change removed that penalty. Recipes from other sources must therefore be aligned first. For random moves this matters little, since aligning them lowered the error by about 4% at $epsilon <= 0.2$. The Weil–Petersson metric would be a better measure.
- *Random directions, generic shapes.* We did not walk towards a singular shape on purpose. Most physics models live on symmetric shapes, and there we tested only the three of @sec-yukawa. The Kähler class was fixed.
- *$sigma$ is an average.* It can hide small regions where the metric is poor, and in @sec-yukawa it did. No non-positive point in a sample does not prove that there are none.
- *The physics test is a toy.* It has 11 families, and the metric enters only through its volume. It says nothing about real particles.
- *Time is hardware time.* Except in @sec-curve and @sec-shape, which count steps, speed-ups are wall-clock ratios on a T4, read off in steps of 16 to 20 seconds, and exclude training the centre.

#figure(caption: [What each result rests on.],
tab((1.75fr, 1.35fr, 1.6fr), al: left, [*Result*], [*Evidence*], [*Main gap*], mid,
[Shared network fails; specialists work], [4 villages, 1 run each], [Shared-network logs not in the repository],
[Slope, not cliff, bicubic], [villages A and D, 2 shapes per distance, 1 run], [First setup only],
[Slope, not cliff, (2,4)], [villages P and Q, 2 shapes per distance, 1 network each], [One seed per centre],
[Better final error, first setup], [village A, 4 shapes, 1 run each; one shape repeated twice], [Shrinks to 8.5% in the second setup],
[Bicubic, second setup], [4 villages, 3 shapes each, 2 seeds], [Unequal time budgets for the two arms],
[(2,4), faster start], [2 villages, 2 shapes each, 2 seeds], [Only $epsilon = 0.2$],
[(2,4), closeness (null test)], [4 shapes, 1 seed], [One seed],
[Network against optimiser], [1 shape, 1 seed], [Adam not tuned],
[Transfer curve, bicubic], [6 pairs of villages, 36 transfers, 1 run each], [One family; slope test just missed at the far end],
[Lopsided villages, networks], [4 villages; training checked in 3, 1 run each], [One family, one network per village],
[Classical fade and lopsidedness], [1 centre per family for the fade and the direction test], [Low accuracy],
[Mass ratio], [3 symmetric shapes in 2 villages, 2 seeds], [Toy model; metric enters only through its volume; second attempt after a repair]))<tab-ledger>

= Next steps

+ *A physical output that tests the whole metric.* Repeat the mass-ratio test in a model with a line bundle or a general bundle, where the metric enters through more than its volume. For quark masses the tetra-quadric discrepancy above has to be understood first.
+ *A better distance.* Neither plain distance nor the village's own cost describes distance and direction together. Something in between, or the Weil–Petersson distance @kl, may do so.
+ *The curve on the second family.* The transfer curve and the village shape were measured on the bicubic only.
+ *Confirm the volume constant.* Check the diagnosis of @sec-second with the authors of `cymetric`.

= Reproducibility and acknowledgements

Code, plans, logs and this report are at #link("https://github.com/Justusveijk/cy-villages")[github.com/Justusveijk/cy-villages]. The first setup is in `scripts/` and `results/`, the second in `optimizer/`. At the time of writing the other parts are in open pull requests: the nightly classical runs (1), the hardware repeats (2 and 3), the coordinate test (4), the accuracy and quark-mass tests (6), the second family (7), the transfer curve and village shape (9), and the mass ratio (10). The figures are drawn from the logs by `report/make_figures.py`.

This work uses `cymetric` by Larfors, Lukas, Ruehle and Schneider. AI assistance: the September experiments were built in conversation with Claude (Anthropic). The December experiments, including plans, code, runs and first analysis, were carried out by Claude for the author, as was the drafting of this report. Computing used Google Colab and free Kaggle GPUs.

#set text(9pt)
#set par(justify: false)
#show "Arxiv:": "arXiv:"
#bibliography("refs.yml", title: "References", style: "american-physics-society")
