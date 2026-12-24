# Plan: does a Gauss-Newton optimiser make a village more effective? (24 Dec 2026)

Written before any training run. Work by Claude (AI) for Justus van Eijk.

**Idea.** The AI search for fluid-equation singularities (Wang et al., arXiv 2509.14185) got its accuracy by
training physics-informed networks with Gauss-Newton instead of Adam. A Calabi-Yau metric network is the same
kind of object. Prior art against: arXiv 2607.18402 reports that L-BFGS did not pay off for CY metrics (read
only as a search summary). Gauss-Newton is a different method; no published use on CY metrics was found.

**Test.** Village A, shape r0.2_0 (eps 0.2), the repo's 45k/5k points and 4x256 network. CPU, float32.
Arms: warm + Adam (repo recipe), warm + Gauss-Newton, scratch + Gauss-Newton. Gauss-Newton is the
subsampled kernel form with momentum (SPRING, arXiv 2401.10190) on two residuals per point: 1 - det g/(kappa Omega), and
the patch mismatch phi(x') - phi(x).
**Measures**, on the 5k held-out points: sigma, and the repo's transition loss (phi must agree between patches;
otherwise a low sigma means nothing).

**Success (one shape, so a lead and not a result):** warm Gauss-Newton sigma at most 0.030, against 0.0396-0.0400
for converged warm Adam on this shape, with transition loss no worse than Adam's.
**Null:** sigma above 0.036 at 2x Adam's 10-epoch wall time. In between: inconclusive.
**Checks:** the JAX code must match cymetric's zero-shot sigma and transition loss before training; final weights are
re-scored in cymetric itself; damping/learning-rate settings tried are all logged and counted.

## Amendment, same day, after tuning the first arm but before any stage-2 run
Tuning (3 settings, about 55 s each, held-out points of the same shape) left Gauss-Newton on the full
4x256 network at sigma 0.074-0.082 after 55 s. One Adam epoch (about 44 s on CPU) already gives 0.055. Every step costs 2.8 s
because the network has 200k weights, so this arm looks like a null on CPU. It gets one longer run for the record, at Adam's
10-epoch wall time instead of 2x.

**Second test: small network + Gauss-Newton.** The high-accuracy PINN papers use small networks. With a few thousand weights,
the normal equations can be solved directly (Levenberg-Marquardt: a step is kept only if the loss on its batch drops).
Inputs are z_i conj(z_j)/|z|^2 for each P2, so phi agrees between patches exactly and the patch loss disappears.
Arms, same shape and points:
- `scratch`: Fubini-Study + small network.
- `stage2`: frozen specialist A + small network (the "second network corrects the first" idea of multi-stage networks).
- `village`: small network first trained on village A's base shape, then moved to r0.2_0.
Same thresholds as above (0.030 success, 0.036 null), plus wall time against Adam on the same machine. If an arm passes, repeat it on r0.2_1 and on one eps 0.8 shape
with settings frozen. All widths/dampings tried are logged.

## GPU run (written before it starts)
CPU result so far: a 5.4k-weight network reaches sigma 0.056 from scratch in 485 s, about what the 200k-weight network
reaches after 165-185 Adam epochs (7260 s on the same kind of CPU), but it stalls there. Two causes to separate: too few weights, or noise from a
new batch each step. So on a Kaggle T4, all 45k points every step (no batch noise):
1. Base shape, from scratch: 64x2, 64x3, 128x2, 96x3 (hidden width x layers). The size with the lowest held-out sigma on the *base* shape is kept.
2. With that size: r0.2_0, r0.2_1, r0.8_0, each from scratch and from the base-shape network. Final sigma is reported, not best.
Thresholds unchanged: 0.030 success, 0.036 null at eps 0.2. If village and scratch end at the same sigma at eps 0.2, then "scratch never
catches up" (README section 3) is a property of Adam training, not of the shapes, and the README needs that caveat.

First test, final: warm + Gauss-Newton on the 4x256 network ended at sigma 0.0536 after 445 s (160 steps, transition loss 0.00099), against
about 0.040 for Adam's 10 epochs in the same time. Null at the shortened budget, not at the 2x budget planned originally.

## Checks after the first GPU run (written before they start)
The first GPU run passed the success threshold (RESULTS.md). It looks too good, so on a second T4 job, r0.2_0 only:
1. Re-score the 96x3 village network inside cymetric's own model, on the held-out points and on 10,000 freshly sampled ones; also patch loss
   and smallest metric eigenvalue (det g can be right while g is not positive). Passes if both sigmas are at most 0.030 and the eigenvalue is positive.
2. Control: same 96x3 network and loss trained with Adam (600 s from scratch, 300 s from the village). If this also reaches 0.030, the gain comes from the
   network's built-in symmetry, not from Gauss-Newton. One learning rate per arm, no tuning.

## Four villages (written before the run starts)
Question: does the village A result hold on B, C and D, and with another random start? Same 96x3 network and Gauss-Newton settings, nothing retuned.
Per village: a base network (450 s), then r0.2_0, r0.2_1 and r0.8_0, each from the base network (240 s) and from scratch (480 s), with network seeds 0 and 1.
Village means here: trained on the village's centre shape, not on its 12 training shapes as in the README.
- **Holds** if the mean from-village sigma at eps 0.2 is at most 0.030 in every village. **Fails** in a village if it is above 0.036.
- From village vs scratch at eps 0.2: compare the 16 matched pairs (4 villages, 2 shapes, 2 seeds); "scratch does not catch up" is kept only if the village run is at least 10% lower on average.
- Every from-village seed 0 network is re-scored in cymetric on 10,000 fresh points; sigma must stay at most 0.030 at eps 0.2 and the metric positive.
Not covered: converged old-setup baselines for B, C and D, which exist only for village A.
