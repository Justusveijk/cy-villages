# Plan: does the wrong volume constant cause the broken points? (26 Dec 2026)

Written after the results of PLAN2.md and before this run. Work by Claude (AI) for Justus van Eijk.

**Reason.** The equation det g = kappa |Omega|^2 has a solution for one value of kappa only, because the volume is fixed by topology. `kappa24.py` finds that the kappa all our (2,4) runs were trained with is 2.3 to 3.5% too low.
A network can then satisfy the equation almost everywhere only by hiding the missing volume in a few places. The idea: the broken points are that hiding place.

**Run** (CPU, 48x3 network, P r0.2_0, seed 0). The current recipe F again from the same start (`b48`), with the same points and 32 steps, but with kappa from `kappa24.py`. Nothing else changes. The earlier run with the old kappa had 70 non-positive points in 1.5 million.
**Score.** `scan24.py`, the same 1.5 million points (seed 77) for the old and the new network, each against the correct kappa.
**Verdict, fixed now.** *Supported*: at most a tenth of the old network's non-positive points. *Not supported*: more than half. Otherwise partial.
**Limits known in advance.** One shape, one seed, a small network. The starting network was trained with the old constant.
