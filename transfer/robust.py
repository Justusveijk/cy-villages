# Exploratory checks after the result (not in PLAN.md): does the curve depend on the chosen level, and does the village's own ruler explain the direction runs?
import sys, io, contextlib, numpy as np
sys.argv = ['analyse.py', sys.argv[1]]
with contextlib.redirect_stdout(io.StringIO()): exec(open(__file__.replace('robust', 'analyse')).read())
for f in (1.1, 1.3, 1.6, 2.5):
    d, y = [], []
    for r in P:
        S = RUN[(r['t'], 'none', 0)][0]; a, b = steps(RUN[(r['t'], r['s'], 0)][0], f*S[-1]), steps(S, f*S[-1])
        if a: d.append(r['d']); y.append(np.log(a/b))
    p, V = curve_fit(M['power law'][0], np.array(d), np.array(y), [-.5, .7]); print(f'level {f} x scratch final: {len(d)} transfers that start above the level, R = {np.exp(p[0]):.2f} d^{p[1]:.2f} (+- {V[1,1]**.5:.2f})')
g = {v: [r for r in P if r['pair'] != tuple(v)] for v in ('AB', 'AC', 'AD', 'BC', 'BD', 'CD')}
print('exponent without one pair:', {v: round(float(curve_fit(M['power law'][0], np.array([r['d'] for r in q]), np.log([r['R'] for r in q]), [-.5, .7])[0][1]), 2) for v, q in g.items()})
import re
cost = {(v, q): float(c)/.05 for v, q, c in re.findall(r'^([ABC]) (stiffest|softest|random0) eps 0.05: .*? linear (\S+)', L, re.M)}
for nm in ('d', 'ruler'):
    p = F[(nm, 'power law')]; e = {k: round(float(np.log(r['R']) - M['power law'][0](.29*(1 if nm == 'd' else cost[k]), *p)), 2) for k, r in D.items()}; print(f'direction runs, log(measured/predicted) from the {nm} curve: RMS {np.sqrt(np.mean(np.square(list(e.values())))):.2f}', e)
