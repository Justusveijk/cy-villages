# figures/fig_reach.png from the stored numbers.   python figure.py
import re, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); P = []; tag = None
for f in ('results/kaggle_reach.log', '../yukawa/results/kaggle_repair.log'):
    arm = 'S'
    for l in open(f'{H}/{f}'):
        if l.startswith('ARM'): arm = l.split()[1]
        if m := re.match(r'(?:MASS |\S*repair[SP]_)(c\d_[\d.]+?)(?:\.npz)?\s*$', l): tag = m[1]
        if arm == 'S' and (m := re.match(r'village_\d_0 .*sigma ([\d.]+).*\(([-+][\d.]+)% of exact\)', l)): P.append((tag, float(m[1]), abs(float(m[2]))))
print(P); V = open(f'{H}/results/verdicts.txt').read(); T = [.03, .05, .08, .12]; N = [float(m) for m in re.findall(r'^  S T .*pooled ([\d.]+)$', V, re.M)]
f, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2)); c = {'c0': '#2a78d6', 'c1': '#c2570c'}
for k, n in (('c0', 'village 0'), ('c1', 'village 1')): a.plot([p[1] for p in P if p[0][:2] == k], [p[2] for p in P if p[0][:2] == k], 'o', color=c[k], label=n, ms=7)
a.axhline(1, color='#666', lw=1, ls='--'); a.text(.16, 1.07, '1%', color='#666', ha='right'); a.set(xscale='log', yscale='log', xlabel='metric error of the reused network (sigma)', ylabel='error in the mass ratio m2/m1 (%)', title='Mass error when a network is reused untrained'); a.legend(frameon=False)
b.plot(T, N, 'o-', color='#2a78d6', ms=7); [b.annotate(f'10$^{{{n:.0f}}}$', (t, n), textcoords='offset points', xytext=(9, 4)) for t, n in zip(T, N)]
b.plot([.08], [3.4], 's', color='#666', ms=7); b.annotate('earlier estimate', (.08, 3.4), textcoords='offset points', xytext=(-10, -4), ha='right', color='#666'); b.set(xscale='log', ylim=(0, 25), xlabel='allowed metric error (sigma)', ylabel='villages needed (powers of ten)', title='Smallest number of villages for the whole family')
for x, t in ((a, [.02, .05, .1]), (b, T)): x.set_xticks(t, [str(v) for v in t]); x.minorticks_off(); x.spines[['top', 'right']].set_visible(False)
a.set_yticks([.5, 1, 2, 5, 10, 25], ['0.5', '1', '2', '5', '10', '25']); f.tight_layout(); f.savefig(f'{H}/../figures/fig_reach.png', dpi=170)
