# Figure for RESULTS.md: python figure.py results/kaggle_curve.log
import sys, io, contextlib, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()): exec(open(__file__.replace('figure.py', 'analyse.py')).read())
INK, MUT, GR, C1, C2, C3 = '#191919', '#666666', '#e8e8e8', '#257de0', '#f47230', '#00b894'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUT, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.edgecolor': '#c3c2b7', 'axes.spines.top': False, 'axes.spines.right': False})
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1])); fig.patch.set_facecolor('#ffffff')
for x in (a, b): x.set_facecolor('#ffffff'); x.grid(axis='y', color=GR, lw=.8); x.set_axisbelow(True); x.tick_params(length=0)
p = F[('d', 'power law')]; x = np.linspace(.05, 1.42, 200); a.plot(x, 100*np.exp(p[0])*x**p[1], color=C1, lw=2); a.axhline(100, color=MUT, lw=1); a.text(.03, 102, 'same work as from scratch', color=MUT, fontsize=9)
far = [r for r in rows if r['far']]
a.scatter([r['d'] for r in P], [100*r['R'] for r in P], s=48, color=C1, edgecolor='#ffffff', lw=1.2, zorder=3, label='between two villages (36)'); a.scatter([r['d'] for r in far], [100*r['R'] for r in far], s=52, marker='s', color=C2, edgecolor='#ffffff', lw=1.2, zorder=3, label='from an unrelated third village (6)')
a.set(xlim=(0, 1.45), ylim=(0, 122), xlabel='Distance between start and target shape', ylabel='Training steps needed, % of scratch'); a.set_title('A closer start needs less work, almost in proportion', loc='left', fontsize=11, fontweight='bold'); a.legend(frameon=False, loc='lower right', fontsize=9)
for i, (q, n, c) in enumerate((('softest', 'best direction', C1), ('random0', 'random direction', C2), ('stiffest', 'worst direction', C3))):
    h = [100*D[(v, q)]['R'] for v in 'ABC']; X = np.arange(3) + (i-1)*.27; b.bar(X, h, .25, color=c, label=n); [b.text(u, k+.8, f'{k:.0f}', ha='center', color=INK, fontsize=9) for u, k in zip(X, h)]
b.set_xticks(range(3), ['Village A', 'Village B', 'Village C']); b.set(ylim=(0, 52), ylabel='Training steps needed, % of scratch'); b.set_title('Direction matters too (distance 0.29)', loc='left', fontsize=11, fontweight='bold'); b.legend(frameon=False, loc='upper left', fontsize=9, ncol=1)
fig.tight_layout(w_pad=3); fig.savefig('../figures/fig_transfer_curve.png', dpi=170)
