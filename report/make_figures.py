# Draws the figures of report v1 from the logs. Usage, from the repo root: python report/make_figures.py
# report/data/ holds extracts of logs that live on other branches (see report/README.md).
import ast, re, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
BLUE, ORANGE, AQUA, INK, MUTED, GRID = '#257de0', '#f47230', '#00b894', '#191919', '#666666', '#e3e3e3'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6, 'axes.axisbelow': True,
    'lines.linewidth': 1.8, 'lines.markersize': 5.5, 'legend.frameon': False, 'legend.fontsize': 7.5, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'svg.fonttype': 'path'})
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
rd = lambda p: pd.read_csv(os.path.join(root, p))
def ticks(ax, x=None, y=None):
    for a, v in ((ax.xaxis, x), (ax.yaxis, y)):
        if v: a.set_major_locator(FixedLocator(v)); a.set_minor_locator(NullLocator()); a.set_major_formatter(FuncFormatter(lambda q, _: f'{q:g}'))
def save(f, name): f.savefig(os.path.join(here, 'figures', name + '.svg'), bbox_inches='tight', pad_inches=.03); plt.close(f)
E6 = [.02, .05, .1, .2, .4, .8]

# 1. transfer against distance, both families
f, (a, b) = plt.subplots(1, 2, figsize=(6.7, 2.75), sharey=True, constrained_layout=True)
R = pd.concat([rd(f'results/radius{v}_log.csv') for v in 'AD']); ep = [f'ep{i}' for i in range(1, 11)]; R['best'] = R[ep].min(axis=1)
W, S = R[R['mode'] == 'warm'], R[R['mode'] == 'scratch']; g = lambda d, c: d.groupby('eps')[c].mean()
a.plot(E6, g(S, 'best'), color=BLUE, ls='--', label='from scratch, 10 epochs'); a.plot(E6, g(W, 'ep0'), 'o-', color=AQUA, label='specialist, no training'); a.plot(E6, g(W, 'best'), 's-', color=ORANGE, label='village start, 10 epochs')
a.set_title('Bicubic, first setup (villages A, D)'); a.legend(loc='lower right')
Z = rd('report/data/family24_zeroshot.csv'); Z = Z[Z.eps > 0]
for v, m, c in (('P', 'o', AQUA), ('Q', 'D', 'white')): q = Z[(Z.village == v) & (Z.network == v)].groupby('eps').sigma.mean(); b.plot(q.index, q, m + '-', color=AQUA, mfc=c, mec=AQUA, label=f'own centre network, village {v}')
q = Z[Z.village != Z.network].groupby('eps').sigma.mean(); b.plot(q.index, q, '^--', color=MUTED, label="other village's centre network"); b.set_title('(2,4) family, new setup, no training'); b.legend(loc='lower right')
for x in (a, b): x.set_xscale('log'); x.set_yscale('log'); x.set_xlabel('distance ε from the village centre'); ticks(x, E6, [.01, .02, .05, .1, .2, .5]); x.set_ylim(.009, .62)
a.set_ylabel('σ'); save(f, 'fig1_distance')

# 2. first setup trained to convergence
C = rd('results/convergenceA_log.csv'); f, ax = plt.subplots(1, 2, figsize=(6.7, 2.4), sharey=True, constrained_layout=True)
for x, e in zip(ax, (.2, .8)):
    for mode, c, l in (('scratch', BLUE, 'from scratch'), ('warm', ORANGE, 'village start')):
        for i in (0, 1): d = C[(C.eps == e) & (C['shape'] == f'r{e}_{i}') & (C['mode'] == mode)]; x.plot(d.epoch, d.sigma, color=c, lw=1.3, ls=('-', '--')[i], label=f'{l}, shape {i + 1}')
    x.set_yscale('log'); x.set_ylim(.033, .6); ticks(x, None, [.04, .06, .1, .2, .5]); x.set_xlabel('epoch'); x.set_title(f'Distance ε = {e}')
ax[0].set_ylabel('σ on held-out points'); ax[1].legend(loc='upper right'); save(f, 'fig2_convergence')

# 3. final error, village start against scratch, new setup, near shapes
S = ast.literal_eval(re.search(r'SUMMARY (\{.*?\})', open(os.path.join(root, 'optimizer/results/kaggle_villages.log')).read()).group(1))
F = rd('report/data/family24_final.csv'); f, ax = plt.subplots(1, 2, figsize=(6.7, 2.5), gridspec_kw=dict(width_ratios=[2, 1]), sharey=True, constrained_layout=True)
def pair(x, k, v, s):
    j = np.linspace(-.24, .24, len(v))
    for d, p, q in zip(j, v, s): x.plot([k + d]*2, [p, q], color='#c4c4c4', lw=1, zorder=1)
    x.plot(k + j, s, 'o', color=BLUE, label='from scratch' if not k else None); x.plot(k + j, v, 's', color=ORANGE, label='village start' if not k else None)
for k, v in enumerate('ABCD'): K = [f'{v}_r0.2_{i}_%s_{d}' for i in (0, 1) for d in (0, 1)]; pair(ax[0], k, [S[q % 'village'] for q in K], [S[q % 'scratch'] for q in K])
for k, v in enumerate('PQ'): q = F[F.village == v].sort_values(['shape', 'seed']); pair(ax[1], k, list(q[q.arm == 'V'].sigma), list(q[q.arm == 'S'].sigma))
for x, n, t in ((ax[0], 'ABCD', 'Bicubic: 240 s against 480 s'), (ax[1], 'PQ', '(2,4): 750 s each')): x.set_xticks(range(len(n)), [f'village {v}' for v in n]); x.set_title(t); x.grid(axis='x', visible=False); x.set_ylim(0, .028); x.set_xlim(-.5, len(n) - .5)
ax[0].set_ylabel('final σ'); ax[0].legend(loc='lower left', ncol=2); save(f, 'fig3_final')

# 4. training curves on the second family
C = rd('report/data/family24_curves.csv'); f, ax = plt.subplots(1, 4, figsize=(6.7, 2.15), sharey=True, sharex=True, constrained_layout=True)
for x, (v, s) in zip(ax, [(v, s) for v in 'PQ' for s in ('r0.2_0', 'r0.2_1')]):
    for arm, c, st, l in (('S', BLUE, '-', 'from scratch'), ('X', AQUA, '--', "other village's centre"), ('V', ORANGE, '-', 'own village centre')):
        d = C[(C.village == v) & (C['shape'] == s) & (C.arm == arm) & (C.seed == 0)]; x.plot(d.seconds, d.heldout_sigma, color=c, ls=st, lw=1.5, label=l)
    x.set_yscale('log'); x.set_ylim(.011, .6); ticks(x, [0, 250, 500, 750], [.015, .03, .06, .1, .2, .5]); x.set_title(f'Village {v}, shape {int(s[-1]) + 1}'); x.set_xlabel('seconds')
ax[0].set_ylabel('σ on held-out points'); f.legend(*ax[0].get_legend_handles_labels(), loc='outside lower center', ncol=3); save(f, 'fig4_curves')

# 5. the classical control
K = rd('report/data/classical_bicubic.csv'); K['pen'] = K.zero_shot/K.own; f, (a, b) = plt.subplots(1, 2, figsize=(6.7, 2.7), constrained_layout=True)
n = g(W, 'ep0')/.045; a.plot(n.index, n, '^-', color=AQUA, label='networks, first setup (σ ≈ 0.045)')
for k, m, c, s in ((3, 's', ORANGE, .12), (2, 'o', BLUE, .19)): q = K[K.k == k].groupby('eps').pen.mean(); a.plot(q.index, q, m + '-', color=c, label=f'classical, k = {k} (σ ≈ {s})')
a.axhline(1, color=MUTED, lw=.8); a.set_xscale('log'); a.set_yscale('log'); ticks(a, E6, [1, 1.5, 2, 3, 5, 8]); a.set_xlabel('distance ε'); a.set_ylabel('reused σ / own σ'); a.set_title('Cost of reusing the centre metric'); a.legend(loc='upper left')
D = {'stiffest': ([1.278, 1.185], [1.205, 1.292]), 'random': ([1.090, 1.138], [1.177, 1.166]), 'softest': ([1.015, 1.035], [1.042, 1.042])}   # research-log 2026-12-18/test.txt and 2026-12-27/test_n120k.txt
for i, (l, m, c, o) in enumerate((('quintic, k = 3', 'o', BLUE, -.1), ('bicubic, k = 2', 's', ORANGE, .1))):
    for j, q in enumerate(D.values()): b.plot([j + o]*2, 100*(np.array(q[i]) - 1), m, color=c, label=l if not j else None)
b.set_xticks(range(3), D); b.set_xlim(-.5, 2.5); b.set_ylim(0, 33); b.grid(axis='x', visible=False); b.set_ylabel('extra error, %'); b.set_xlabel('direction of the move (distance 0.2, both signs)'); b.set_title('Villages are lopsided'); b.legend(loc='upper right'); save(f, 'fig5_classical')

# 6. work from a trained neighbour, bicubic, second setup
T = rd('report/data/transfer_curve.csv'); f, (a, b) = plt.subplots(1, 2, figsize=(6.7, 2.8), gridspec_kw=dict(width_ratios=[1.6, 1]), constrained_layout=True)
P, X = T[T.kind == 'pair'], T[T.kind == 'third']; p, q = np.polyfit(np.log(P.distance), np.log(P.ratio), 1); x = np.linspace(.03, 1.42, 200)
a.axhline(100, color=MUTED, lw=.8); a.text(.02, 102, 'same work as from scratch', color=MUTED, fontsize=7.5)
a.plot(x, 100*np.exp(q)*x**p, color=BLUE, lw=1.5, label=f'fit: {np.exp(q):.2f} d^{p:.2f}'); a.plot(P.distance, 100*P.ratio, 'o', color=BLUE, mec='white', mew=.6, label='between two villages (36)'); a.plot(X.distance, 100*X.ratio, 's', color=ORANGE, mec='white', mew=.6, label='from an unrelated third village (6)')
a.set_xlim(0, 1.45); a.set_ylim(0, 122); a.set_xlabel('distance d between start and target shape'); a.set_ylabel('steps needed, % of scratch'); a.set_title('Closer starts need less work'); a.legend(loc='lower right')
D = T[T.kind == 'dir']; k = ['softest', 'random0', 'stiffest']
for v, m, c, o in (('A', 'o', BLUE, -.12), ('B', 's', ORANGE, 0), ('C', '^', AQUA, .12)): b.plot(np.arange(3) + o, [100*D[(D.start == v) & D.target.str.contains(n)].ratio.iloc[0] for n in k], m, color=c, label=f'village {v}')
b.set_xticks(range(3), ['best', 'random', 'worst']); b.set_xlim(-.5, 2.5); b.set_ylim(0, 50); b.grid(axis='x', visible=False); b.set_xlabel('direction of the move (distance 0.29)'); b.set_title('Direction matters too'); b.legend(loc='upper left'); save(f, 'fig6_curve')
