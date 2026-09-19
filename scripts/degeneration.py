# DEGENERATION CHECK: are the hard shapes the near-singular ones?
#   A bicubic is singular where p = 0 and all six partials dp/dz_j vanish at the same point
#   (Jacobian criterion; the Euler relation in each P^2 factor makes p = 0 automatic there).
#   Proxy for "distance to the discriminant locus": sample points on p = 0 with the same
#   line-intersection construction cymetric uses, normalise each P^2 factor to unit norm, and
#   look at the lower tail of |grad p|. A shape close to a singular one has points where the
#   gradient nearly vanishes.  SCORE = 1st percentile of |grad p| / median (dimensionless,
#   lower = more degenerate).
#   Baseline = the same score on N_BASELINE random bicubics with unused seeds, so a village
#   shape can be called unusual or not.
#   Then the score is scattered against every sigma already logged (radius, convergence, v5
#   held-outs) and, for each (village, eps) pair of shapes, we ask whether the more degenerate
#   one is the harder one.
#   numpy + matplotlib only: no cymetric, no GPU, no venv.  Run from Drive/cy_v4 (the folder
#   with the CSV logs).  moduli_data_*/ is optional: if a shape's dataset.npz is there, the
#   score is also computed on cymetric's own points (cross-check) and the point-weight tail
#   (max/mean, another near-singularity signal) is recorded.
#   Output: degeneration_log.csv, fig5_degeneration.png, and a printed summary.
#   --quick: fewer lines and baseline shapes (about 1 min on a laptop).
import os, re, sys, csv, zlib, itertools, time, numpy as np

QUICK      = ('--quick' in sys.argv)
N_LINES    = 500 if QUICK else 4000      # random lines per shape; each gives up to 6 points on p = 0
N_BASELINE = 10 if QUICK else 40         # random bicubics for the reference distribution
N_NEIGH, N_HELD, N_STRANGE, EPS_VILLAGE = 12, 3, 6, 0.05
RADII, N_PER = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8], 2
VILLAGES = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
LOG, FIG = 'degeneration_log.csv', 'fig5_degeneration.png'
SIGMA_NOISE = 0.002                      # Monte-Carlo noise on sigma (REPRODUCE.md); pairs closer than 2x this in sigma are ties too

def deg3(n): return [m for m in itertools.product(range(4), repeat=n) if sum(m) == 3]
M = np.array([a + b for a in deg3(3) for b in deg3(3)], dtype=np.int64)   # (100, 6), same order as the training scripts

# ---------- recipes: identical to moduli_net_v5.py / radius.py / convergence.py, so seeds reproduce the shapes exactly
def recipe(seed, base=None, eps=0.0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=100) + 1j * rng.normal(size=100); c /= np.linalg.norm(c)
    if base is not None: c = base + eps * c; c /= np.linalg.norm(c)
    return c

def recipe_dist(c, base):
    return min(np.linalg.norm(c * np.exp(1j * t) - base) for t in np.linspace(0, 2 * np.pi, 64, endpoint=False))

# ---------- polynomial and gradient on factor-normalised points
def normalise(z):
    z = z.copy()
    z[:, :3] /= np.linalg.norm(z[:, :3], axis=1, keepdims=True)
    z[:, 3:] /= np.linalg.norm(z[:, 3:], axis=1, keepdims=True)
    return z

def poly_and_grad(c, z, chunk=4000):
    """p(z) and |grad p(z)| for z of shape (n, 6) complex."""
    ps, gs = [], []
    for s in range(0, len(z), chunk):
        zz = z[s:s + chunk]
        Zp = np.stack([np.ones_like(zz), zz, zz ** 2, zz ** 3], 0)               # (4, n, 6)
        F = np.stack([Zp[M[:, j], :, j] for j in range(6)], 0)                   # (6, 100, n): factor j of each monomial
        ps.append(c @ F.prod(0))
        grad = np.empty((6, len(zz)), complex)
        for j in range(6):
            Dj = M[:, j][:, None] * Zp[np.maximum(M[:, j] - 1, 0), :, j]         # d/dz_j of factor j
            others = np.prod(np.delete(F, j, 0), 0)
            grad[j] = c @ (Dj * others)
        gs.append(np.linalg.norm(grad, axis=0))
    return np.concatenate(ps), np.concatenate(gs)

def sample_points(c, n_lines, seed):
    """Points on p = 0: intersect random lines a + t b in C^6 with the hypersurface (degree-6 polynomial in t)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n_lines, 6)) + 1j * rng.normal(size=(n_lines, 6))
    b = rng.normal(size=(n_lines, 6)) + 1j * rng.normal(size=(n_lines, 6))
    t = np.exp(2j * np.pi * np.arange(7) / 7)                                     # 7 nodes for a degree-6 polynomial
    vals = np.stack([poly_and_grad(c, a + tk * b)[0] for tk in t], 1)            # (n_lines, 7)
    coef = np.linalg.solve(np.vander(t, 7, increasing=True), vals.T).T           # p(a + t b) = sum_k coef[k] t^k
    pts = [a[k][None, :] + np.roots(coef[k, ::-1])[:, None] * b[k][None, :] for k in range(n_lines)]
    z = normalise(np.concatenate(pts))
    p, _ = poly_and_grad(c, z)
    return z[np.abs(p) < 1e-7]                                                    # drop numerically bad roots

def grad_score(c, z):
    _, g = poly_and_grad(c, z)
    med = np.median(g)
    return dict(g_min_over_med=g.min() / med, g_p01_over_med=np.percentile(g, 1) / med,
                g_p10_over_med=np.percentile(g, 10) / med, g_p01=np.percentile(g, 1), g_med=med, n_pts=len(z))

def cached_stats(c, path):
    """Optional cross-check on cymetric's own sampled points + its point-weight tail."""
    f = os.path.join(path, 'dataset.npz')
    if not os.path.exists(f): return dict(cy_g_p01_over_med=np.nan, w_max_over_mean=np.nan, w_logstd=np.nan)
    d = np.load(f); X = d['X_train']; z = normalise(X[:, :6] + 1j * X[:, 6:])
    _, g = poly_and_grad(c, z); w = d['y_train'][:, 0]
    return dict(cy_g_p01_over_med=np.percentile(g, 1) / np.median(g), w_max_over_mean=w.max() / w.mean(), w_logstd=np.std(np.log(w)))

# ---------- shapes: everything the experiments used, plus the baseline
def all_shapes():
    bases = {tag: recipe(g) for tag, g in VILLAGES.items()}
    S = []
    for tag, g in VILLAGES.items():
        base = bases[tag]
        S.append(dict(shape=f'base_{tag}', kind='base', village=tag, eps=0.0, c=base, data=None))
        S += [dict(shape=f'{tag}_{i}', kind='train', village=tag, eps=EPS_VILLAGE, c=recipe(100 + 50 * g + i, base, EPS_VILLAGE),
                   data=f'moduli_data_v4/{tag}_{i}') for i in range(N_NEIGH)]
        S += [dict(shape=f'held{tag}_{i}', kind='held', village=tag, eps=EPS_VILLAGE, c=recipe(200 + 50 * g + i, base, EPS_VILLAGE),
                   data=f'moduli_data_v4/held{tag}_{i}') for i in range(N_HELD)]
        for eps in RADII:
            S += [dict(shape=f'r{eps}_{i}', kind='radius', village=tag, eps=eps, c=recipe(500 + 10 * g + i, base, eps),
                       data=f'moduli_data_radius{tag}/r{eps}_{i}') for i in range(N_PER)]
    S += [dict(shape=f'strange_{i}', kind='stranger', village='', eps=np.nan, c=recipe(300 + i), data=f'moduli_data_v4/strange_{i}') for i in range(N_STRANGE)]
    S += [dict(shape=f'baseline_{i}', kind='baseline', village='', eps=np.nan, c=recipe(1000 + i), data=None) for i in range(N_BASELINE)]
    for s in S:
        s['recipe_dist'] = recipe_dist(s['c'], bases[s['village']]) if s['village'] else min(recipe_dist(s['c'], b) for b in bases.values())
    return S

# ---------- sigmas already logged
def read_csv(f): return list(csv.DictReader(open(f))) if os.path.exists(f) else []
def best(row): return min(float(v) for k, v in row.items() if re.fullmatch(r'ep\d+', k) and v not in ('', None))

def logged_sigmas():
    sig = {}   # (village, shape) -> dict
    def put(v, s, **kw): sig.setdefault((v, s), {}).update({k: x for k, x in kw.items() if x is not None})
    for tag in VILLAGES:
        for r in read_csv(f'radius{tag}_log.csv'):
            if r['mode'] == 'warm': put(tag, r['shape'], zeroshot=float(r['ep0']), warm10=best(r))
            if r['mode'] == 'scratch': put(tag, r['shape'], scratch10=best(r))
        for r in read_csv(f'radius{tag}_log_long.csv'):
            put(tag, r['shape'], **{('warm50' if r['mode'] == 'warm' else 'scratch50'): best(r)})
        conv = {}
        for r in read_csv(f'convergence{tag}_log.csv'):
            k = (r['shape'], r['mode']); conv[k] = min(conv.get(k, np.inf), float(r['sigma']))
        for (s, mode), v in conv.items():
            if mode in ('scratch', 'warm'): put(tag, s, **{mode + '_conv': v})
    for r in read_csv('moduli_v5_log.csv'):
        v = r['shape'].replace('held', '')[0] if r['shape'].startswith('held') else ''
        if r['mode'].startswith('spec-'): put(v, r['shape'], zeroshot=float(r['ep0']), warm10=best(r))
        if r['mode'] == 'scratch': put(v, r['shape'], scratch10=best(r))
    return sig

def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4: return np.nan
    rx, ry = x[ok].argsort().argsort(), y[ok].argsort().argsort()
    return np.corrcoef(rx, ry)[0, 1]

def main():
    t0 = time.time()
    S, sig = all_shapes(), logged_sigmas()
    print(f"{len(S)} shapes ({N_BASELINE} baseline), {N_LINES} lines each; sigmas found for {len(sig)} shapes", flush=True)
    cA = recipe(0)   # sampling noise of the score: base A rescored with independent point sets
    NOISE = float(np.std([grad_score(cA, sample_points(cA, N_LINES, seed=90000 + k))['g_p01_over_med'] for k in range(4)]))
    print(f"score sampling noise (std over 4 independent point sets of base A): {NOISE:.4f}", flush=True)
    cols = ['shape', 'kind', 'village', 'eps', 'recipe_dist', 'n_pts', 'g_min_over_med', 'g_p01_over_med', 'g_p10_over_med', 'g_p01', 'g_med',
            'cy_g_p01_over_med', 'w_max_over_mean', 'w_logstd', 'zeroshot', 'warm10', 'scratch10', 'warm50', 'scratch50', 'warm_conv', 'scratch_conv']
    rows = []
    for k, s in enumerate(S, 1):
        z = sample_points(s['c'], N_LINES, seed=zlib.crc32(s['shape'].encode()))   # deterministic per shape
        r = dict(shape=s['shape'], kind=s['kind'], village=s['village'], eps=s['eps'], recipe_dist=s['recipe_dist'])
        r.update(grad_score(s['c'], z)); r.update(cached_stats(s['c'], s['data']) if s['data'] else cached_stats(s['c'], '/nonexistent'))
        r.update(sig.get((s['village'], s['shape']), {}))
        rows.append(r)
        if k % 20 == 0 or k == len(S): print(f"   {k}/{len(S)} scored ({time.time() - t0:.0f}s)", flush=True)
    with open(LOG, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({c: r.get(c, '') for c in cols})

    # ---------- summary
    score = lambda r: r['g_p01_over_med']
    base_scores = np.array([score(r) for r in rows if r['kind'] == 'baseline'])
    lo, med, hi = np.percentile(base_scores, [5, 50, 95])
    print(f"\nBASELINE ({len(base_scores)} random bicubics): score median {med:.3f}, 5th pct {lo:.3f}, 95th pct {hi:.3f}  (score = p01|grad p| / median|grad p|)")
    pct = lambda r: 100 * np.mean(base_scores < score(r))
    print("\nShapes in the lowest 5% of the baseline (near-degenerate by this proxy):")
    flagged = [r for r in rows if r['kind'] != 'baseline' and score(r) < lo]
    for r in flagged: print(f"   {r['village']:1s} {r['shape']:12s} kind={r['kind']:8s} eps={r['eps']!s:5s} score={score(r):.3f} (baseline pct {pct(r):.0f})")
    if not flagged: print("   none")
    cy = [(r['g_p01_over_med'], r['cy_g_p01_over_med']) for r in rows if np.isfinite(r.get('cy_g_p01_over_med', np.nan))]
    if cy: print(f"\nCross-check on cymetric's own points ({len(cy)} shapes with a cached dataset): Spearman(score here, score on cymetric points) = {spearman(*zip(*cy)):.2f}")

    gmin_b = [r['g_min_over_med'] for r in rows if r['kind'] == 'baseline']; gmin_e = [r['g_min_over_med'] for r in rows if r['kind'] not in ('baseline',)]
    print(f"\nSanity on the very lowest point (min|grad p| / median): baseline {min(gmin_b):.3f}-{max(gmin_b):.3f}, experiment shapes {min(gmin_e):.3f}-{max(gmin_e):.3f}."
          f"  A near-singular shape would show a value orders of magnitude below these.")
    print("\nPER VILLAGE: the score is mostly a property of the village (shapes cluster around their base), so compare villages:")
    print(f"   {'v':1s} {'base':>6s} {'train mean±std':>16s} {'held-out zero-shot':>18s} {'held-out warm10':>16s} {'held-out scratch10':>18s}")
    for tag in VILLAGES:
        tr = [score(r) for r in rows if r['village'] == tag and r['kind'] == 'train']; hd = [r for r in rows if r['village'] == tag and r['kind'] == 'held']
        b = [score(r) for r in rows if r['shape'] == f'base_{tag}'][0]
        m = lambda k: np.nanmean([r.get(k, np.nan) for r in hd]) if hd else np.nan
        print(f"   {tag:1s} {b:6.3f} {np.mean(tr):8.3f} ± {np.std(tr):5.3f} {m('zeroshot'):18.3f} {m('warm10'):16.3f} {m('scratch10'):18.3f}")
    print("\nRADIUS / CONVERGENCE SHAPES (score, baseline percentile, sigmas):")
    print(f"   {'v':1s} {'shape':10s} {'eps':>5s} {'dist':>6s} {'score':>6s} {'pct':>4s} | {'zero-shot':>9s} {'warm10':>7s} {'scr10':>7s} {'warm_c':>7s} {'scr_c':>7s} {'w_max/mean':>10s}")
    fmt = lambda v: f"{v:7.3f}" if isinstance(v, float) and np.isfinite(v) else f"{'-':>7s}"
    for r in sorted([r for r in rows if r['kind'] == 'radius'], key=lambda r: (r['village'], r['eps'], r['shape'])):
        print(f"   {r['village']:1s} {r['shape']:10s} {r['eps']:5.2f} {r['recipe_dist']:6.3f} {score(r):6.3f} {pct(r):4.0f} | {fmt(r.get('zeroshot', np.nan)):>9s} {fmt(r.get('warm10', np.nan))} "
              f"{fmt(r.get('scratch10', np.nan))} {fmt(r.get('warm_conv', np.nan))} {fmt(r.get('scratch_conv', np.nan))} {fmt(r.get('w_max_over_mean', np.nan)):>10s}")

    print(f"\nPAIR TEST: within each (village, eps) pair, is the more degenerate shape (lower score) the harder one (higher sigma)?")
    print(f"   Only pairs whose scores differ by more than 2 x sampling noise (= {2 * NOISE:.4f}) AND whose sigmas differ by more than {2 * SIGMA_NOISE} are decided; the rest are ties.")
    for key in ['zeroshot', 'warm10', 'scratch10', 'warm_conv', 'scratch_conv']:
        yes, n, ties = 0, 0, 0
        for tag in VILLAGES:
            for eps in RADII:
                pair = [r for r in rows if r['kind'] == 'radius' and r['village'] == tag and r['eps'] == eps and np.isfinite(r.get(key, np.nan))]
                if len(pair) != 2: continue
                if abs(score(pair[0]) - score(pair[1])) < 2 * NOISE or abs(pair[0][key] - pair[1][key]) < 2 * SIGMA_NOISE: ties += 1; continue
                n += 1; worse, more_deg = max(pair, key=lambda r: r[key]), min(pair, key=score)
                yes += (worse is more_deg)
        if n + ties: print(f"   {key:12s}: {yes}/{n} decided pairs go the degeneration way (chance = {n / 2:.1f}); {ties} pairs tied within noise")

    print("\nRANK CORRELATIONS over radius shapes (positive = degenerate shapes are harder, since lower score = more degenerate we report -Spearman):")
    rad = [r for r in rows if r['kind'] == 'radius']
    for key in ['zeroshot', 'warm10', 'scratch10']:
        y = np.array([np.log(r.get(key, np.nan)) for r in rad]); x = np.array([score(r) for r in rad]); e = np.array([r['eps'] for r in rad])
        resid = y.copy()
        for eps in RADII:
            m = (e == eps) & np.isfinite(y)
            if m.sum() > 1: resid[m] = y[m] - y[m].mean()
        print(f"   {key:10s}: -Spearman(score, log sigma) = {-spearman(x, y):+.2f};  after removing the eps trend: {-spearman(x, resid):+.2f};  Spearman(eps, log sigma) = {spearman(e, y):+.2f}")

    # ---------- figure
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); sc = None
        kinds = ['baseline', 'base', 'train', 'held', 'stranger', 'radius']
        for i, kd in enumerate(kinds):
            xs = [score(r) for r in rows if r['kind'] == kd]
            ax[0].scatter(xs, np.full(len(xs), i) + np.random.default_rng(0).uniform(-.15, .15, len(xs)), s=14, alpha=.7)
        ax[0].axvspan(base_scores.min(), lo, color='red', alpha=.08, label='baseline lowest 5%')
        ax[0].errorbar([med], [-0.7], xerr=[[2 * NOISE], [2 * NOISE]], fmt='k|', capsize=3, label='±2× sampling noise'); ax[0].set_ylim(-1.1, len(kinds) - .5)
        ax[0].set_yticks(range(len(kinds))); ax[0].set_yticklabels(kinds)
        ax[0].set_xlabel('degeneracy score  p01|∇p| / median|∇p|   (lower = nearer the discriminant)'); ax[0].legend(fontsize=8, loc='lower right'); ax[0].set_title('Where the experiment shapes sit vs random bicubics')
        for j, (key, title) in enumerate([('zeroshot', 'zero-shot σ (specialist as-is)'), ('warm10', 'warm-start best σ (10 ep)')], 1):
            for tag, mk in zip(VILLAGES, 'osD^'):
                rr = [r for r in rad if r['village'] == tag and np.isfinite(r.get(key, np.nan))]
                if not rr: continue
                sc = ax[j].scatter([score(r) for r in rr], [r[key] for r in rr], c=[r['eps'] for r in rr], cmap='viridis', norm=matplotlib.colors.LogNorm(0.02, 0.8),
                                   marker=mk, s=40, edgecolor='k', linewidth=.4, label=f'village {tag}')
            hs = [r for r in rows if r['kind'] in ('held', 'stranger') and np.isfinite(r.get(key, np.nan))]
            if hs: ax[j].scatter([score(r) for r in hs], [r[key] for r in hs], marker='x', c='grey', s=30, label='held-out / strangers')
            ax[j].axvspan(base_scores.min(), lo, color='red', alpha=.08)
            ax[j].set_yscale('log'); ax[j].set_xlabel('degeneracy score (lower = nearer the discriminant)'); ax[j].set_ylabel('σ'); ax[j].set_title(title)
            if ax[j].get_legend_handles_labels()[0]: ax[j].legend(fontsize=8, loc='upper left')
        if sc is not None: cb = fig.colorbar(sc, ax=ax[2]); cb.set_label('ε')
        fig.suptitle('Degeneration check: is difficulty explained by nearness to singular shapes, or by ε?')
        fig.tight_layout(); fig.savefig(FIG, dpi=150); print(f"\nFigure: {FIG}")
    except Exception as ex:
        print("figure skipped:", ex)
    print(f"Log: {LOG}   ({time.time() - t0:.0f}s)")
    print("Read: (1) if every experiment shape sits inside the baseline band and min|grad p| never collapses, none of them is near the")
    print("      discriminant and degeneration cannot be what makes large-eps shapes hard - say so in the report, with the baseline band as evidence.")
    print("      (2) if the decided pairs and the eps-detrended correlation lean the degeneration way, it explains part of the within-eps")
    print("      scatter and the WP-distance step should mark those shapes. (3) Spearman(eps, log sigma) is the number to compare against.")

if __name__ == '__main__':
    main()
