# Parts 1 and 2 of PLAN.md for one centre.   ARM=S|N python scan.py BASE OUTDIR
import sys, os, time, json, numpy as np, jax, jax.numpy as jnp, shapes, geo, gn
from scipy.optimize import nnls
from concurrent.futures import ThreadPoolExecutor
SM = os.environ.get('SMOKE'); ARM = os.environ.get('ARM', 'S'); W, D = (8, 2) if SM else (96, 3); ND, N2, NU, NP, NB, NG = (24, 24, 6, 1000, 2000, 1000) if SM else (300, 400, 200, 4000, 20000, 20000)
ANG = np.array([.03, .06, .1, .15, .21, .3, .42, .6, .9, 1.4]); E1 = (.025, .05, .1, .2, .4, .8); H = .01; TH = (.18, .2, .22, .25) if SM else (.03, .05, .08, .12); t0 = time.time()
gn.CP = np.zeros((10, 10), 'c8') if ARM == 'S' else None; SZ = gn.sizes(W, D)
def _r(t, C, s, B):                                                                # det g / |Omega|^2 (up to a constant) and the smallest eigenvalue, for any shape's polynomial C
    if ARM == 'S': gn.CP, gn.S0 = C, s
    p = gn.unflat(t, SZ); f = lambda z: (lambda g: (gn.det3(g)/z[3], jnp.linalg.eigvalsh(g)[0]))(gn.metric(p, *z[:3])); return jax.lax.map(f, B, batch_size=1000)
ratio = jax.jit(_r); K = ('X', 'pb', 'fs', 'om')
def prep(c, n, seed, z=None):
    rng = np.random.default_rng(seed); z = geo.lines(c, n//3 + 3, rng)[:n] if z is None else z; P = geo.arrays(z, c); w = P['om'].astype('f8')/np.linalg.det(P['fs'].astype('c16')).real
    return np.asarray(c.reshape(10, 10), 'c8'), np.float32(np.median(geo.size2(z, c))), tuple(P[k] for k in K), w/w.sum()
def score(t, q): r, e = [np.asarray(x, 'f8') for x in ratio(jnp.asarray(t), *q[:3])]; w = q[3]; return float(w@abs(r/(w@r) - 1)), int((e <= 0).sum())
def many(cs, ts, n, seed):                                                         # sigma and number of bad points, (shapes, networks)
    with ThreadPoolExecutor(4) as ex: return np.array([[score(t, q) for t in ts] for q in ex.map(lambda a: prep(a[1], n, seed + a[0]), enumerate(cs))]).transpose(2, 0, 1)
def cross(x, y, T, own):                                                           # first x where y passes T, linear in log-log; between 0 and x[0] errors add in quadrature; 0 if the centre itself misses T, inf if never reached
    if own >= T: return 0.
    if y[0] >= T: return x[0]*((T**2 - own**2)/(y[0]**2 - own**2))**.5
    for i in range(len(x)-1):
        if y[i+1] >= T: return x[i]*(x[i+1]/x[i])**(np.log(T/y[i])/np.log(y[i+1]/y[i]))
    return np.inf
def gram(t, c, M):                                                                 # G_ij = mean L_i L_j: first-order change of the network's log-ratio when the shape moves along basis move i
    z = geo.lines(c, NG//3 + 3, np.random.default_rng(77))[:NG]; el = geo.pullback(z, c)[2]; i = np.arange(NG); L = []; w = prep(c, NG, 0, z)[3]
    for k in range(22):
        o = []
        for s in (1, -1):
            c1 = c + s*H*shapes.move(M, np.eye(22)[k]); y = z.copy()
            for _ in range(6): g = geo.grads(y, c1); y[i, el] -= ((g[:, :3]*y[:, :3]).sum(1)/3)/g[i, el]     # Newton on the eliminated coordinate (Euler: p = x.dp/dx / 3)
            o.append(np.log(np.maximum(np.asarray(ratio(jnp.asarray(t), *prep(c1, NG, 0, y)[:3])[0], 'f8'), 1e-300)))
        d = (o[0] - o[1])/2/H; d -= w@d; q = np.quantile(abs(d), .999); L.append(np.clip(np.nan_to_num(d), -q, q))
    L = np.array(L); return (L*w)@L.T
def acg(G, n, rng):                                                                # directions u from the ellipsoid u G u = 1, and weights uniform/proposal
    lam, U = np.linalg.eigh(G); u = (rng.normal(size=(n, 22))/np.sqrt(lam))@U.T; u /= np.linalg.norm(u, axis=1)[:, None]; return u, np.exp(-.5*np.log(lam).sum() + 11*np.log(np.einsum('ni,ij,nj->n', u, G, u)))
vol = lambda r: np.sin(np.minimum(r, np.pi/2))**22
def refine(G, u, r):                                                               # better proposal from measured reaches: same axes, costs refitted to 1/r^2 = sum a_k (u.e_k)^2
    lam, U = np.linalg.eigh(G); k = np.isfinite(r) & (r > 0)
    if k.sum() < (5 if SM else 50): return G
    X = (u[k]@U)**2; y = r[k]**-2.; a, _ = nnls(X/y[:, None], np.ones(k.sum())); return (U*np.maximum(a, .05*lam*np.median(y/(X@lam))))@U.T
def selftest():                                                                    # check 1: a made-up village with known axes and a deliberately wrong first guess; exact p = product of the half-axes
    rng = np.random.default_rng(1); r = np.geomspace(.05, .6, 22); Q = np.linalg.qr(rng.normal(size=(22, 22)))[0]; A = (Q/r**2)@Q.T; exact = np.exp(np.log(r).sum()); G = A + .3*np.diag(np.diag(A)); f = lambda u: np.einsum('ni,ij,nj->n', u, A, u)**-.5
    u, w = acg(G, 300, rng); G = refine(G, u, f(u)); u, w = acg(G, 400, rng); v = w*f(u)**22; return float(v.mean()/exact), float(v.sum()**2/(v**2).sum())
if __name__ == '__main__':
    b, out = sys.argv[1:3]; say = lambda *a: print(f'{ARM} {b}', *a, f'({time.time()-t0:.0f}s)', flush=True); c, M = shapes.centre(b); N = np.load(f'{out}/{ARM}_{b}.npz'); nets = {}
    for s in (0, 1):
        cur = N[f'curve{s}']; nets[f'{s}_sharp'] = N[f'w{s}'][-1]
        for lv in (.08, .05):
            i = np.nonzero(cur <= lv)[0]
            if len(i) and i[0] > 0: nets[f'{s}_{lv}'] = N[f'w{s}'][i[0]-1]
    if SM: nets |= {f'{s}_{lv}': N[f'w{s}'][-1] for s in (0, 1) for lv in (.08, .05)}
    names = sorted(nets); ts = [nets[k] for k in names]; R = dict(arm=ARM, base=b, names=names); st = selftest(); R['selftest'] = st; say(f'SELFTEST p/exact {st[0]:.3f} effective sample {st[1]:.0f}')
    s, bad = many([c]*3, ts, NB, 100); own = s.mean(0); R['own'] = own.tolist(); say('OWN', dict(zip(names, np.round(own, 4))), 'spread', np.round(s.std(0)/own, 3), 'nonpositive', bad.sum(0))
    ph, _ = many([c*np.exp(1j)]*3, ts, NB, 100); say('PHASE largest change', f'{abs(ph/s - 1).max():.4f}'); R['phase'] = float(abs(ph/s - 1).max())
    o = [q for q in ('n0', 'n1', 'c0', 'c1') if q != b]; x, _ = many([shapes.centre(q)[0] for q in o], ts, NB, 200); say('UNRELATED', o, np.round(x[:, names.index('0_sharp')], 3)); R['unrelated'] = x.tolist()
    if b[0] == 'n':                                                                # Part 1: night's classical axes, both signs
        ax = [(k, sg, e) for k in (0, 2, 8, 14, 21) for sg in (1, -1) for e in E1]; s, bad = many([shapes.step(c, sg*shapes.move(M, shapes.night_axis(b, k)), e) for k, sg, e in ax], ts, NB, 1000); s = s.reshape(5, 2, len(E1), -1); R['axes'] = s.tolist()
        for j, n in enumerate(names):
            for a, k in enumerate((0, 2, 8, 14, 21)): say(f'AXIS {n} own {own[j]:.4f} axis {k}', 'sigma', np.round(s[a, :, :, j].mean(0), 4), 'reach(1.5)', round(float(cross(E1, s[a, :, :, j].mean(0), 1.5*own[j], own[j])), 4), f'nonpositive {int(bad.reshape(5, 2, len(E1), -1)[a, ..., j].sum())}')
    sh = [names.index(f'{q}_sharp') for q in (0, 1)]; ts = [nets[names[j]] for j in sh]; G = gram(ts[0], c, M); lam, U = np.linalg.eigh(G); lam, U = lam[::-1], U[:, ::-1]; R['G'] = G.tolist(); say('GRAM cost per unit', np.round(np.sqrt(lam), 3), f'dimension {lam.sum()**2/(lam**2).sum():.1f} of 22')
    ex = np.array([.05, .1, .2, .4, .8, 1.6]); s, _ = many([shapes.step(c, sg*shapes.move(M, U[:, k]), e) for k in range(22) for sg in (1, -1) for e in ex], ts, NP, 5000); s = s.reshape(22, 2, len(ex), 2).mean((1, 3)); R['own_axes'] = s.tolist(); R['own_axes_U'] = U.tolist()
    for T in TH: r = np.array([cross(ex, y, T, own[sh].mean()) for y in s]); f = np.maximum(1, 1.4/2/np.maximum(r, 1e-9)); say(f'BOX T {T} radii', np.round(r, 3), f'count 10^{np.log10(f).sum():.1f}')
    for kind, n in (('PILOT', ND), ('ACG', N2), ('UNIFORM', NU)):
        rng = np.random.default_rng(dict(PILOT=9, ACG=10, UNIFORM=11)[kind]); u, w = acg(G, n, rng) if kind != 'UNIFORM' else (lambda v: (v/np.linalg.norm(v, axis=1)[:, None], np.ones(n)))(rng.normal(size=(n, 22)))
        s, bad = many([shapes.step(c, shapes.move(M, v), np.tan(a)) for v in u for a in ANG], ts, NP, 100000); s = s.reshape(n, len(ANG), 2); bad = bad.reshape(n, len(ANG), 2); R[kind] = dict(u=u.tolist(), w=w.tolist(), sigma=s.tolist(), bad=bad.tolist())
        if kind == 'PILOT': G = refine(G, u, np.array([cross(ANG, y, TH[2], own[sh].mean()) for y in s.mean(2)]))
        for T in TH:
            for q in (0, 1):
                r = np.array([cross(ANG, y, T, own[sh[q]]) for y in s[..., q]]); v = w*vol(r); p = v.mean() + 1e-300; ess = v.sum()**2/((v**2).sum() + 1e-300); inside = s[..., q] <= T
                say(f'{kind} T {T} seed {q}: covered share 10^{np.log10(p):.2f} +- {v.std(ddof=1)/n**.5/p:.2f} (relative), villages 10^{-np.log10(p):.2f}, effective sample {ess:.0f}, median angle {np.median(r):.3f}, nonpositive points inside {int(bad[..., q][inside].sum())}, never reached {int(np.isinf(r).sum())}')
                say(f'{kind} T {T} seed {q}: share of directions inside at each angle', *[f'{(w*(r > a)).sum()/w.sum():.3f}+-{(w**2*((r > a) - (w*(r > a)).sum()/w.sum())**2).sum()**.5/w.sum():.3f}' for a in ANG])
        json.dump(R, open(f'{out}/scan_{ARM}_{b}.json', 'w'))
    say('done')
