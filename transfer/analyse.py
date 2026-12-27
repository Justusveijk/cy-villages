# Numbers for transfer/PLAN.md Part 2 (and the training test of Part 1) from the Kaggle log: python analyse.py LOG [figure.png]
import re, sys, base64, zlib, itertools, numpy as np, geo, gn, gram
from scipy.optimize import curve_fit
L = open(sys.argv[1]).read(); RUN, DI = {}, {}; MX = 40
for t, s, sd, e, np_, c in re.findall(r'^RUN (.+?) start (\S+) seed (\d) .*? min-eig (\S+) non-positive (\d+) curve ([\d. ]+?) \(', L, re.M): RUN[(t, s, int(sd))] = (np.array(list(map(float, c.split()))), float(e), int(np_))
for t, s, d in re.findall(r'^DIST (.+) start (\S) distance (\S+)', L, re.M): DI[(t, s)] = float(d)
print(len(RUN), 'runs; non-positive points in', [k for k, r in RUN.items() if r[2]], 'smallest eigenvalue', min(r[1] for r in RUN.values()), '; errors in log:', L.count('### error'))
def steps(c, y):                                                                   # first crossing of y, interpolated in log sigma; None if never
    i = np.where(c <= y)[0]
    if not len(i): return None
    i = i[0]; return 0. if i == 0 else i-1 + np.log(c[i-1]/y)/np.log(c[i-1]/c[i])
W = {v: np.frombuffer(base64.b64decode(w), 'f4') for v, w in re.findall(r'^WEIGHTS (\S) (\S+)', L, re.M)}; C = {v: geo.recipe(s) for v, s in geo.SEED.items()}; sz = gn.sizes(96, 3)
Gm = {v: (lambda A: A.T@A/len(A))(gram.fields(w, sz, C[v], 8000, np.random.default_rng(11))) for v, w in W.items() if len(w) == 20545}
rows = []; noise = []
for (t, s, sd) in RUN:
    S = RUN.get((t, 'none', 0)); n = t.split()
    if n[0] == 'base' or S is None: continue
    y = 1.1*S[0][-1]; ts = steps(S[0], y)
    if s == 'none':
        if sd == 1: q = steps(RUN[(t, s, 1)][0], 1.1*RUN[(t, s, 1)][0][-1]); q0 = steps(RUN[(t, s, 1)][0], y); noise.append((t, ts, q, q0)); 
        continue
    q = steps(RUN[(t, s, sd)][0], y); cens = q is None; q = MX if cens else q
    if n[0] == 'pair': x = geo.between(C[n[1]], C[n[2]], float(n[3])); d = gram.real(geo.align(x, C[s]) - C[s]); ruler = float(np.sqrt(d@Gm[s]@d)) if s in Gm else np.nan
    else: ruler = np.nan
    rows.append(dict(t=t, s=s, kind=n[0], pair=tuple(sorted(n[1:3])), d=DI[(t, s)], ruler=ruler, R=max(q, .25)/ts, cens=cens, ts=ts, q=q, y=y, far=n[0] == 'pair' and s not in n[1:3], s2=RUN[(t, s, sd)][0][min(2, len(RUN[(t, s, sd)][0])-1)], S2=S[0][2]))
print('\nshape | start | distance | own ruler | level | steps scratch | steps start | R | never reached')
for r in sorted(rows, key=lambda r: (r['kind'], r['d'])): print(f"{r['t']:22s} {r['s']} {r['d']:.3f} {r['ruler']:.3f} {r['y']:.4f} {r['ts']:.1f} {r['q']:.1f} {r['R']:.3f} {'*' if r['cens'] else ''}{' third village' if r['far'] else ''}")
print('\nscratch repeats (steps seed 0, seed 1 to its own level, seed 1 to seed 0 level):', [(t, *(None if x is None else round(x, 1) for x in q)) for t, *q in noise]); a = [np.log(q[1]/q[0]) for _, *q in noise if q[1]]
if a: print(f'one-run scatter of log(scratch steps): {np.sqrt(np.mean(np.square(a))/2):.3f}')
print('\nPart 1 training test, steps to level at distance 0.3:'); D = {(r['t'].split()[1], r['t'].split()[2]): r for r in rows if r['kind'] == 'dir'}
for v in 'ABC': print(v, {q: round(D[(v, q)]['q'], 1) for q in ('softest', 'random0', 'stiffest') if (v, q) in D}, 'R', {q: round(D[(v, q)]['R'], 3) for q in ('softest', 'random0', 'stiffest') if (v, q) in D})
P = [r for r in rows if r['kind'] == 'pair' and not r['far']]; F = {}
M = {'constant': (lambda d, a: a + 0*d, [-1.]), 'power law': (lambda d, a, p: a + p*np.log(d), [-.5, .7]), 'saturating': (lambda d, a, b: a + np.log(-np.expm1(-d*np.exp(-b))), [0., -1.])}
def cv(d, y, g, m):
    f, p0 = M[m]; e = np.zeros(len(y))
    for k in set(g): i = np.array([q == k for q in g]); e[i] = y[i] - f(d[i], *curve_fit(f, d[~i], y[~i], p0, maxfev=20000)[0])
    return np.sqrt((e**2).mean())
y = np.log([r['R'] for r in P]); g = [r['pair'] for r in P]
for nm in ('d', 'ruler'):
    d = np.array([r[nm] for r in P]); 
    if not np.isfinite(d).all(): continue
    s = {m: cv(d, y, g, m) for m in M}; print(f'\nfits against {nm} ({len(P)} transfers, {sum(r["cens"] for r in P)} never reached): left-out RMS in log R', {m: round(v, 3) for m, v in s.items()})
    for m in ('power law', 'saturating'):
        p, V = curve_fit(M[m][0], d, y, M[m][1], maxfev=20000); print(f'  {m}: parameters', np.round(p, 3), '+-', np.round(np.sqrt(np.diag(V)), 3), f'left-out variance explained {1-(s[m]/s["constant"])**2:.2f}')
        if m == 'saturating': print(f'    R = {np.exp(p[0]):.3f} (1 - exp(-d/{np.exp(p[1]):.3f}))')
        F[(nm, m)] = p
    if nm == 'd':
        b = min(('power law', 'saturating'), key=s.get); r = np.random.default_rng(0); h = lambda x: np.sum((y - M[b][0](x, *curve_fit(M[b][0], x, y, M[b][1], maxfev=20000)[0]))**2); h0 = h(d); z = []
        for _ in range(1000):
            try: z.append(h(r.permutation(d)))
            except RuntimeError: z.append(np.var(y)*len(y))
        print(f'  best {b}; shuffled distances fit as well in {sum(q <= h0 for q in z)} of 1000')
        e = np.array([0, .2, .5, .8, 1.1, 2]); I = [(d >= u) & (d < v) for u, v in zip(e, e[1:])]; I = [i for i in I if i.any()]; m = [y[i].mean() for i in I]; x = [np.log(d[i]).mean() for i in I]; print('  distance bins', np.round(np.exp(x), 2), 'mean R', np.round(np.exp(m), 3), 'log slopes', np.round(np.diff(m)/np.diff(x), 2))
print('\nthird-village null (R near, R third):', [(r['t'], round(next(q['R'] for q in P if q['t'] == r['t'] and q['d'] < .3), 3), round(r['R'], 3)) for r in rows if r['far']])
