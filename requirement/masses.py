# Masses for one metric: python masses.py <shape> <metric degree, 0 = Fubini-Study, or results/net_*.npz, results/rich_*.npz> <points> <seed> <beta degree> <form degree>
# Solves the bundle metrics and forms on one sample, evaluates on a second one. Prints one JSON line.
import sys, json, time, numpy as np, tq, solve as s
sh, src, N, seed, Db, Df = int(sys.argv[1]), sys.argv[2], *map(int, sys.argv[3:7]); C = tq.poly_generic() if sh == 1 else tq.poly_sym(); t0 = time.time()
A, B = tq.Points(C, N, 2*seed+100), tq.Points(C, N, 2*seed+101); F = s.Forms(C)
if src == '0': HA, HB = np.zeros((A.N, 4, 4), complex), np.zeros((B.N, 4, 4), complex)
elif src.isdigit(): S = s.Scalars(int(src), sh == 2); q = np.load(f'results/metric_{sh}_{src}.npz')['q']; HA, HB = s.hess(S, q, A), s.hess(S, q, B); del S
elif 'rich' in src: import rich; HA, HB = rich.hess(src, A), rich.hess(src, B)
else: import nets; HA, HB = nets.hess(src, A), nets.hess(src, B)
out = dict(shape=sh, metric=src, N=N, seed=seed, Db=Db, Df=Df, **{k: float(v) for k, v in s.sigma(B, HB).items()})
if Db: Sb = s.Scalars(Db); bc, _ = s.bundle(Sb, A, HA); bA, bB = s.betas(Sb, bc, A), s.betas(Sb, bc, B)
else: bA, bB = np.zeros((A.N, 3)), np.zeros((B.N, 3))
Se = [s.Sections(k, Df) if Df >= 0 else None for k in (s.L2, s.L5, s.LH)]; HC = [(-1, -1), (-1, 1), (1, -1)]
def solve(i, ref, ch):
    co = s.harmonic(Se[i], ref, ch, A, HA, bA[:, i]) if Df >= 0 else None; nu = s.total(Se[i], ref, ch, co, B)
    return nu, {m: s.norm(B, HB, bB[:, i], nu, m).real for m in ('det', 'om')}
n2 = {c: solve(0, F.L2, c) for c in s.CHARS}; n5 = {c: solve(1, F.L5, c) for c in s.CHARS}; nh = {c: solve(2, F.LH, c) for c in HC}
key = lambda *c: ' '.join(''.join('+' if x > 0 else '-' for x in k) for k in c)
for m in ('det', 'om'):
    out['m_'+m] = {}; out['K5_'+m] = {key(c): float(v[1][m][0, 0]) for c, v in n5.items()}; out['KH_'+m] = {key(c): float(v[1][m][0, 0]) for c, v in nh.items()}
    out['K2_'+m] = {key(c): v[1][m].tolist() for c, v in n2.items()}
for h in HC:
    for c5 in s.CHARS:                               # characters multiply to 1
        c2 = tuple(a*b for a, b in zip(h, c5)); lam = s.yuk(B, n2[c2][0], n5[c5][0], nh[h][0]).real
        for m in ('det', 'om'): out['m_'+m][key(h, c5)] = float(s.mass(lam, n2[c2][1][m], n5[c5][1][m][0, 0], nh[h][1][m][0, 0]))
        out.setdefault('lam', {})[key(h, c5)] = lam.tolist()
out['seconds'] = round(time.time()-t0); print(json.dumps(out), flush=True)
