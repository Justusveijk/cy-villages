# Unit checks of the pieces, before any mass is looked at.
import numpy as np, tq, solve as s, time
C = tq.poly_generic(); P = tq.Points(C, 24000, 0); t = time.time()
S = s.Scalars(3); print('scalars', S.n); q = np.random.default_rng(0).normal(size=S.n)*2e-3; H = s.hess(S, q, P); print('sigma/volume with random phi', s.sigma(P, H))
bc, chk = s.bundle(S, P, H); print('slopes (should be 0)', chk, 'beta sum', abs(bc.sum(1)).max(), abs(bc).max())
F = s.Forms(C); be = s.betas(S, bc, P)
for g, nm in ((lambda x: x*np.array([1, -1]), 'g1'), (lambda x: x[..., ::-1], 'g2')):     # characters of the reference forms
    Q = type('Q', (), {})(); Q.x = g(P.x[:9]); Q.xp = np.stack([-Q.x[..., 1].conj(), Q.x[..., 0].conj()], -1)
    for r, chs in ((F.L2, s.CHARS), (F.L5, s.CHARS), (F.LH, [(-1, -1), (-1, 1), (1, -1)])):
        for ch in chs: e = ch[nm == 'g2']; assert abs(r(Q, slice(None), ch) + e*r(P, slice(0, 9), ch)).max() < 1e-12
Se = [s.Sections(k, 1) for k in (s.L2, s.L5, s.LH)]; print('sections', [{c: len(v[0]) for c, v in x.b.items()} for x in Se]); rng = np.random.default_rng(1)
for ch in s.CHARS:                                       # lambda with and without random exact pieces, with a jackknife error
    for hc in [(-1, -1), (-1, 1), (1, -1)]:
        c5 = tuple(a*b for a, b in zip(ch, hc)); a = []
        for k in (0, 1):
            nu = [s.total(Se[i], r, c, k*.3*(rng.normal(size=(len(Se[i].b[c][0]), m)))/np.sqrt(len(Se[i].b[c][0])), P) for i, (r, c, m) in enumerate(((F.L2, ch, 2), (F.L5, c5, 1), (F.LH, hc, 1)))]
            a.append(s.yuk(P, *nu))
        if ch == (1, 1): print(ch, c5, hc, 'lambda', np.round(a[0], 4), 'plus exact', np.round(a[1], 4))
print('time', time.time()-t)
