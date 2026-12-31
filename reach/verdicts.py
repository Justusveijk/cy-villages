# Verdicts of PLAN.md from the stored scans.   python verdicts.py
import os, json, gzip, numpy as np, scan
H = os.path.dirname(os.path.abspath(__file__)); E = np.array(scan.E1); L = lambda a, b: json.loads(gzip.open(f'{H}/results/scan_{a}_{b}.json.gz').read())
def part1():
    print('PART 1 bonus = reach / classical trend at the same own sigma (n0)')
    for a in 'SN':
        R = L(a, 'n0'); s = np.array(R['axes'])
        for j, n in enumerate(R['names']):
            o = R['own'][j]; r = [scan.cross(E, s[k, :, :, j].mean(0), 1.5*o, o) for k in (0, 2)]; t = .106*(o/.1149)**1.62, .244*(o/.1149)**2.19; print(f'  {a} {n:8s} own {o:.4f}  reach {r[0]:.4f} {r[1]:.4f}  trend {t[0]:.4f} {t[1]:.4f}  bonus {r[0]/t[0]:.2f} {r[1]/t[1]:.2f}')
def logq(u, G): return .5*np.linalg.slogdet(G)[1] - 11*np.log(np.einsum('ni,ij,nj->n', u, G, u))       # density of the ellipsoid proposal relative to uniform
def parts(a, b):
    R = L(a, b); own = np.array(R['own'])[[R['names'].index(f'{q}_sharp') for q in (0, 1)]]; G0 = np.array(R['G']); S = {k: (np.array(R[k]['u']), np.array(R[k]['sigma'])) for k in ('PILOT', 'ACG', 'UNIFORM')}
    G1 = scan.refine(G0, S['PILOT'][0], np.array([scan.cross(scan.ANG, y, .08, own.mean()) for y in S['PILOT'][1].mean(2)])); assert np.allclose(np.exp(-logq(S['ACG'][0], G1)), R['ACG']['w'], rtol=1e-3); return R, own, G0, G1, S
if __name__ == '__main__':
    part1()
    print('PART 2 log10 of the smallest number of villages: planned estimate, and all 900 directions pooled (weights 1/mixture density); effective sample in brackets')
    for a, bs in (('S', ('n0', 'n1', 'c0', 'c1')), ('N', ('n0', 'c0'))):
        for T in scan.TH:
            row = []
            for b in bs:
                R, own, G0, G1, S = parts(a, b); u = np.concatenate([S[k][0] for k in S]); s = np.concatenate([S[k][1] for k in S]); n = [len(S[k][0]) for k in S]; q = (n[0]*np.exp(logq(u, G0)) + n[1]*np.exp(logq(u, G1)) + n[2])/sum(n); o = []
                for i in (0, 1): v = scan.vol(np.array([scan.cross(scan.ANG, y, T, own[i]) for y in s[..., i]])); x = v/q; w = np.array(R['ACG']['w'])*v[n[0]:n[0]+n[1]]; e = lambda x: x.sum()**2/(x**2).sum(); o.append((-np.log10(w.mean()), e(w), -np.log10(x.mean()), e(x)))
                row.append(np.mean(o, 0))
            row = np.array(row); print(f'  {a} T {T}', *[f'{b}: {r[0]:.2f} ({r[1]:.0f}) pooled {r[2]:.2f} ({r[3]:.0f})' for b, r in zip(bs, row)], f'| mean {row[:, 0].mean():.2f} pooled {row[:, 2].mean():.2f}')
    print('CHECK 4 share of uniform directions with sigma <= 0.08: counted, and predicted by the weighted directions (z)')
    for b in ('n0', 'n1', 'c0', 'c1'):
        R, own, G0, G1, S = parts('S', b); w = np.array(R['ACG']['w']); I = lambda k: np.array([scan.cross(scan.ANG, y, .08, own[0]) for y in S[k][1][..., 0]])[:, None] > np.array([.15, .21, .3]); A, B = I('ACG'), I('UNIFORM'); m = (w[:, None]*A).sum(0)/w.sum(); se = np.sqrt((w[:, None]**2*(A - m)**2).sum(0))/w.sum(); f = B.mean(0); sf = np.sqrt(f*(1-f)/len(B)); print(' ', b, 'counted', f.round(3), 'weighted', m.round(3), 'z', ((m - f)/np.hypot(se, sf + 1e-9)).round(1), 'effective sample of the weights', round(w.sum()**2/(w**2).sum(), 1))
    if os.path.exists(f'{H}/results/recount_c0.npz'):                              # follow-up: recount.py
        print('RECOUNT T 0.08, wider mixture, 1500 new directions'); A = np.array([.15, .21, .3])
        for b in ('n0', 'n1', 'c0', 'c1'):
            Z = np.load(f'{H}/results/recount_{b}.npz'); w = 1/Z['q']; x = w*scan.vol(Z['r']); R, own, G0, G1, S = parts('S', b); B = np.array([scan.cross(scan.ANG, y, .08, own[0]) for y in S['UNIFORM'][1][..., 0]])[:, None] > A; I = Z['r'][:, None] > A
            f = B.mean(0); m = (w[:, None]*I).sum(0)/w.sum(); se = np.sqrt((w[:, None]**2*(I - m)**2).sum(0))/w.sum(); print(f'  {b}: villages 10^{-np.log10(x.mean()):.2f}, relative error {x.std(ddof=1)/len(x)**.5/x.mean():.2f}, effective sample {x.sum()**2/(x**2).sum():.0f}, mean weight {w.mean():.2f} | inside counted', f.round(3), 'weighted', m.round(3), 'z', ((m - f)/np.hypot(se, np.sqrt(f*(1-f)/200) + 1e-9)).round(1))
