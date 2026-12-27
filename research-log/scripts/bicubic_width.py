# Night 12: balls vs slices on the bicubic (balanced k=2).  python bicubic_width.py resp|report|test
import os, sys, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
_a = sys.argv[1:]; sys.argv = [sys.argv[0], '--k=2']
import bicubic_balanced as B, bicubic_sampler as S
from multiprocessing import Pool
NTR = int(os.environ.get('NTR', 60000)); EPS0, ND = 0.15, 60; WD = '../2026-12-27/cache' + ('' if NTR == 60000 else f'_n{NTR}'); os.makedirs(WD, exist_ok=True)
c0 = S.recipe(0); MONL = [tuple(m) for m in S.MON.tolist()]

def gauge_basis(c):
    cols = []
    for blk in ((0, 1, 2), (3, 4, 5)):
        for i in blk:
            for j in blk:
                v = np.zeros(100, complex)
                for a, m in enumerate(MONL):
                    if m[i] == 0: continue
                    n = list(m); n[i] -= 1; n[j] += 1; v[MONL.index(tuple(n))] += m[i] * c[a]
                cols.append(v)
    Q, R = np.linalg.qr(np.array(cols).T); r = int((np.abs(np.diag(R)) > 1e-8 * np.abs(R[0, 0])).sum())
    return Q[:, :r], r
Qg, RANK = gauge_basis(c0)
def perp(d): d = d - Qg @ (Qg.conj().T @ d); return d / np.linalg.norm(d)
def direction(i):
    rng = np.random.default_rng(7000 + i); return perp(rng.normal(size=100) + 1j * rng.normal(size=100))
def shape(d, e): c = c0 + e * d; return c / np.linalg.norm(c)
def h_of(c, seed):
    A, _ = B.solve(B.data(c, NTR, seed), np.eye(B.NK)); return A
def vec(A):
    iu = np.triu_indices(B.NK); a = A[iu]; off = iu[0] != iu[1]; return np.concatenate([a.real, a.imag[off]])
def job(args):
    i, seed = args; f = f'{WD}/r_{i}_{seed}.npy'
    if not os.path.exists(f): np.save(f, h_of(c0 if i == 'base' else shape(direction(i), EPS0), seed))
def job_test(args):
    name, d, sg = args; c = shape(sg * d, 0.2); va = B.data(c, 30000, 31)
    return name, sg, B.sigma(va, np.load(f'{WD}/r_base_11.npy')), B.sigma(va, h_of(c, 11))

if __name__ == '__main__':
    if _a[0] == 'resp':
        lo, hi = int(_a[1]), int(_a[2])
        jobs = [('base', 11), ('base', 12)] + [(i, 11) for i in range(lo, hi)] + ([(i, 12) for i in range(4)] if lo == 0 else [])
        with Pool(4) as p: p.map(job, jobs)
        print('gauge rank', RANK, 'done', lo, hi)
    elif _a[0] == 'report':
        R = np.stack([vec(np.load(f'{WD}/r_{i}_11.npy')) - vec(np.load(f'{WD}/r_base_11.npy')) for i in range(ND)])
        crn = [np.linalg.norm(vec(np.load(f'{WD}/r_{i}_12.npy')) - vec(np.load(f'{WD}/r_base_12.npy')) - R[i]) for i in range(4)]
        U, s, _ = np.linalg.svd(R, full_matrices=False); np.save(f'{WD}/U.npy', U)
        pr = lambda s: (s**2).sum()**2 / (s**4).sum(); n90 = lambda s: int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), 0.9) + 1)
        sg = np.linalg.svd(np.random.default_rng(0).normal(size=R.shape), compute_uv=False)
        print(f'gauge rank {RANK}; response per shape {np.linalg.norm(R, axis=1).mean():.4f}; noise per shape {np.round(crn, 4)}')
        print(f'PR {pr(s):.1f} n90 {n90(s)} | Gaussian reference PR {pr(sg):.1f} n90 {n90(sg)}')
    else:
        U = np.load(f'{WD}/U.npy'); dirs = [direction(i) for i in range(ND)]
        comb = lambda u: perp(sum(ui * di for ui, di in zip(u, dirs)))
        cand = {'top': comb(U[:, 0]), 'bottom': comb(U[:, -1]), 'rand': direction(900)}
        with Pool(4) as p: res = p.map(job_test, [(n, d, sg) for n, d in cand.items() for sg in (1, -1)])
        for n, sg, z, own in res: print(f'{n:6s} {sg:+d} zero-shot {z:.4f} own {own:.4f} penalty {z/own:.3f}')
