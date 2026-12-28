# Night 2: balls vs slices for Donaldson balanced metrics on quintics. See research-log/2026-12-17/PLAN.md.
#   python width.py stage   (stages: noise, resp, test, report; each caches to WD)
import os, sys, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.argv += ['--k=3']
import donaldson_transfer as D
from multiprocessing import Pool

NTR = int(os.environ.get('NTR', 30000)); EPS0 = float(os.environ.get('EPS0', 0.05)); NVA, NDIR = 30000, 60
WD = f'../2026-12-17/width_cache_n{NTR}_e{EPS0}'; os.makedirs(WD, exist_ok=True)
c0 = D.recipe(0)

def h_of(c, seed, n=NTR):
    z = D.sample(c, n, seed); z, J, om2 = D.patch(c, z)
    s1, ds1 = D.sections(z, np.eye(5, dtype=int))
    w = om2 / D.detg(np.eye(5), s1, ds1, J); s, ds = D.sections(z, D.MONK)
    A, it = D.solve(dict(s=s, w=w / w.mean()), np.eye(D.NK)); return A

def val_set(c, seed):
    z = D.sample(c, NVA, seed); z, J, om2 = D.patch(c, z)
    s1, ds1 = D.sections(z, np.eye(5, dtype=int))
    w = om2 / D.detg(np.eye(5), s1, ds1, J); s, ds = D.sections(z, D.MONK)
    return dict(z=z, J=J, om2=om2, w=w / w.mean(), s=s, ds=ds)

def vec(A):
    iu = np.triu_indices(D.NK); a = A[iu]; off = iu[0] != iu[1]
    return np.concatenate([a.real, a.imag[off]])

def direction(i):
    rng = np.random.default_rng(7000 + i); d = rng.normal(size=126) + 1j * rng.normal(size=126)
    return d / np.linalg.norm(d)

def shape(d, eps):
    c = c0 + eps * d; return c / np.linalg.norm(c)

def job_resp(args):
    i, seed = args
    f = f'{WD}/resp_{i}_{seed}.npy'
    if not os.path.exists(f): np.save(f, h_of(shape(direction(i), EPS0), seed))
    return i

def job_noise(seed):
    f = f'{WD}/noise_{seed}.npy'
    if not os.path.exists(f): np.save(f, h_of(c0, seed))
    return seed

if __name__ == '__main__':
    stage = sys.argv[1]
    if stage == 'noise':
        with Pool(4) as p: p.map(job_noise, [11] + list(range(20, 28)))      # 11 = common line set
    elif stage == 'resp':
        jobs = [(i, 11) for i in range(NDIR)] + [(i, 12) for i in range(4)] + [(-1, 12)]
        with Pool(4) as p:
            for i in p.imap_unordered(job_resp, jobs): print(i, end=' ', flush=True)
    elif stage == 'report':
        A0 = np.load(f'{WD}/noise_11.npy')
        R = np.stack([vec(np.load(f'{WD}/resp_{i}_11.npy')) - vec(A0) for i in range(NDIR)])
        noiseI = np.stack([vec(np.load(f'{WD}/noise_{s}.npy')) for s in range(20, 28)])
        noiseI = noiseI - noiseI.mean(0)
        # common-random-number residual: same shape, two line sets, minus the base difference on each set
        A0b = np.load(f'{WD}/base_12.npy') if os.path.exists(f'{WD}/base_12.npy') else None  # fixed: resp_-1 was a random direction, not the base
        s = np.linalg.svd(R, compute_uv=False)
        pr = lambda s: (s**2).sum()**2 / (s**4).sum()
        n90 = lambda s: int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), 0.9) + 1)
        G = np.random.default_rng(0).normal(size=R.shape); sg = np.linalg.svd(G, compute_uv=False)
        print('response rows', R.shape, 'mean |r| =', np.linalg.norm(R, axis=1).mean())
        print('independent-points noise per row |n| =', np.linalg.norm(noiseI, axis=1).mean() * np.sqrt(8/7))
        if A0b is not None:
            crn = [np.linalg.norm((vec(np.load(f'{WD}/resp_{i}_12.npy')) - vec(A0b)) - R[i]) for i in range(4)]
            print('common-number noise per row (two line sets, 4 shapes):', np.round(crn, 4))
        print('singular values (top 10):', np.round(s[:10], 4))
        print('singular values (last 5):', np.round(s[-5:], 4))
        print(f'PR = {pr(s):.2f}  n90 = {n90(s)}   | Gaussian reference PR = {pr(sg):.2f} n90 = {n90(sg)}')
        U, S, Vt = np.linalg.svd(R, full_matrices=False)
        np.save(f'{WD}/U.npy', U); np.save(f'{WD}/S.npy', S)

def job_test(args):
    name, d, sign = args
    c = shape(sign * d, 0.2); v = val_set(c, 31)
    A0 = np.load(f'{WD}/noise_11.npy'); Aown = h_of(c, 11)
    return name, sign, D.sigma(A0, v), D.sigma(Aown, v)

if __name__ == '__main__' and sys.argv[1] == 'test':
    U = np.load(f'{WD}/U.npy'); dirs = [direction(i) for i in range(NDIR)]
    def comb(u):
        d = sum(ui * di for ui, di in zip(u, dirs)); return d / np.linalg.norm(d)
    cand = {'top': comb(U[:, 0]), 'second': comb(U[:, 1]), 'bottom': comb(U[:, -1]),
            'rand1': direction(900), 'rand2': direction(901)}
    jobs = [(n, d, sg) for n, d in cand.items() for sg in (1, -1)]
    with Pool(4) as p: res = p.map(job_test, jobs)
    for n, sg, z, own in res: print(f'{n:7s} {sg:+d}  zero-shot={z:.4f} own={own:.4f} penalty={z/own:.3f}')
