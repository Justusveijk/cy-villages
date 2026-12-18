# Night 3: split coefficient directions into coordinate changes (gl(5)) and true shape changes.
#   NTR=120000 EPS0=0.15 python gauge.py {decompose,resp,report,test,gaugetest}
import os, sys, numpy as np
os.environ.setdefault('NTR', '120000'); os.environ.setdefault('EPS0', '0.15')
_stage = sys.argv[1]; sys.argv = [sys.argv[0], 'none']
import width as W
D = W.D
from multiprocessing import Pool

N2 = W.WD                                   # night 2 cache (U.npy, base noise_11)
WD = '../2026-12-18/cache'; os.makedirs(WD, exist_ok=True)
MONL = [tuple(m) for m in D.MON5.tolist()]

def gauge_basis(c):
    """Columns: coefficient vectors of sum_j z_j dP/dz_i for each (i,j). Orthonormal basis of their span."""
    cols = []
    for i in range(5):
        for j in range(5):
            v = np.zeros(126, complex)
            for a, m in enumerate(MONL):
                if m[i] == 0 or c[a] == 0: continue
                n = list(m); n[i] -= 1; n[j] += 1          # z_j * d/dz_i of monomial m
                v[MONL.index(tuple(n))] += m[i] * c[a]
            cols.append(v)
    Q, R = np.linalg.qr(np.array(cols).T)
    rank = int((np.abs(np.diag(R)) > 1e-8 * np.abs(R[0, 0])).sum())
    return Q[:, :rank], rank

Qg, RANK = gauge_basis(W.c0)
def gfrac(d): return float(np.linalg.norm(Qg.conj().T @ d) ** 2 / np.linalg.norm(d) ** 2)
def perp(d): d = d - Qg @ (Qg.conj().T @ d); return d / np.linalg.norm(d)
def pdir(i): return perp(W.direction(i))
def gdir(i):
    rng = np.random.default_rng(8000 + i); a = rng.normal(size=RANK) + 1j * rng.normal(size=RANK)
    d = Qg @ a; return d / np.linalg.norm(d)

def job_resp(i):
    f = f'{WD}/perp_{i}.npy'
    if not os.path.exists(f): np.save(f, W.h_of(W.shape(pdir(i), W.EPS0), 11))
    return i

def job_test(args):
    name, d, sign = args
    c = W.shape(sign * d, 0.2); v = W.val_set(c, 31)
    A0 = np.load(f'{N2}/noise_11.npy'); Aown = W.h_of(c, 11)
    return name, sign, D.sigma(A0, v), D.sigma(Aown, v)

def comb(u, dirs):
    d = sum(ui * di for ui, di in zip(u, dirs)); return d / np.linalg.norm(d)

if __name__ == '__main__':
    if _stage == 'decompose':
        print('gauge rank', RANK, '(expect 25)')
        U2 = np.load(f'{N2}/U.npy'); dirs = [W.direction(i) for i in range(W.NDIR)]
        print('random directions, mean gauge fraction:', np.mean([gfrac(d) for d in dirs]).round(3), ' expected 25/126 =', round(25 / 126, 3))
        for name, j in (('top', 0), ('second', 1), ('bottom', -1), ('2nd-bottom', -2)):
            print(f'night-2 {name:10s} gauge fraction = {gfrac(comb(U2[:, j], dirs)):.3f}')
        # also: correlation of each sample's gauge fraction with its response size
        R2 = np.stack([W.vec(np.load(f'{N2}/resp_{i}_11.npy')) - W.vec(np.load(f'{N2}/noise_11.npy')) for i in range(W.NDIR)])
        g = np.array([gfrac(d) for d in dirs]); r = np.linalg.norm(R2, axis=1)
        print('corr(gauge fraction, response size) over 60 directions =', np.corrcoef(g, r)[0, 1].round(3))
    elif _stage == 'resp':
        with Pool(4) as p: list(p.imap_unordered(job_resp, range(W.NDIR)))
    elif _stage == 'report':
        A0 = W.vec(np.load(f'{N2}/noise_11.npy'))
        R = np.stack([W.vec(np.load(f'{WD}/perp_{i}.npy')) - A0 for i in range(W.NDIR)])
        s = np.linalg.svd(R, compute_uv=False)
        pr = (s**2).sum()**2 / (s**4).sum(); n90 = int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), 0.9) + 1)
        print('G-perp response per shape', np.linalg.norm(R, axis=1).mean().round(4))
        print('top10', s[:10].round(4), 'last5', s[-5:].round(4))
        print(f'G-perp only: PR = {pr:.2f}  n90 = {n90}   (night 2 all directions: PR 17.2, n90 26)')
        np.save(f'{WD}/U.npy', np.linalg.svd(R, full_matrices=False)[0])
    elif _stage == 'test':
        U = np.load(f'{WD}/U.npy'); dirs = [pdir(i) for i in range(W.NDIR)]
        cand = {'top': comb(U[:, 0], dirs), 'bottom': comb(U[:, -1], dirs), 'rand': pdir(900)}
        jobs = [(n, perp(d), sg) for n, d in cand.items() for sg in (1, -1)]
        jobs += [(f'gauge{i}', gdir(i), 1) for i in range(6)]
        with Pool(4) as p: res = p.map(job_test, jobs)
        for n, sg, z, own in res: print(f'{n:7s} {sg:+d}  zero-shot={z:.4f} own={own:.4f} penalty={z/own:.3f}')
