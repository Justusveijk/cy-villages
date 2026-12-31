# Night 16: radius at k=3 inside the Z3xZ3 family. See research-log/2026-12-31/PLAN.md.
import os, sys, numpy as np
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['NTR'] = '240000'; os.environ['BASE'] = '0'
_a = sys.argv[1:]; sys.argv = [sys.argv[0], '--k=3']
import bicubic_sampler as S, bicubic_balanced as B
import invariant_width as I                       # base c0, inv_dir; k=2 principal directions in I.WD
from multiprocessing import Pool
# re-key the dropped monomial to this base (night 9 keyed it to recipe(0))
MK = np.array([a + b for a in B.degk(3, 3) for b in B.degk(3, 3)], dtype=np.int64)
drop = [tuple(m) for m in MK.tolist()].index(tuple(S.MON[np.abs(I.c0).argmax()]))
B.MK = np.delete(MK, drop, 0); B.NK = len(B.MK); assert B.NK == 99
NTR, OUT = 120000, '../2026-12-31'
U = np.load(f'{I.WD}/U_inv.npy')
def pdir(k): d = sum(U[i, k] * I.inv_dir(i) for i in range(I.ND)); return d / np.linalg.norm(d)
def h_of(c, seed, A0=None):
    A, it = B.solve(B.data(c, NTR, seed), np.eye(B.NK) if A0 is None else A0); return A, it
def base():
    f = f'{OUT}/k3_base.npy'
    if not os.path.exists(f):
        A, it = h_of(I.c0, 11); np.save(f, A); open(f'{OUT}/k3_base_it.txt', 'w').write(str(it))
    return np.load(f)
def job(a):
    k, e = a; f = f'{OUT}/k3_rad_{k}_{e}.txt'
    if os.path.exists(f): return tuple(np.loadtxt(f))
    A0 = np.load(f'{OUT}/k3_base.npy'); c = I.shape(pdir(k), e); va = B.data(c, 30000, 31)
    A, it = h_of(c, 11); out = (k, e, B.sigma(va, A0), B.sigma(va, A), it); np.savetxt(f, out); return out
if __name__ == '__main__':
    if _a[0] == 'base':
        A = base(); va = B.data(I.c0, 30000, 31); print('k3 base sigma', B.sigma(va, A), 'iterations', open(f'{OUT}/k3_base_it.txt').read())
        Aw, itw = h_of(I.c0, 11, A0=A * 0 + np.diag(np.linspace(0.5, 1.5, B.NK)))
        print('warm (other start) vs cold |dA|/|A|', np.linalg.norm(Aw - A) / np.linalg.norm(A), 'iterations', itw)
    else:
        with Pool(2) as p: res = p.map(job, [(k, e) for k in (0, 8) for e in (0.1, 0.2, 0.4, 0.8)])
        for k, e, z, o, it in res: print(f'dir {int(k):2d} eps {e:.1f} zero-shot {z:.4f} own {o:.4f} penalty {z/o:.3f} it {int(it)}')
