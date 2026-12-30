# Night 15 part A: radius along principal directions of the invariant family. See 2026-12-30/PLAN.md.
import os, sys, numpy as np
os.environ['NTR'] = '240000'; os.environ['BASE'] = '0'
import invariant_width as I, bicubic_balanced as B
from multiprocessing import Pool
U = np.load(f'{I.WD}/U_inv.npy'); A0 = np.load(f'{I.WD}/base_0_11.npy')
def pdir(k):
    d = sum(U[i, k] * I.inv_dir(i) for i in range(I.ND)); return d / np.linalg.norm(d)
KS, EPS = (0, 2, 8, 14, 21), (0.1, 0.2, 0.4, 0.8)
def job(a):
    k, e = a; f = f'../2026-12-30/rad_{k}_{e}.txt'
    if os.path.exists(f): return tuple(np.loadtxt(f))
    c = I.shape(pdir(k), e); va = B.data(c, 30000, 31)
    out = (k, e, B.sigma(va, A0), B.sigma(va, I.h_of(c, 11))); np.savetxt(f, out); return out
if __name__ == '__main__':
    with Pool(4) as p: res = p.map(job, [(k, e) for k in KS for e in EPS])
    for k, e, z, o in res: print(f'dir {int(k):2d} eps {e:.1f} zero-shot {z:.4f} own {o:.4f} penalty {z/o:.3f}')
