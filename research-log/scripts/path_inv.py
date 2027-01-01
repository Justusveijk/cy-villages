# Night 17: villages along a path through the Z3xZ3 family. See research-log/2027-01-01/PLAN.md.
#   python path_inv.py K own|matrix|report
import os, sys, numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
K = int(sys.argv[1]); STAGE = sys.argv[2]; sys.argv = [sys.argv[0], f'--k={K}']
import bicubic_sampler as S, bicubic_balanced as B
from multiprocessing import Pool
z0, z1 = np.load('../2026-12-29/basis_b0.npz'), np.load('../2026-12-29/basis_b1.npz')
c0, c1 = z0['c0'], z1['c0']; c1 = c1 * np.exp(1j * np.angle(c1.conj() @ c0))     # align phase: minimise distance
ang = np.arccos(min(1, abs(c1.conj() @ c0))); NG, W = 41, int(os.environ.get('W', 12))
def shape(t):                                                                     # great-circle arc
    u = c1 - c0 * (c0.conj() @ c1); u /= np.linalg.norm(u); return np.cos(t * ang) * c0 + np.sin(t * ang) * u
T = np.linspace(0, 1, NG)
if K == 3:
    MK = np.array([a + b for a in B.degk(3, 3) for b in B.degk(3, 3)], dtype=np.int64)
    B.MK = np.delete(MK, [tuple(m) for m in MK.tolist()].index(tuple(S.MON[np.abs(c0).argmax()])), 0); B.NK = 99
NTR = 60000 if K == 2 else 120000; WD = f'../2027-01-01/k{K}'; os.makedirs(WD, exist_ok=True)
def own(i):
    f = f'{WD}/A_{i}.npy'
    if not os.path.exists(f):
        A, it = B.solve(B.data(shape(T[i]), NTR, 11), np.eye(B.NK)); np.save(f, A); open(f'{WD}/it_{i}.txt', 'w').write(str(it))
def col(j):
    f = f'{WD}/P_{j}.npy'
    if os.path.exists(f): return
    va = B.data(shape(T[j]), 10000, 31); so = B.sigma(va, np.load(f'{WD}/A_{j}.npy'))
    row = np.full(NG, np.nan)
    for i in range(max(0, j - W), min(NG, j + W + 1)): row[i] = B.sigma(va, np.load(f'{WD}/A_{i}.npy')) / so
    np.save(f, np.concatenate([[so], row]))
def cover(P, th):
    ok = P < th; n, j = 0, 0                     # greedy: leftmost uncovered j; choose centre covering j that reaches furthest right
    while j < NG:
        best = max((i for i in range(NG) if ok[i, j]), key=lambda i: max(k for k in range(NG) if all(ok[i, j:k + 1])) if True else 0)
        reach = max(k for k in range(j, NG) if all(ok[best, j:k + 1])); n += 1; j = reach + 1
    return n
if __name__ == '__main__':
    if STAGE == 'own':
        with Pool(int(os.environ.get('NPROC', 4))) as p: p.map(own, range(NG))
    elif STAGE == 'matrix':
        with Pool(4) as p: p.map(col, range(NG))
    else:
        M = np.stack([np.load(f'{WD}/P_{j}.npy') for j in range(NG)]); so, P = M[:, 0], M[:, 1:].T   # P[i, j]
        P = np.where(np.isnan(P), np.inf, P); its = [int(open(f'{WD}/it_{i}.txt').read()) for i in range(NG)]
        nb = np.array([(so[max(0, i-1)] + so[min(NG-1, i+1)]) / 2 for i in range(NG)])
        print(f'k={K}: FS angle {ang:.3f} rad, chord |c1-c0| {np.linalg.norm(c1-c0):.3f}; own sigma {so.min():.3f}-{so.max():.3f}, '
              f'max own/neighbours {np.max(so/nb):.2f}; iterations {min(its)}-{max(its)}; diag {np.nanmax(np.abs(np.diag(P)-1)):.1e}')
        step = np.linalg.norm(shape(T[1]) - shape(T[0]))
        for th in (1.3, 1.5, 2.0):
            r = [np.mean([abs(j - i) for j in range(NG) if P[i, j] < th and all(P[i, min(i,j):max(i,j)+1] < th)]) for i in range(NG)]
            print(f'threshold {th}: villages {cover(P, th)}; mean one-sided reach {step * np.mean([max(abs(j-i) for j in range(NG) if all(P[i, min(i,j):max(i,j)+1] < th)) for i in range(NG)]):.3f}')
