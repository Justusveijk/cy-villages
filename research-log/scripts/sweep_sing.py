# Night 18: sweep from base 0 toward the singular invariant shape. python sweep_sing.py own|matrix|report
import os, sys, numpy as np
os.environ['OMP_NUM_THREADS'] = '1'
STAGE = sys.argv[1]; K = int(os.environ.get('K', 2)); sys.argv = [sys.argv[0], f'--k={K}']
import bicubic_sampler as S, bicubic_balanced as B
from multiprocessing import Pool
c0 = np.load('../2026-12-29/basis_b0.npz')['c0']; cs = np.load('../2027-01-02/c_singular.npy')
cs = cs * np.exp(1j * np.angle(cs.conj() @ c0)); ang = np.arccos(min(1, abs(cs.conj() @ c0)))
u = cs - c0 * (c0.conj() @ cs); u /= np.linalg.norm(u)
D = np.concatenate([ang * (1 - np.linspace(0, 0.8, 8)), ang * np.geomspace(0.2, 0.002, 16)[1:]])   # distance to c_s
NG = len(D); WD = f'../2027-01-02/k{K}'
if K == 3:
    MK = np.array([a + b for a in B.degk(3, 3) for b in B.degk(3, 3)], dtype=np.int64)
    B.MK = np.delete(MK, [tuple(m) for m in MK.tolist()].index(tuple(S.MON[np.abs(c0).argmax()])), 0); B.NK = 99
NTR = 60000 if K == 2 else 120000; os.makedirs(WD, exist_ok=True)
def shape(d): t = ang - d; return np.cos(t) * c0 + np.sin(t) * u
def own(i):
    f = f'{WD}/A_{i}.npy'
    if not os.path.exists(f):
        A, it = B.solve(B.data(shape(D[i]), NTR, 11), np.eye(B.NK)); np.save(f, A); open(f'{WD}/it_{i}.txt', 'w').write(str(it))
def col(j):
    f = f'{WD}/P_{j}.npy'
    if os.path.exists(f): return
    va = B.data(shape(D[j]), 10000, 31); so = B.sigma(va, np.load(f'{WD}/A_{j}.npy'))
    np.save(f, np.concatenate([[so], [B.sigma(va, np.load(f'{WD}/A_{i}.npy')) / so for i in range(NG)]]))
if __name__ == '__main__':
    if STAGE == 'own':
        with Pool(int(os.environ.get('NPROC', 4))) as p: p.map(own, range(NG))
    elif STAGE == 'matrix':
        with Pool(4) as p: p.map(col, range(NG))
    else:
        M = np.stack([np.load(f'{WD}/P_{j}.npy') for j in range(NG)]); so, P = M[:, 0], M[:, 1:].T    # P[i, j]: metric i on shape j
        its = [int(open(f'{WD}/it_{i}.txt').read()) for i in range(NG)]
        print(f'path length {ang:.3f} rad; iterations {min(its)}-{max(its)}; diag dev {np.abs(np.diag(P) - 1).max():.1e}')
        reach = []
        for i in range(NG):
            r = 0.0
            for j in range(i + 1, NG):                  # toward the singular end (D decreasing)
                if P[i, j] < 1.5: r = D[i] - D[j]
                else: break
            reach.append(r if r < D[i] - D[-1] or i == NG - 1 else np.nan)   # nan = reaches past the last shape
            print(f'd {D[i]:.4f} own sigma {so[i]:.4f} reach toward singular {r:.4f}{"  (reaches end)" if np.isnan(reach[-1]) else ""}')
        reach = np.array(reach); g = np.arange(8, NG - 1); ok = g[(reach[g] > 0) & ~np.isnan(reach[g])]
        if len(ok) >= 3:
            b, a = np.polyfit(np.log(D[ok]), np.log(reach[ok]), 1); print(f'fit reach ~ d^{b:.2f} over {len(ok)} shapes (d {D[ok].min():.4f}-{D[ok].max():.4f})')
        np.save(f'{WD}/summary.npy', np.stack([D, so, reach]))
