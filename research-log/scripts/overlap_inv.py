# Night 15 part B: overlap of stiff subspaces at bases 0 and 1 of the invariant family.
import os, sys, numpy as np, importlib
def load(base, nsuf):
    os.environ['BASE'] = str(base); os.environ['NTR'] = nsuf
    import invariant_width as I; I = importlib.reload(I)
    U = np.load(f'{I.WD}/U_inv.npy')
    D = np.array([sum(U[i, k] * I.inv_dir(i) for i in range(I.ND)) for k in range(I.ND)])
    return I.c0, D
NB1 = sys.argv[1] if len(sys.argv) > 1 else '240000'
c0, D0 = load(0, '240000'); c1, D1 = load(1, NB1)
R = lambda v: np.concatenate([v.real, v.imag], -1)
Ex = np.linalg.qr(np.stack([R(c0), R(1j * c0), R(c1), R(1j * c1)]).T)[0]
def sub(D, k):
    X = R(D[:k]).T; X = X - Ex @ (Ex.T @ X); return np.linalg.qr(X)[0]
import z3z3 as Z
Bv = Z.inv_basis(1); rng = np.random.default_rng(0)
for k in (2, 4):
    cos2 = np.linalg.svd(sub(D0, k).T @ sub(D1, k), compute_uv=False) ** 2
    ch = []
    for _ in range(2000):
        Dr = (Bv @ (rng.normal(size=(12, k)) + 1j * rng.normal(size=(12, k)))).T; Dq = (Bv @ (rng.normal(size=(12, k)) + 1j * rng.normal(size=(12, k)))).T
        ch.append((np.linalg.svd(sub(Dr, k).T @ sub(Dq, k), compute_uv=False) ** 2).mean())
    # ceiling: base 0 trial-1 (60k) vs trial-2 (240k) top-k, same base
    print(f'top-{k}: mean cos^2 {cos2.mean():.3f} (angles cos^2 {np.round(cos2, 3)}) | chance {np.mean(ch):.3f} +- {np.std(ch):.3f}')
