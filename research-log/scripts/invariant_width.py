# Night 14: lopsidedness inside the Z3xZ3-invariant family. See research-log/2026-12-29/PLAN.md.
#   python invariant_width.py resp | report | test
import os, sys, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1')
_a = sys.argv[1:]; sys.argv = [sys.argv[0], '--k=2']
import bicubic_balanced as B, bicubic_sampler as S, z3z3 as Z
import bicubic_width as W                      # gauge_basis(c)
from multiprocessing import Pool
NTR = int(os.environ.get('NTR', 60000)); EPS0, ND = 0.15, 22; BASE = int(os.environ.get('BASE', 0)); WD = '../2026-12-29/cache' + ('' if NTR == 60000 else f'_n{NTR}') + ('' if BASE == 0 else f'_b{BASE}'); os.makedirs(WD, exist_ok=True)
Bv = Z.inv_basis(1)                            # 100 x 12, orthonormal
r0 = np.random.default_rng(BASE); c0 = Bv @ (r0.normal(size=12) + 1j * r0.normal(size=12)); c0 /= np.linalg.norm(c0)
Q = Bv - np.outer(c0, c0.conj() @ Bv); U_, s_, _ = np.linalg.svd(Q, full_matrices=False); Cinv = U_[:, :11]   # 11 complex dirs
# inv_basis's SVD basis of a degenerate projector depends on LAPACK threading (found night 16), so c0/Cinv
# are frozen to files written by the multithreaded runs of nights 14-15; reuse them in every process.
_BF = f'../2026-12-29/basis_b{BASE}.npz'
if os.path.exists(_BF): _z = np.load(_BF); c0, Cinv = _z['c0'], _z['Cinv']
else: np.savez(_BF, c0=c0, Cinv=Cinv)
Qg, RANK = W.gauge_basis(c0)
def inv_dir(i): return Cinv[:, i % 11] * (1 if i < 11 else 1j)
def gen_dir(i):
    rng = np.random.default_rng(8000 + i); d = rng.normal(size=100) + 1j * rng.normal(size=100)
    d = d - Qg @ (Qg.conj().T @ d); return d / np.linalg.norm(d)
def rand_inv(i):
    rng = np.random.default_rng(9000 + i); d = Cinv @ (rng.normal(size=11) + 1j * rng.normal(size=11)); return d / np.linalg.norm(d)
def shape(d, e): c = c0 + e * d; return c / np.linalg.norm(c)
def h_of(c, seed): A, _ = B.solve(B.data(c, NTR, seed), np.eye(B.NK)); return A
vec = W.vec
def job(args):
    kind, i, seed = args; f = f'{WD}/{kind}_{i}_{seed}.npy'
    if os.path.exists(f): return
    c = c0 if kind == 'base' else shape(inv_dir(i) if kind == 'inv' else gen_dir(i), EPS0)
    np.save(f, h_of(c, seed))
def job_test(args):
    name, d, sg = args; c = shape(sg * d, 0.2); va = B.data(c, 30000, 31)
    return name, sg, B.sigma(va, np.load(f'{WD}/base_0_11.npy')), B.sigma(va, h_of(c, 11))
def sec_action(g):
    # g = (p, q, r) acting as (S^p Cx^q, S^p Cy^r) on coordinates (the true group, see z3z3_fix.py); s(gz) = M s(z)
    import z3z3_fix as F
    Mx, My = F.elem(*g); rng = np.random.default_rng(3); z = rng.normal(size=(200, 6)) + 1j * rng.normal(size=(200, 6))
    zz = np.concatenate([z[:, :3] @ Mx.T, z[:, 3:] @ My.T], 1)
    s = B.sections(z)[0]; sg = B.sections(zz)[0]; return np.linalg.lstsq(s, sg, rcond=None)[0].T
if __name__ == '__main__':
    if _a[0] == 'resp':
        jobs = [('base', 0, 11), ('base', 0, 12)] + [('inv', i, 11) for i in range(ND)] + ([('gen', i, 11) for i in range(ND)] if BASE == 0 else []) + [('inv', i, 12) for i in range(4)] + ([('gen', i, 12) for i in range(4)] if BASE == 0 else [])
        with Pool(int(os.environ.get('NPROC', 4))) as p: p.map(job, jobs)
        print('gauge rank', RANK, '| invariance of c0 under g1, g2:',
              [float(np.abs(Z.matrix(g) @ c0 - c0).max()) for g in ((1, 0),)], float(np.abs(np.diag(Z.act((0, 1))[1]) @ c0 - c0).max()))
    elif _a[0] == 'report':
        b11, b12 = vec(np.load(f'{WD}/base_0_11.npy')), vec(np.load(f'{WD}/base_0_12.npy'))
        R = {k: np.stack([vec(np.load(f'{WD}/{k}_{i}_11.npy')) - b11 for i in range(ND)]) for k in (('inv', 'gen') if BASE == 0 else ('inv',))}
        for k in R:
            crn = [np.linalg.norm(vec(np.load(f'{WD}/{k}_{i}_12.npy')) - b12 - R[k][i]) for i in range(4)]
            n = np.linalg.norm(R[k], axis=1); U, s, _ = np.linalg.svd(R[k], full_matrices=False); np.save(f'{WD}/U_{k}.npy', U)
            pr = (s**2).sum()**2 / (s**4).sum(); n90 = int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), 0.9) + 1)
            print(f'{k}: response mean {n.mean():.4f} sd {n.std(ddof=1):.4f} (se {n.std(ddof=1)/np.sqrt(ND):.4f}) | noise {np.round(crn, 4)} | PR {pr:.1f} n90 {n90} | s {np.round(s, 3)}')
        sg = np.linalg.svd(np.random.default_rng(0).normal(size=R['inv'].shape), compute_uv=False)
        print(f'Gaussian 22-row reference PR {(sg**2).sum()**2/(sg**4).sum():.1f}')
        # symmetry sanity: base h invariant under group on sections?
        A11, A12 = np.load(f'{WD}/base_0_11.npy'), np.load(f'{WD}/base_0_12.npy')
        for g in ((1, 0, 1), (0, 1, 1)):
            M = sec_action(g); X = M.conj().T @ A11 @ M; X = X / np.trace(X).real * B.NK
            print(f'g={g}: |M^H A M - A|/|A| = {np.linalg.norm(X - A11)/np.linalg.norm(A11):.4f}')
        print(f'between line sets |A11-A12|/|A| = {np.linalg.norm(A11 - A12)/np.linalg.norm(A11):.4f}')
    else:
        U = np.load(f'{WD}/U_inv.npy')
        comb = lambda u: (lambda d: d / np.linalg.norm(d))(sum(ui * inv_dir(i) for i, ui in enumerate(u)))
        cand = {'top': comb(U[:, 0]), 'bottom': comb(U[:, -1]), 'rand_inv': rand_inv(0), 'rand_inv2': rand_inv(1), 'rand_gen': gen_dir(900), 'rand_gen2': gen_dir(901)}
        with Pool(4) as p: res = p.map(job_test, [(n, d, sg) for n, d in cand.items() for sg in (1, -1)])
        for n, sg, z, own in res: print(f'{n:9s} {sg:+d} zero-shot {z:.4f} own {own:.4f} penalty {z/own:.3f}')
