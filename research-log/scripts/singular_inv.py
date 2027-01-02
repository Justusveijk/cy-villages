# Night 18: build a singular Z3xZ3-invariant bicubic and check it. See research-log/2027-01-02/PLAN.md.
import numpy as np, z3z3 as Z, z3z3_fix as F, bicubic_sampler as S
rng = np.random.default_rng(18)
Bv = Z.inv_basis(1)
zs = (rng.normal(size=6) + 1j * rng.normal(size=6))[None]
rows = np.vstack([S.poly(Bv[:, k], zs) for k in range(12)]).T            # 1 x 12
drows = np.stack([S.dpoly(Bv[:, k], zs)[0] for k in range(12)], 1)       # 6 x 12
M = np.vstack([rows, drows]); sv = np.linalg.svd(M, compute_uv=False)
print('condition rank (expect 5):', int((sv > 1e-10 * sv[0]).sum()), 'singular values', np.round(sv, 4))
_, _, Vh = np.linalg.svd(M); N = Vh[5:].conj().T                           # 12 x 7 null space
a = N @ (rng.normal(size=7) + 1j * rng.normal(size=7)); cs = Bv @ a; cs /= np.linalg.norm(cs)
print('|P(z*)|', abs(S.poly(cs, zs)[0]), 'max|dP(z*)|', np.abs(S.dpoly(cs, zs)).max())
worst = 0
for g in F.group(1, np.random.default_rng(1)):
    Mx, My = F.elem(*g); zg = np.concatenate([zs[:, :3] @ Mx.T, zs[:, 3:] @ My.T], 1)
    worst = max(worst, abs(S.poly(cs, zg)[0]), np.abs(S.dpoly(cs, zg)).max())
print('images under the group: max |P|,|dP| =', worst)
z0 = np.load('../2026-12-29/basis_b0.npz')['c0']
for name, c in (('base0', z0), ('singular', cs)):
    z, J, _ = S.patch(c, S.sample(c, 30000, 5)); zn = np.concatenate([z[:, :3] / np.linalg.norm(z[:, :3], axis=1, keepdims=True), z[:, 3:] / np.linalg.norm(z[:, 3:], axis=1, keepdims=True)], 1)
    gp = np.linalg.norm(S.dpoly(c, zn), axis=1); print(f'{name}: degeneration score (1st pct / median of |grad P|) {np.percentile(gp, 1) / np.median(gp):.4f}, min {gp.min():.2e}')
np.save('../2027-01-02/c_singular.npy', cs)
