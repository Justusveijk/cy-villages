# Night 14 correction to night 13: find the group that inv_basis(a) is really invariant under, and redo
# the freeness check on that group's fixed points. See research-log/2026-12-29/LOG.md.
import itertools, numpy as np, z3z3 as Z, bicubic_sampler as S
mp = np.linalg.matrix_power
def elem(p, q, r): return mp(Z.SH, p) @ mp(Z.CL(1), q), mp(Z.SH, p) @ mp(Z.CL(1), r)
def group(a, rng):
    """All (Mx, My) of the form (S^p Cx^q, S^p Cy^r) that leave inv_basis(a) polynomials invariant (up to scale)."""
    Bv = Z.inv_basis(a); z = rng.normal(size=(40, 6)) + 1j * rng.normal(size=(40, 6)); G = []
    cs = [Bv @ (rng.normal(size=12) + 1j * rng.normal(size=12)) for _ in range(3)]
    for p, q, r in itertools.product(range(3), repeat=3):
        Mx, My = elem(p, q, r); zz = np.concatenate([z[:, :3] @ Mx.T, z[:, 3:] @ My.T], 1)
        if all(np.ptp(np.abs(S.poly(c, zz) / S.poly(c, z))) < 1e-8 for c in cs): G.append((p, q, r))
    return G
if __name__ == '__main__':
    rng = np.random.default_rng(0)
    for a in (1, 2):
        G = group(a, rng); print(f'a={a}: invariance group (p,q,r) = {G}')
        Bv = Z.inv_basis(a); Ps = [Bv @ (rng.normal(size=12) + 1j * rng.normal(size=12)) for _ in range(5)]
        Ps = [p / np.linalg.norm(p) for p in Ps]; worst, nfix = np.inf, 0
        for g in G:
            if g == (0, 0, 0): continue
            Mx, My = elem(*g); ex, vx = np.linalg.eig(Mx); ey, vy = np.linalg.eig(My)
            assert len(set(np.round(ex, 6))) == 3 and len(set(np.round(ey, 6))) == 3
            for i in range(3):
                for j in range(3):
                    zf = np.concatenate([vx[:, i] / np.linalg.norm(vx[:, i]), vy[:, j] / np.linalg.norm(vy[:, j])])[None]
                    # check it really is a fixed point projectively
                    assert np.allclose(np.cross(Mx @ zf[0, :3], zf[0, :3]), 0) and np.allclose(np.cross(My @ zf[0, 3:], zf[0, 3:]), 0)
                    nfix += 1; worst = min(worst, min(abs(S.poly(c, zf)[0]) for c in Ps))
        print(f'a={a}: {nfix} fixed points of the true group; min |P| over 5 invariant P = {worst:.3e}')
