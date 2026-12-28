# Night 13: build and verify the freely acting Z3xZ3 on the bicubic. See research-log/2026-12-28/PLAN.md.
import itertools, numpy as np
import bicubic_sampler as S
w = np.exp(2j * np.pi / 3)
MON = S.MON
def act(g, mon_exps=MON):
    """Return (perm, phase): g maps monomial m to phase * monomial perm[m]. g = (shift s, clock exps)."""
    s, a = g
    idx = {tuple(m): k for k, m in enumerate(mon_exps.tolist())}
    perm, ph = [], []
    for m in mon_exps:
        x, y = m[:3], m[3:]
        # shift: x_i -> x_{i+s} means monomial prod x_i^{m_i} -> prod x_{i+s}^{m_i}
        nx = [x[(i - s) % 3] for i in range(3)]; ny = [y[(i - s) % 3] for i in range(3)]
        phase = w ** (sum(i * x[i] for i in range(3)) + a * sum(i * y[i] for i in range(3)))
        perm.append(idx[tuple(nx + ny)]); ph.append(phase)
    return np.array(perm), np.array(ph)

def matrix(g):
    perm, ph = act(g); M = np.zeros((100, 100), complex)
    for k in range(100): M[perm[k], k] = ph[k]
    return M

for a in (1, 2):
    g1 = matrix((1, 0)); g2 = matrix((0, a)) if False else None
    # clock alone: phases only
    _, ph = act((0, a)); G2 = np.diag(ph); G1 = matrix((1, 0))
    print(f'--- candidate a={a}: commute? {np.allclose(G1 @ G2, G2 @ G1)}')
    for c1 in range(3):
        for c2 in range(3):
            # sector: G1 v = w^c1 v, G2 v = w^c2 v
            P = np.eye(100) * 0
            P1 = sum((w ** (-c1 * k)) * np.linalg.matrix_power(G1, k) for k in range(3)) / 3
            P2 = sum((w ** (-c2 * k)) * np.linalg.matrix_power(G2, k) for k in range(3)) / 3
            Pr = P1 @ P2; D = int(round(np.trace(Pr).real))
            if D: print(f'  sector ({c1},{c2}): dimension {D} -> h21 {D-1}')

def inv_basis(a):
    _, ph = act((0, a)); G2 = np.diag(ph); G1 = matrix((1, 0))
    Pr = (sum(np.linalg.matrix_power(G1, k) for k in range(3)) / 3) @ (sum(np.linalg.matrix_power(G2, k) for k in range(3)) / 3)
    U, s, _ = np.linalg.svd(Pr); return U[:, :int(round(s.sum()))]
SH = np.roll(np.eye(3), 1, axis=0)                      # x_i -> x_{i+1} as a matrix on coordinates
def CL(a): return np.diag(w ** (a * np.arange(3)))
if __name__ == '__main__':
    rng = np.random.default_rng(0)
    for a in (1, 2):
        Bv = inv_basis(a); worst = np.inf; nfix = 0
        Ps = [Bv @ (rng.normal(size=Bv.shape[1]) + 1j * rng.normal(size=Bv.shape[1])) for _ in range(5)]
        Ps = [p / np.linalg.norm(p) for p in Ps]
        for p_, q_ in itertools.product(range(3), repeat=2):
            if (p_, q_) == (0, 0): continue
            Mx = np.linalg.matrix_power(SH, p_) @ np.linalg.matrix_power(CL(1), q_)
            My = np.linalg.matrix_power(SH, p_) @ np.linalg.matrix_power(CL(a), q_)
            ex, vx = np.linalg.eig(Mx); ey, vy = np.linalg.eig(My)
            assert len(set(np.round(ex, 6))) == 3 and len(set(np.round(ey, 6))) == 3   # isolated fixed points
            for i in range(3):
                for j in range(3):
                    z = np.concatenate([vx[:, i] / np.linalg.norm(vx[:, i]), vy[:, j] / np.linalg.norm(vy[:, j])])[None]
                    nfix += 1; worst = min(worst, min(abs(S.poly(c, z)[0]) for c in Ps))
        # smoothness spot check on one random invariant X
        c = Ps[0]; z, J, om2 = S.patch(c, S.sample(c, 20000, 3))
        dmin = np.abs(S.dpoly(c, z)).max(1).min()
        print(f'a={a}: {nfix} fixed points checked; min |P| there over 5 invariant P = {worst:.3e}; min max|dP| on X = {dmin:.3e}')
