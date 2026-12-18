# Fixed coordinate form for bicubic recipes.
# A recipe c (100 complex coefficients of a bidegree-(3,3) polynomial p on P2 x P2) and g.c, the
# coefficients of p(A x, B y) for invertible 3x3 A, B, describe the same Calabi-Yau threefold.
# align(c, ref) finds the coordinate change (A, B) that brings c as close as possible to ref
# (distance on unit-normalised recipes, modulo overall phase) and returns the aligned recipe.
# That is the "fixed coordinate form" relative to a village centre: apply it before routing,
# zero-shot evaluation or fine-tuning.
import itertools, numpy as np
from scipy.optimize import minimize
from scipy.linalg import expm

def deg3(n): return [m for m in itertools.product(range(4), repeat=n) if sum(m) == 3]
MONOMIALS = np.array([a + b for a in deg3(3) for b in deg3(3)], dtype=np.int64)

_rng = np.random.default_rng(12345)
_NP = 400
_X = _rng.normal(size=(_NP, 3)) + 1j * _rng.normal(size=(_NP, 3))
_Y = _rng.normal(size=(_NP, 3)) + 1j * _rng.normal(size=(_NP, 3))

def mono_matrix(X, Y):
    Z = np.concatenate([X, Y], axis=1)                      # (N, 6)
    return np.prod(Z[:, None, :] ** MONOMIALS[None, :, :], axis=2)   # (N, 100)

_M0 = mono_matrix(_X, _Y)
_PINV = np.linalg.pinv(_M0)

def act(c, A, B):
    """Coefficients of p(A x, B y), where p has coefficients c."""
    return _PINV @ (mono_matrix(_X @ A.T, _Y @ B.T) @ c)

def unit(c): return c / np.linalg.norm(c)

def dist(c, ref):
    """Euclidean distance of unit recipes modulo overall phase (closed form)."""
    c, ref = unit(c), unit(ref)
    return float(np.sqrt(max(0.0, 2 - 2 * abs(np.vdot(ref, c)))))

def _unpack(p):
    z = p[:18] + 1j * p[18:]
    return np.eye(3) + z[:9].reshape(3, 3), np.eye(3) + z[9:].reshape(3, 3)

def _herm(v):
    H = np.zeros((3, 3), complex); iu = np.triu_indices(3, 1)
    H[np.diag_indices(3)] = v[:3]; H[iu] = v[3:6] + 1j * v[6:9]; H[(iu[1], iu[0])] = v[3:6] - 1j * v[6:9]
    return H
def _unpack_u(p):
    return expm(1j * _herm(p[:9])), expm(1j * _herm(p[9:]))

def align(c, ref, restarts=1, seed=0, tol=1e-12, group='GL'):
    """Return (aligned recipe with phase fixed to ref, A, B, dist_before, dist_after).
    group='GL': any coordinate change (A, B in GL3 x GL3).
    group='U' : only unitary A, B. These keep the Fubini-Study reference metric fixed, so a network
                that learns a correction to Fubini-Study faces exactly the same task after alignment."""
    ref = unit(ref); c = unit(c)
    unpack, npar = (_unpack, 36) if group == 'GL' else (_unpack_u, 18)
    def loss(p):
        A, B = unpack(p)
        g = act(c, A, B); n = np.linalg.norm(g)
        return 1.0 - (abs(np.vdot(ref, g)) / n) ** 2
    best = None
    rs = np.random.default_rng(seed)
    for k in range(restarts):
        p0 = np.zeros(npar) if k == 0 else 0.05 * rs.normal(size=npar)
        r = minimize(loss, p0, method='L-BFGS-B', options=dict(maxiter=2000, ftol=tol, gtol=1e-10))
        if best is None or r.fun < best.fun: best = r
    A, B = unpack(best.x)
    g = unit(act(c, A, B))
    g = g * np.exp(-1j * np.angle(np.vdot(ref, g)))          # fix overall phase to ref
    return g, A, B, dist(c, ref), dist(g, ref)

def gauge_tangent(c):
    """100 x 18 complex matrix: first-order change of c under A = I + E_ij, B = I + E_kl."""
    T = []
    for k in range(18):
        p = np.zeros(36); p[k] = 1e-6
        A, B = _unpack(p)
        T.append((act(c, A, B) - c) / 1e-6)
    return np.array(T).T

def random_gauge(delta, seed):
    """Random coordinate change of size delta: A = I + delta*M/|M|, same for B."""
    r = np.random.default_rng(seed)
    def one():
        M = r.normal(size=(3, 3)) + 1j * r.normal(size=(3, 3)); return np.eye(3) + delta * M / np.linalg.norm(M)
    return one(), one()
