# The (2,4) hypersurface in P1 x P3: h11 = 2, h21 = 86, 3 x 35 = 105 coefficients. Recipes as in scripts/convergence.py (base + eps * noise, unit norm).
# Villages P and Q are two random centres. Shape names: r{eps}_{i}; r0_0 is the centre.
import itertools, numpy as np
def expo(n, d): return [m for m in itertools.product(range(d+1), repeat=n) if sum(m) == d]
E1, E3 = np.array(expo(2, 2)), np.array(expo(4, 4))
MONOMIALS = np.array([list(a) + list(b) for a in E1 for b in E3], dtype=np.int64)
AMBIENT, KMODULI, SEED = np.array([1, 3]), np.ones(2), {'P': 4, 'Q': 5}
def recipe(seed, base=None, eps=0.0):
    rng = np.random.default_rng(seed); c = rng.normal(size=105) + 1j*rng.normal(size=105); c /= np.linalg.norm(c)
    if base is not None: c = base + eps*c; c /= np.linalg.norm(c)
    return c
def coeffs(village, name):
    eps, i = map(float, name[1:].split('_')); b = recipe(SEED[village]); return b if eps == 0 else recipe(500 + 10*SEED[village] + int(i), b, eps)
def grad2(X, coef):                               # |dp|^2 of the shape's own polynomial at each point; numpy twin of grad2 in optimizer/small_gn.py
    C = coef.reshape(3, 35); o = []
    for k in range(0, len(X), 10000):
        x = X[k:k+10000].astype('f8'); r = []
        for s, n, E in ((0, 2, E1), (2, 4, E3)):
            z = x[:, s:s+n] + 1j*x[:, 6+s:6+s+n]; z = z/np.linalg.norm(z, axis=1, keepdims=True); d = E[0].sum()
            pw = np.stack([z**j for j in range(d+1)], 2); dp = np.stack([0*z] + [j*z**(j-1) for j in range(1, d+1)], 2); q, e = pw[:, np.arange(n), E], dp[:, np.arange(n), E]
            r.append((q.prod(2), np.stack([np.prod([e[:, :, l] if l == j else q[:, :, l] for l in range(n)], 0) for j in range(n)], 1)))
        (ma, da), (mb, db) = r; g = np.concatenate([np.einsum('nia,na->ni', da, mb@C.T), np.einsum('na,nia->ni', ma@C, db)], 1); o.append((abs(g)**2).sum(1))
    return np.concatenate(o)
