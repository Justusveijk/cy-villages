# Bicubic geometry in numpy: recipes, points, pullbacks, Fubini-Study metric, kappa. Same conventions as scripts/convergence.py and cymetric.
# Half the random lines lie in each P2, so the points follow the Fubini-Study volume exactly and kappa = 1/E[Omega^2/det g_FS] (no fitted constant).
import itertools, numpy as np
E3 = np.array([m for m in itertools.product(range(4), repeat=3) if sum(m) == 3])
SEED = {'A': 0, 'B': 1, 'C': 2, 'D': 3}; I3 = np.arange(3)
def recipe(seed):
    rng = np.random.default_rng(seed); c = rng.normal(size=100) + 1j*rng.normal(size=100); return c/np.linalg.norm(c)
unit = lambda c: c/np.linalg.norm(c)
def align(b, a): s = np.vdot(b, a); return b*s/abs(s)                             # turn the phase of b towards a
def dist(a, b): return float(np.linalg.norm(align(unit(b), unit(a)) - unit(a)))   # README's recipe distance
def between(a, b, t): return unit((1-t)*a + t*align(b, a))
def mono(z):                                                                       # the 10 cubics of z (n,3), gradient (n,3,10), second derivatives (n,3,3,10)
    pw = np.stack([z**j for j in range(4)], 2); q = pw[:, I3, E3]                  # (n,10,3)
    d1 = np.stack([0*z, 1+0*z, 2*z, 3*z**2], 2)[:, I3, E3]; d2 = np.stack([0*z, 0*z, 2+0*z, 6*z], 2)[:, I3, E3]
    pick = lambda i, j: np.prod([(d2 if i == j == k else d1 if k in (i, j) else q)[:, :, k] for k in range(3)], 0)
    return q.prod(2), np.stack([pick(i, None) for i in range(3)], 1), np.stack([np.stack([pick(i, j) for j in range(3)], 1) for i in range(3)], 1)
def grads(z, c):
    C = c.reshape(10, 10); (a, da, _), (b, db, _) = mono(z[:, :3]), mono(z[:, 3:])
    return np.concatenate([np.einsum('nia,na->ni', da, b@C.T), np.einsum('na,nia->ni', a@C, db)], 1)
def lines(c, n, rng):
    C = c.reshape(10, 10); g = lambda: rng.normal(size=(n//2, 3)) + 1j*rng.normal(size=(n//2, 3)); o = []; w = np.exp(2j*np.pi*np.arange(4)/4); cub = lambda z: np.prod(np.stack([z**j for j in range(4)], 2)[:, I3, E3], 2)
    for f in (0, 1):
        a, b, d = g(), g(), g(); K = cub(b)@(C.T if f == 0 else C)                 # the polynomial restricted to the moving factor
        k = np.fft.fft(np.stack([(cub(a + t*d)*K).sum(1) for t in w], 1), axis=1)/4
        M = np.zeros((n//2, 3, 3), complex); M[:, 1, 0] = M[:, 2, 1] = 1; M[:, :, 2] = -k[:, :3]/k[:, 3:]
        for r in np.linalg.eigvals(M).T: m = a + r[:, None]*d; o.append(np.concatenate([m, b] if f == 0 else [b, m], 1))
    z = np.concatenate(o); i = np.arange(len(z))
    for s in (0, 3): z[:, s:s+3] /= z[i, s + abs(z[:, s:s+3]).argmax(1)][:, None]
    return z[rng.permutation(len(z))]
def pullback(z, c):
    N = len(z); i = np.arange(N); g = grads(z, c); m = np.ones((N, 6), bool); m[i, abs(z[:, :3]).argmax(1)] = 0; m[i, 3 + abs(z[:, 3:]).argmax(1)] = 0
    el = np.where(m, abs(g), -1).argmax(1); m[i, el] = 0; free = np.nonzero(m)[1].reshape(N, 3); J = np.zeros((N, 3, 6), complex)
    for a in range(3): J[i, a, free[:, a]] = 1; J[i, a, el] = -g[i, free[:, a]]/g[i, el]
    return J, g, el, free
def fs(z, J):
    G = np.zeros((len(z), 6, 6), complex)
    for s in (0, 3):
        q = z[:, s:s+3]; k = (abs(q)**2).sum(1)[:, None, None]; G[:, s:s+3, s:s+3] = (k*np.eye(3) - np.einsum('ni,nj->nij', q.conj(), q))/k**2/np.pi
    return np.einsum('nai,nij,nbj->nab', J, G, J.conj())
def points(c, n, rng): return arrays(lines(c, n//3 + 3, rng)[:n], c)
def arrays(z, c):                                                                  # float32 arrays in the layout of optimizer/small_gn.py
    J, g, el, _ = pullback(z, c); F = fs(z, J)
    return dict(X=np.concatenate([z.real, z.imag], 1).astype('f4'), pb=J.astype('c8'), fs=F.astype('c8'), om=(1/abs(g[np.arange(len(z)), el])**2).astype('f4'))
def kappa(c, n, rng):                                                              # value and standard error (from 20 independent batches of lines)
    m = []
    for _ in range(20): p = points(c, n//20, rng); m.append((p['om']/np.linalg.det(p['fs']).real).mean())
    m = np.array(m); return 1/m.mean(), m.std(ddof=1)/20**.5/m.mean()**2
def gauge(c):                                                                      # orthonormal basis of the coordinate changes gl(3)+gl(3) acting on c (17 complex directions, scale included)
    C = c.reshape(10, 10); ix = {tuple(e): k for k, e in enumerate(E3)}; cols = []
    for i in range(3):
        for j in range(3):
            T = np.zeros((10, 10))
            for k, e in enumerate(E3):
                if e[i]: f = e.copy(); f[i] -= 1; f[j] += 1; T[ix[tuple(f)], k] = e[i]
            cols += [(T@C).ravel(), (C@T.T).ravel()]
    U, s, _ = np.linalg.svd(np.array(cols).T, full_matrices=False); return U[:, s > 1e-8*s[0]]
def size2(z, c):                                                                   # |dp|^2 in the Fubini-Study metric, scale-free
    G = grads(z, c); a = (abs(z[:, :3])**2).sum(1), (abs(z[:, 3:])**2).sum(1); return (a[0]*(abs(G[:, :3])**2).sum(1) + a[1]*(abs(G[:, 3:])**2).sum(1))/(a[0]*a[1])**3
def tail(c, n, pool, rng):                                                         # n points from the 15% with the smallest |dp|^2 of a pool, evenly spread in log(rank)
    Z, R = [], []
    for _ in range(max(1, pool//200000)): z = lines(c, min(pool, 200000)//3, rng); r = size2(z, c); k = r < np.quantile(r, .16); Z.append(z[k]); R.append(r[k])
    z, r = np.concatenate(Z), np.concatenate(R); z = z[np.argsort(r)][:int(.15*pool)]; m = n
    while len(i := np.unique(np.geomspace(1, len(z), m).astype(int)) - 1) < n: m = int(m*1.05) + 1
    return z[np.random.default_rng(0).permutation(i)[:n]]
