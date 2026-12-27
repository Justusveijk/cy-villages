# Harmonic forms for a given metric by least squares, and the numbers that follow from them.
import numpy as np, jax, jax.numpy as jnp, geo, forms, exact, gn
NQ = 11
def setup(c, blocks):                                                              # blocks (kx, ky, quantile of r, power)
    z = geo.lines(c, 3000, np.random.default_rng(5)); C, Q = c.reshape(10, 10), forms.deformations(c).T.reshape(-1, 10, 10)
    r = jax.vmap(lambda z: forms.singular(*(lambda o: (o['u'], o['u'].conj(), C, o['ix'], o['iy']))(forms.one(z, C, Q))).real)(z)
    return C, Q, [forms.orbits(a, b) for a, b, _, _ in blocks], [(a, b, float(jnp.quantile(r, q)), j) for a, b, q, j in blocks]
def white(X, g): L = jnp.linalg.cholesky(g); Li = jnp.linalg.inv(L); return jnp.einsum('ak,mab,lb->mkl', L, X, Li.conj())      # |eta|^2_g = sum |white(eta)|^2
def metric(th, z, o):                                                              # th None: Fubini-Study, else network weights (gn.py)
    if th is None: return o['fs']
    P = gn.unflat(th, SZ); x = jnp.concatenate([z.real, z.imag], 1); return jax.vmap(lambda x, J, g: gn.metric(P, x, J, g))(x, o['J6'], o['fs'])
SZ = gn.sizes(96, 3)
class Forms:
    def __init__(s, c, blocks, nb=500, cut=1e-6):
        s.S = S = setup(c, blocks); s.nb, s.cut, s.c = nb, cut, c
        des = lambda z: jax.vmap(lambda z: forms.design(z, *S))(z); s.des = jax.jit(lambda z: (lambda X, Y, o: (X, Y, {k: o[k] for k in ('fs', 'om', 'J6')}))(*des(z)))
        def vols(th, z, h, o): g = metric(th, z, o); e = jnp.linalg.eigvalsh(g)[:, 0]; g = jnp.where((e > 0)[:, None, None], g, o['fs']); d0 = jnp.linalg.det(o['fs']).real; return g, h*o['om']/d0, h*jnp.linalg.det(g).real/d0, e          # untrained metric at points where g is not positive; they are counted
        def U(X, g): return jax.vmap(white)(X, g).transpose(0, 2, 3, 1).reshape(9*len(X), -1).astype(jnp.complex64)
        def gram(th, z, h, X, o): g, w, v, _ = vols(th, z, h, o); u = U(X, g); n = lambda q: (u.conj().T*jnp.repeat(q, 9).astype('f4'))@u; return n(w), n(v)
        def score(th, T, z, h, X, o):                                              # K with volume Omega and volume g, the two volumes, for coefficients T[0], T[1]
            g, w, v, e = vols(th, z, h, o); f = lambda T, q: (lambda E: jnp.einsum('n,nakl,nbkl->ab', q, E, E.conj()))(jax.vmap(white)(jnp.einsum('nmab,mq->nqab', X, T), g))
            return f(T[0], w), f(T[1], v), w.sum(), v.sum(), e, v/w, w
        s.gram, s.score = jax.jit(gram), jax.jit(score)
        def topo(T, z, h):                                                         # exact.py's integrals with corrected representatives: same answer for any T, less noise when T is nearly harmonic
            X, Y, o = des(z); E = jnp.einsum('nmab,mq->nqab', X, T); A = Y@T; w = h*o['om']/jnp.linalg.det(o['fs']).real; m = lambda e, *a: jnp.einsum(e, *a, optimize=True)/len(z)
            return m('n->', w), m('n,na->a', w, A), m('n,na,nb->ab', w, A, A.conj()) - m('n,naij,nbji->ab', w, E, E.conj()), m('n,nabc->abc', w, jax.vmap(exact.polar)(E))
        s.topo = jax.jit(topo)
    def batches(s, n, seed): z, h = forms.sample(s.c, n, np.random.default_rng(seed)); return [(z[i:i+s.nb], h[i:i+s.nb]) for i in range(0, n//s.nb*s.nb, s.nb)]
    def fit(s, ths, n, seed):                                                      # per metric: (T for volume Omega, T for volume g)
        G = [0]*len(ths)
        for z, h in s.batches(n, seed):
            X, _, o = s.des(z)
            for i, t in enumerate(ths): G[i] = G[i] + np.array([np.asarray(q) for q in s.gram(t, z, h, X, o)]).astype(complex)
        return [np.array([solve(g, s.cut) for g in q]) for q in G]
    def evaluate(s, ths, Ts, n, seed, groups=20):                                  # fresh points; per metric arrays over groups of batches (KOmega, Kg, VOmega, Vg), smallest eigenvalue, sigma
        R = [[] for _ in ths]
        for z, h in s.batches(n, seed):
            X, _, o = s.des(z); [R[i].append([np.asarray(q) for q in s.score(t, Ts[i], z, h, X, o)]) for i, t in enumerate(ths)]
        out = []; groups = min(groups, len(R[0]))
        for r in R:
            a = [np.array(q) for q in zip(*r)]; w, x = a[6].ravel(), a[5].ravel(); x = x/((x*w).sum()/w.sum())      # sigma weighted by the Omega volume
            out.append(([q.reshape(groups, -1, *q.shape[1:]).mean(1) for q in a[:4]], float(a[4].min()), int((a[4] <= 0).sum()), float((w*abs(x - 1)).sum()/w.sum())))
        return out
    def exact(s, T, n, seed, groups=20):
        B = [[np.asarray(q) for q in s.topo(T, z, h)] for z, h in s.batches(n, seed)]; groups = min(groups, len(B)); return [np.array(q).reshape(groups, -1, *np.shape(q[0])).mean(1) for q in zip(*B)]
def solve(G, cut):                                                                 # best exact pieces: coefficients T (columns = 11 corrected forms), eigenvalue cut after scaling
    A, b = G[NQ:, NQ:], G[NQ:, :NQ]; d = 1/np.sqrt(np.diag(A).real + 1e-300); w, U = np.linalg.eigh(A*np.outer(d, d)); k = w > cut*w[-1]
    x = -d[:, None]*(U[:, k]@((U[:, k].conj().T@(d[:, None]*b))/w[k][:, None])); return np.concatenate([np.eye(NQ), x])
