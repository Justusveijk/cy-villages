# The network and trainer of optimizer/small_gn.py (patch-invariant inputs, tanh, Levenberg-Marquardt on all points), as functions, so many runs share one compilation.
import time, numpy as np, jax, jax.numpy as jnp
iu = np.triu_indices(3, 1)
CP = None                                                                          # recipe matrix (10, 10): if set, the network also gets log(s/S0 + c), s = |dp|^2 (singular/PLAN.md); set before the first compilation
S0 = 1.; EX3 = np.array([m for m in __import__('itertools').product(range(4), repeat=3) if sum(m) == 3])
def sizes(w, d): return [18 if CP is None else 21] + [w]*d + [1]
def mono3(z):
    pw = jnp.stack([jnp.ones_like(z), z, z*z, z*z*z], 1); dp = jnp.stack([0*z, jnp.ones_like(z), 2*z, 3*z*z], 1); i = np.arange(3); q, d = pw[i, EX3], dp[i, EX3]
    return q.prod(1), jnp.stack([d[:, 0]*q[:, 1]*q[:, 2], q[:, 0]*d[:, 1]*q[:, 2], q[:, 0]*q[:, 1]*d[:, 2]])
def grad2(x):                                                                      # as in optimizer/small_gn.py
    a, b = x[:3] + 1j*x[6:9], x[3:6] + 1j*x[9:12]; a, b = a/jnp.sqrt(jnp.sum(jnp.abs(a)**2)), b/jnp.sqrt(jnp.sum(jnp.abs(b)**2)); ma, da = mono3(a); mb, db = mono3(b); u, v = da@(CP@mb), db@(ma@CP)
    return jnp.sum(u.real**2 + u.imag**2) + jnp.sum(v.real**2 + v.imag**2)
def init(sz, seed):                                                                # same random start as small_gn.py
    r = np.random.default_rng(seed); P = [(r.normal(size=(m, n)).astype('f4')/np.sqrt(m)*(1 if n > 1 else 0.1), r.normal(size=n).astype('f4')*(n > 1)) for m, n in zip(sz, sz[1:])]
    return np.concatenate([q.ravel() for p in P for q in p]).astype('f4')
def unflat(t, sz):
    o, k = [], 0
    for m, n in zip(sz, sz[1:]): o.append((t[k:k+m*n].reshape(m, n), t[k+m*n:k+m*n+n])); k += m*n + n
    return o
def phi(p, x):
    o = []
    for s in (0, 3):
        a, b = x[s:s+3], x[s+6:s+9]; n = a@a + b@b
        o += [(a*a + b*b)/n - 1/3, (a[iu[0]]*a[iu[1]] + b[iu[0]]*b[iu[1]])/n, (b[iu[0]]*a[iu[1]] - a[iu[0]]*b[iu[1]])/n]
    h = 2*jnp.concatenate(o)
    if CP is not None: h = jnp.concatenate([h, jnp.log(grad2(x)/S0 + jnp.array([.02, .2, 1.], 'f4'))])
    for W, b in p[:-1]: h = jnp.tanh(h@W + b)
    return (h@p[-1][0])[0]*0.1
def det3(g): return (g[0,0]*(g[1,1]*g[2,2]-g[1,2]*g[2,1]) - g[0,1]*(g[1,0]*g[2,2]-g[1,2]*g[2,0]) + g[0,2]*(g[1,0]*g[2,1]-g[1,1]*g[2,0])).real
def metric(p, x, pb, g0):
    re, im = pb.real, pb.imag; V = jnp.concatenate([jnp.concatenate([re, im], 1), jnp.concatenate([-im, re], 1)])
    H = V @ jax.vmap(lambda v: jax.jvp(jax.grad(lambda z: phi(p, z)), (x,), (v,))[1])(V).T
    return g0 + 0.25*(H[:3, :3] + H[3:, 3:] + 1j*(H[:3, 3:] - H[3:, :3]))
K = ('X', 'pb', 'fs', 'om')
class Trainer:
    def __init__(s, w=96, d=3):
        s.sz = sz = sizes(w, d); n = sum((a+1)*b for a, b in zip(sz, sz[1:])); r = lambda t, k, z: det3(metric(unflat(t, sz), *z[:3]))/(k*z[3]) - 1
        s.res = jax.jit(lambda t, k, B: jax.lax.map(lambda z: r(t, k, z), B, batch_size=1000))
        s.eig = jax.jit(lambda t, B: jax.lax.map(lambda z: jnp.linalg.eigvalsh(metric(unflat(t, sz), *z[:3])).min(), B, batch_size=1000))
        def normal(t, k, B):
            f = lambda z: jax.value_and_grad(lambda t: r(t, k, z))(t)
            def acc(c, z): q, J = jax.vmap(f)(z); return (c[0] + J.T@J, c[1] + J.T@q, c[2] + q@q), None
            N = len(B[0]); (A, g, L), _ = jax.lax.scan(acc, (jnp.zeros((n, n)), jnp.zeros(n), 0.), jax.tree.map(lambda q: q.reshape(N//1000, 1000, *q.shape[1:]), B)); return A/N, g/N, L/N
        s.normal = jax.jit(normal); s.solve = jax.jit(lambda A, g, m: jax.scipy.linalg.solve(A + m*jnp.eye(n), g, assume_a='pos'))
    def sigma(s, t, D): r = np.asarray(s.res(t, D['kappa'], tuple(D[k] for k in K))); return float(abs(r).mean()), float(np.sqrt((r**2).mean()))
    def train(s, t, TR, VA, steps, stop=0., least=0, keep=()):                              # curve of (held-out sigma) per step; stops early once sigma <= stop
        B, k = tuple(jnp.asarray(TR[q]) for q in K), TR['kappa']; t = jnp.asarray(t); m = 1e-3; c = [s.sigma(t, VA)[0]]; T = 0.; s.kept = {}
        for i in range(1, steps+1):
            t0 = time.time(); A, g, L = s.normal(t, k, B); L = float(L)
            for _ in range(8):
                new = t - s.solve(A, g, m); Ln = float((np.asarray(s.res(new, k, B))**2).mean())
                if np.isfinite(Ln) and Ln < L: t = new; m = max(m/3, 1e-9); break
                m *= 4
            T += time.time() - t0; c.append(s.sigma(t, VA)[0])
            if i in keep: s.kept[i] = np.asarray(t)
            if i >= least and c[-1] <= stop: break
        return np.asarray(t), c, T
