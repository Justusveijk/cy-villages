# A second kind of metric: one hidden layer of tanh units on the four unit spheres, averaged over Gamma and complex conjugation, Levenberg-Marquardt.
# python nets.py <shape> <units> <points> <seconds> <seed>   -> results/net_<shape>_<units>.npz
import sys, time, functools, numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
SG = np.array([[a*c, a*b, c] for a in (1, -1) for c in (1, -1) for b in (1, -1)])          # images of (n1, n2, n3): g1 (-,-,+), swap (+,-,-), conjugation n2 -> -n2
SG = np.unique(np.array([[g1*1, g1*sw*cj, sw] for g1 in (1, -1) for sw in (1, -1) for cj in (1, -1)]), axis=0)
def feats(x, xp):                                            # n(N,4,3), d_i n
    p = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]); return np.einsum('nia,sab,nib->nis', x.conj(), p, x).real, np.einsum('nia,sab,nib->nis', x.conj(), p, xp)
def hpt(th, n, dn):                                          # ambient d_i dbar_j phi at one point; d dbar n = -2 n on the unit sphere
    W, b, a = th; H = 0
    for s in jnp.array(SG):
        u = jnp.tanh(jnp.einsum('mis,is->m', W, n*s) + b); du = jnp.einsum('mis,is->mi', W, dn*s); t1 = 1-u*u; t2 = -2*u*t1
        H = H + jnp.einsum('m,mi,mj->ij', a*t2, du, du.conj()) + jnp.diag(jnp.einsum('m,mis,is->i', a*t1, W, -2*n*s))
    return H/len(SG)
def hess(f, P):
    z = np.load(f); th = tuple(jnp.array(z[k]) for k in 'Wba'); n, dn = feats(P.x, P.xp); g = jax.jit(jax.vmap(hpt, (None, 0, 0))); return np.concatenate([np.array(g(th, n[i:i+2000], dn[i:i+2000])) for i in range(0, P.N, 2000)])
if __name__ == '__main__':
    import tq, solve as s
    sh, m, N, T, seed = map(int, sys.argv[1:6]); C = tq.poly_generic() if sh == 1 else tq.poly_sym(); P, V = tq.Points(C, N, 20), tq.Points(C, 16000, 99); n, dn = feats(P.x, P.xp)
    r = np.random.default_rng(seed); th = (jnp.array(r.normal(size=(m, 4, 3))*.7), jnp.array(r.normal(size=m)*.5), jnp.array(r.normal(size=m)*1e-2)); q, un = jax.flatten_util.ravel_pytree(th) if hasattr(jax, 'flatten_util') else __import__('jax.flatten_util').flatten_util.ravel_pytree(th)
    def res(q, n, dn, B, om): H = hpt(un(q), n, dn) + jnp.eye(4); G = jnp.einsum('ia,ij,jb->ab', B, H, B.conj()); return (jnp.linalg.det(G).real - om)/jnp.sqrt(om)
    ch = [tuple(jnp.array(t[i:i+1000]) for t in (n, dn, P.B, P.om)) for i in range(0, P.N, 1000)]
    R = jax.jit(jax.vmap(res, (None, 0, 0, 0, 0)))
    @jax.jit
    def NE(q, *a): J, f = jax.vmap(jax.grad(res), (None, 0, 0, 0, 0))(q, *a), R(q, *a); return J.T@J, J.T@f, (f*f).sum()
    lam = 1e-2; t = time.time(); k = 0
    while time.time()-t < T:
        A, b, L = [sum(z) for z in zip(*[NE(q, *c) for c in ch])]; D = jnp.diag(jnp.diag(A)+1e-9*jnp.diag(A).mean()); L0 = float(L)
        for _ in range(8):
            q2 = q - jnp.linalg.solve(A+lam*D, b); l2 = float(sum((R(q2, *c)**2).sum() for c in ch))
            if l2 < L: q = q2; lam = max(lam/4, 1e-9); break
            lam *= 5
        k += 1
        if l2 > L0*(1-1e-4): break
    W, b, a = un(q); f = f'results/net_{sh}_{m}.npz'; np.savez(f, W=W, b=b, a=a)
    print(f'shape {sh} net {m} params {len(q)} steps {k} loss {l2/P.N:.2e} fresh points:', {k: round(float(v), 4) for k, v in s.sigma(V, hess(f, V)).items()}, round(time.time()-t), 's', flush=True)
