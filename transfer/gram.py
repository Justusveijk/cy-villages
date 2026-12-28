# The village as an ellipsoid: G_ij = mean over the shape of L_i L_j, with L_d the first-order error of the village's network on the shape c + eps*d. See PLAN.md.
import numpy as np, jax, jax.numpy as jnp, geo, gn
def slopes(sz):                                                                    # derivative of log(det g/|Omega|^2) by the eliminated coordinate and by the gradient of p
    def F(t, q, g, ze, el, free):                                                  # q = 12 real coordinates, g = (re, im) of dp/dz, ze = shift of the eliminated coordinate
        q = q.at[el].add(ze[0]).at[el+6].add(ze[1]); gc = g[:6] + 1j*g[6:]; J = jnp.zeros((3, 6), 'c8').at[jnp.arange(3), free].set(1).at[:, el].set(-gc[free]/gc[el]); G = jnp.zeros((6, 6), 'c8')
        for s in (0, 3):
            z = q[s:s+3] + 1j*q[s+6:s+9]; k = (z.real**2 + z.imag**2).sum(); G = G.at[s:s+3, s:s+3].set((k*jnp.eye(3) - jnp.outer(z.conj(), z))/k**2/np.pi)
        return jnp.log(gn.det3(gn.metric(gn.unflat(t, sz), q, J, J@G@J.conj().T))) + jnp.log(gc[el].real**2 + gc[el].imag**2)
    f = jax.grad(F, (2, 3)); return jax.jit(lambda t, B: jax.lax.map(lambda b: f(t, b[0], b[1], jnp.zeros(2), b[2], b[3]), B, batch_size=500))
def fields(t, sz, c, n, rng, _f={}):                                               # L (points x 200): columns are the real, then the imaginary coefficient directions
    z = geo.lines(c, n//3 + 3, rng)[:n]; J, g, el, free = geo.pullback(z, c); C = c.reshape(10, 10); i = np.arange(n); key = tuple(sz)
    if key not in _f: _f[key] = slopes(sz)
    r = lambda x: jnp.asarray(np.concatenate([x.real, x.imag], 1).astype('f4')); dg, dz = [np.asarray(x, 'f8') for x in _f[key](jnp.asarray(t), (r(z), r(g), jnp.asarray(el), jnp.asarray(free)))]
    dg = dg[:, :6] - 1j*dg[:, 6:]; dz = dz[:, 0] - 1j*dz[:, 1]                     # dF = Re(dg . delta g + dz delta z)
    (a, da, ha), (b, db, hb) = geo.mono(z[:, :3]), geo.mono(z[:, 3:]); L = np.zeros((n, 100), complex)
    mon = np.einsum('na,nb->nab', a, b).reshape(n, 100); dm = np.concatenate([np.einsum('nia,nb->niab', da, b), np.einsum('na,nib->niab', a, db)], 1).reshape(n, 6, 100)
    H = np.zeros((n, 6, 6), complex); H[:, :3, :3] = np.einsum('nija,ab,nb->nij', ha, C, b, optimize=True); H[:, 3:, 3:] = np.einsum('na,ab,nijb->nij', a, C, hb, optimize=True)
    H[:, :3, 3:] = np.einsum('nia,ab,njb->nij', da, C, db, optimize=True); H[:, 3:, :3] = H[:, :3, 3:].transpose(0, 2, 1)
    ze = -mon/g[i, el][:, None]                                                    # the point follows the shape along its eliminated coordinate
    M = np.einsum('ni,nia->na', dg, dm) + ((dg*H[i, :, el]).sum(1) + dz)[:, None]*ze
    L = np.concatenate([M.real, -M.imag], 1); w = 1/abs(g[i, el])**2/np.linalg.det(geo.fs(z, J)).real
    return L - (w@L)/w.sum()                                                       # the volume is topological, so the weighted mean change is zero; this fixes the change of kappa
def real(d): return np.concatenate([d.real, d.imag])
def cplx(v): return v[:100] + 1j*v[100:]
def true_basis(c):                                                                 # orthonormal real basis (200 x 166) of directions that are not coordinate changes
    Q = geo.gauge(c); Q = np.concatenate([np.stack([real(q) for q in Q.T], 1), np.stack([real(1j*q) for q in Q.T], 1)], 1)
    U, s, _ = np.linalg.svd(np.eye(200) - Q@Q.T); return U[:, s > .5]
def spectrum(L, B):
    A = L@B; w, V = np.linalg.eigh(A.T@A/len(A)); return w[::-1], (B@V)[:, ::-1]
dim = lambda w: w.sum()**2/(w**2).sum()
