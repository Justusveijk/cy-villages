# Yukawa couplings on the Z3 x Z3 symmetric bicubic. Exact route (no metric) and the pieces for the metric route. Double precision jax.
# At a point: patch coordinates u (4), the smooth normal field n with n.dp = 1, tangent frame (3 free coordinates). A shape change q moves points by -q n, so
#   eta_q = dbar(-q n)   (T-valued (0,1)-form)      A_q = -d_i(q n^i)   (the (3,0) part of dOmega/dq, as a multiple of Omega)
import itertools, numpy as np, jax, jax.numpy as jnp, geo
jax.config.update('jax_enable_x64', True)
E3 = geo.E3; IX = {tuple(e): k for k, e in enumerate(E3)}; EJ = jnp.asarray(E3)
def invariants():                                                                  # the 12 invariant sums, columns of a (100, 12) matrix; the first is x1x2x3 y1y2y3
    seen, cols = set(), []
    for a, b in sorted(itertools.product(map(tuple, E3), repeat=2), key=lambda m: (max(m[0]) + max(m[1]), m)):
        if (a[1] + 2*a[2] + b[1] + 2*b[2]) % 3 or (a, b) in seen: continue
        orb = {(tuple(np.roll(a, k)), tuple(np.roll(b, k))) for k in range(3)}; seen |= orb; v = np.zeros(100)
        for s, t in orb: v[10*IX[tuple(map(int, s))] + IX[tuple(map(int, t))]] = 1/len(orb)**.5
        cols.append(v)
    return np.array(cols).T
S12 = invariants()
def recipe(seed): r = np.random.default_rng(1000 + seed); return geo.unit(S12@(r.normal(size=12) + 1j*r.normal(size=12)))
def neighbour(c, d, seed):                                                         # random invariant direction, recipe distance d
    r = np.random.default_rng(2000 + seed); v = S12@(r.normal(size=12) + 1j*r.normal(size=12)); v = geo.unit(v - c*np.vdot(c, v)); a = 2*np.arcsin(d/2); return np.cos(a)*c + np.sin(a)*v
def deformations(c):                                                               # H first, then 10 more, all orthogonal to c, together spanning the 11 shape changes
    P = np.eye(12) - np.outer(S12.T@c, (S12.T@c).conj()); return S12@P[:, :11]
def cub(x): pw = jnp.stack([jnp.ones_like(x), x, x*x, x*x*x]); return jnp.prod(pw[EJ, jnp.arange(3)], 1)
def full(u, ix, iy):                                                               # patch coordinates -> homogeneous, 1 at positions ix, iy
    put = lambda v, i: jnp.where(jnp.arange(3) == i, 1., jnp.where(jnp.arange(3) < i, jnp.append(v, 0.), jnp.concatenate([jnp.zeros(1), v]))); return put(u[:2], ix), put(u[2:], iy)
def poly(u, C, ix, iy): x, y = full(u, ix, iy); return cub(x)@C@cub(y)
def normal(u, ub, C, ix, iy):                                                      # u and its conjugate as independent variables
    dp = jax.grad(lambda v: poly(v, C, ix, iy), holomorphic=True)(u); db = jax.grad(lambda v: poly(v, C.conj(), ix, iy), holomorphic=True)(ub); o = []
    for s in (slice(0, 2), slice(2, 4)): a, b, g = u[s], ub[s], db[s]; o.append((1 + a@b)*(g + a*(b@g)))   # inverse Fubini-Study metric times conj(dp)
    w = jnp.concatenate(o); return w/(w@dp)
def singular(u, ub, C, ix, iy):                                                     # |dp|^2 as a function on the manifold (same quantity as in optimizer/, up to a constant)
    dp = jax.grad(lambda v: poly(v, C, ix, iy), holomorphic=True)(u); db = jax.grad(lambda v: poly(v, C.conj(), ix, iy), holomorphic=True)(ub); r, d = 0., 1.
    for s in (slice(0, 2), slice(2, 4)): a, b = u[s], ub[s]; k = 1 + a@b; r += k*(dp[s]@db[s] + (a@dp[s])*(b@db[s])); d *= k**3
    return r/d
HM = {k: np.array([m for m in itertools.product(range(k+1), repeat=3) if sum(m) == k]) for k in range(4)}
def functions(u, ub, C, ix, iy, blocks):                                           # list of blocks (kx, ky, r0, j): smooth functions of degree kx in x, xbar and ky in y, ybar, times (r0/(r0+r))^j
    x, y = full(u, ix, iy); xb, yb = full(ub, ix, iy); mon = lambda v, k: jnp.stack([jnp.prod(jnp.where(jnp.arange(3)[:, None] < e, v, 1.)) for e in HM[k]]); r = singular(u, ub, C, ix, iy)
    return [jnp.einsum('a,b,c,d->abcd', mon(x, kx), mon(xb, kx), mon(y, ky), mon(yb, ky)).ravel()/(x@xb)**kx/(y@yb)**ky*(r0/(r0 + r))**j for kx, ky, r0, j in blocks]
def orbits(kx, ky):                                                                # invariant combinations sum_k f_m E_A over the three shifts, as (n, 3) index lists for m and A
    mons = list(itertools.product(*[list(map(tuple, HM[k])) for k in (kx, kx, ky, ky)])); im = {m: i for i, m in enumerate(mons)}; ch = lambda e: e[1] + 2*e[2]; seen, o = set(), []
    for m in mons:
        for A in range(18):
            s, i, j = A//9, A//3%3, A%3                                            # the field z_i d_j on factor s has charge i - j
            if (ch(m[0]) - ch(m[1]) + ch(m[2]) - ch(m[3]) + i - j) % 3 or (m, A) in seen: continue
            t = [(tuple(tuple(int(v) for v in np.roll(e, k)) for e in m), 9*s + 3*((i+k) % 3) + (j+k) % 3) for k in range(3)]; seen |= set(t); o.append([(im[a], b) for a, b in t])
    return np.array(o)
def one(z, C, Q):                                                                  # everything needed at one point; z has a 1 in each factor's largest slot
    ix, iy = jnp.argmax(abs(z[:3])), jnp.argmax(abs(z[3:])); keep = lambda i, m: jnp.where(jnp.arange(m) < i, jnp.arange(m), jnp.arange(m) + 1)
    kx, ky = keep(ix, 2), keep(iy, 2); u = jnp.concatenate([z[kx], z[3+ky]]); ub = u.conj()
    n = normal(u, ub, C, ix, iy); dn = jax.jacfwd(lambda v: normal(v, ub, C, ix, iy), holomorphic=True)(u); db = jax.jacfwd(lambda v: normal(u, v, C, ix, iy), holomorphic=True)(ub)
    dp = jax.grad(lambda v: poly(v, C, ix, iy), holomorphic=True)(u); el = jnp.argmax(abs(dp)); fr = keep(el, 3)
    J = jnp.eye(4, dtype=complex)[fr].at[:, el].set(-dp[fr]/dp[el]); B = (db@J.conj().T)[fr]                 # B[a, b] = dbar_b n^a in the frame
    q = jax.vmap(lambda c: poly(u, c, ix, iy))(Q); dq = jax.vmap(lambda c: jax.grad(lambda v: poly(v, c, ix, iy), holomorphic=True)(u))(Q); A = -(dq@n + q*jnp.trace(dn))
    def fields(v):                                                                 # the 18 fields z_i d_j in patch coordinates, and their parts tangent to every level set of p
        x = full(v, ix, iy); V = jnp.concatenate([jnp.einsum('i,jk->ijk', x[s], (jnp.arange(3)[:, None] == k) - jnp.outer(jnp.arange(3) == p, v[2*s:2*s+2])).reshape(9, 2)@jnp.eye(4, dtype=complex)[2*s:2*s+2] for s, k, p in ((0, kx, ix), (1, ky, iy))])
        return V - jnp.outer(V@jax.grad(lambda w: poly(w, C, ix, iy), holomorphic=True)(v), normal(v, ub, C, ix, iy)), V
    (W, V), (dW, _) = fields(u), jax.jacfwd(fields, holomorphic=True)(u); G = jnp.zeros((4, 4), complex); vp = V@dp; T = W[:, fr]; divT = jnp.trace(dW, axis1=1, axis2=2)
    for s in (slice(0, 2), slice(2, 4)): k = 1 + u[s]@ub[s]; G = G.at[s, s].set((k*jnp.eye(2) - jnp.outer(ub[s], u[s]))/k**2/jnp.pi)
    return dict(q=q, A=A, B=B, T=T, vp=vp, W=W, divT=divT, fs=J@G@J.conj().T, om=1/abs(dp[el])**2, J=J, J6=J@jnp.concatenate([jax.nn.one_hot(kx, 6), jax.nn.one_hot(ky + 3, 6)]), u=u, ix=ix, iy=iy, el=el)
def design(z, C, Q, orbs, blocks):                                                 # columns: 11 raw forms eta_q, then the exact pieces from vector fields s = f T. X: dbar(s) as 3x3 [vector index, dbar index]; Y: div(s)
    o = one(z, C, Q); u, ub = o['u'], o['u'].conj(); F = lambda v, w: functions(v, w, C, o['ix'], o['iy'], blocks)
    f = F(u, ub); dF = jax.jacfwd(lambda w: F(u, w), holomorphic=True)(ub); hF = jax.jacfwd(lambda v: F(v, ub), holomorphic=True)(u); X, Y = [-o['q'][:, None, None]*o['B']], [o['A']]
    for orb, a, d, h in zip(orbs, f, dF, hF):
        m, A = orb[..., 0], orb[..., 1]; d = d@o['J'].conj().T
        X.append(jnp.einsum('nkb,nka->nab', d[m], o['T'][A]) - (a[m]*o['vp'][A]).sum(1)[:, None, None]*o['B']); Y.append(jnp.einsum('nki,nki->n', h[m], o['W'][A]) + (a[m]*o['divT'][A]).sum(1))
    return jnp.concatenate(X), jnp.concatenate(Y), o
def sample(c, n, rng, over=30):                                                    # n points, more of them where r = |dp|^2 is small (density 1 + (median r / r)^2), and the weight that turns their mean into a Fubini-Study mean
    Z, R = [], []
    for _ in range(max(1, over*n//200000)):
        z = geo.lines(c, min(over*n, 200000)//3 + 3, rng); g = geo.grads(z, c); a = (abs(z[:, :3])**2).sum(1), (abs(z[:, 3:])**2).sum(1); Z.append(z); R.append((a[0]*(abs(g[:, :3])**2).sum(1) + a[1]*(abs(g[:, 3:])**2).sum(1))/(a[0]*a[1])**3)
    z, r = np.concatenate(Z), np.concatenate(R); p = 1 + (np.median(r)/r)**2; P = np.cumsum(p)/p.sum(); i = np.searchsorted(P, (np.arange(n) + rng.random())/n); i = rng.permutation(i); return z[i], p.mean()/p[i]
