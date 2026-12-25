# Tetra-quadric geometry in unitary frames. At a point every P1 has a unit vector x and the local coordinate w -> x + w*xp, xp = (-conj x1, conj x0).
# There the Fubini-Study metric is the identity and |x|^2 has no first derivatives, so all formulas are products of one-P1 factors.
import numpy as np, itertools
def poly_generic():                                # eq. (III.9): tuples (coefficient, number of index-1 coordinates in x, y, u, v)
    T = [(6,2,1,1,0),(1,0,1,1,0),(-18,0,0,1,1),(-2,1,2,0,1),(7,2,1,0,1),(-11,0,0,0,0),(-2,1,0,0,1),(7,2,2,2,0),(-12,0,2,2,0),(-6,1,1,2,0),(20,2,0,2,0),(4,0,0,2,0),
         (-13,1,2,1,0),(-9,1,0,1,0),(1,2,0,0,0),(-15,2,2,0,0),(-4,0,2,0,0),(-4,1,1,0,0),(-13,0,1,0,1)]
    C = np.zeros((3,)*4)
    for c, *e in T: C[tuple(e)] += c; C[tuple(2-i for i in e)] += c
    return C
def poly_sym(psi0=2., psi=1.):                     # eq. (III.8)
    C = np.zeros((3,)*4)
    for e in itertools.product((0, 1), repeat=4): C[tuple(2*i for i in e)] = 1 if sum(e) % 2 == 0 else psi0
    C[1, 1, 1, 1] = psi; return C
def mono(x, n): return np.stack([x[..., 0]**(n-a)*x[..., 1]**a for a in range(n+1)], -1)     # x0^(n-a) x1^a
def dmono(x, xp, n):                               # derivative along xp
    o = []
    for a in range(n+1):
        t = 0
        if n-a: t = t + (n-a)*x[..., 0]**(n-a-1)*x[..., 1]**a*xp[..., 0]
        if a: t = t + a*x[..., 0]**(n-a)*x[..., 1]**(a-1)*xp[..., 1]
        o.append(t + 0*x[..., 0])
    return np.stack(o, -1)
def sample(C, N, rng):                             # points distributed by the Fubini-Study volume of X
    # Solving for coordinate d alone gives density |p_d|^2/|dp|^2 relative to that volume. Equal numbers for d = 0..3 add these up to 1, so no weights are needed.
    out = []
    for d in range(4):                             # solve the quadratic for coordinate d, two roots per draw
        n = N//8; x = rng.normal(size=(n, 4, 2)) + 1j*rng.normal(size=(n, 4, 2)); x /= np.linalg.norm(x, axis=-1, keepdims=True)
        o = [i for i in range(4) if i != d]; q = np.einsum('abcd,na,nb,nc->nd', np.moveaxis(C, d, 3), *[mono(x[:, i], 2) for i in o])
        s = np.sqrt(q[:, 1]**2 - 4*q[:, 0]*q[:, 2])                 # q0 x0^2 + q1 x0 x1 + q2 x1^2 = 0
        s = np.where(np.real(np.conj(q[:, 1])*s) < 0, -s, s); h = -(q[:, 1] + s)/2
        for r in (np.stack([q[:, 0]*0 + h, q[:, 0]], -1), np.stack([q[:, 2], h], -1)):        # x0/x1 = h/q0 and q2/h
            y = x.copy(); y[:, d] = r/np.linalg.norm(r, axis=-1, keepdims=True); out.append(y)
    return np.concatenate(out)
class Points:
    def __init__(s, C, N, seed):
        s.C, s.x = C, sample(C, N, np.random.default_rng(seed)); x = s.x; s.N = len(x)
        s.xp = np.stack([-x[..., 1].conj(), x[..., 0].conj()], -1)
        m = [mono(x[:, i], 2) for i in range(4)]; dm = [dmono(x[:, i], s.xp[:, i], 2) for i in range(4)]
        s.p = np.einsum('abcd,na,nb,nc,nd->n', C, *m)
        s.dp = np.stack([np.einsum('abcd,na,nb,nc,nd->n', C, *[dm[j] if j == i else m[j] for j in range(4)]) for i in range(4)], 1)
        n2 = (abs(s.dp)**2).sum(1); s.rho = 1/n2; s.om = s.rho/s.rho.mean()      # |Omega|^2 relative to the FS volume, mean 1
        nv = s.dp.conj()/np.sqrt(n2)[:, None]                                     # unit normal; tangent vectors a obey dp.a = 0
        s.B = np.linalg.svd(nv.conj()[:, None, :])[2][:, 1:].conj().transpose(0, 2, 1)    # N x 4 x 3, orthonormal, dp.B = 0
        s.Om = np.linalg.det(np.concatenate([s.B, (s.dp.conj()/n2[:, None])[..., None]], 2))      # Omega on the tangent basis
class Factor:                                      # smooth sections of O(k) on one P1, graded by level l = 0..L, orthonormal on the sphere
    def __init__(s, k, L):
        s.k, s.L, s.h, s.a = k, L, L + max(k, 0), L + max(-k, 0)                  # degrees of the holomorphic and antiholomorphic parts
        rng = np.random.default_rng(1); x = rng.normal(size=(4000, 2)) + 1j*rng.normal(size=(4000, 2)); x /= np.linalg.norm(x, axis=1, keepdims=True)
        # weight (torus charge) grading keeps the Z2xZ2 action simple
        F = s._raw(x); Q = []; s.lev = []; s.wt = []
        gh, ga = np.meshgrid(range(s.h+1), range(s.a+1), indexing='ij'); W = (gh - ga).ravel()
        g = Factor.gram(s.h, s.a)
        for w in sorted(set(W)):
            I = np.where(W == w)[0]; prev = []
            for l in range(L+1):                   # sections already present with smaller degree, written in the top-degree monomials
                h, a = l + max(k, 0), l + max(-k, 0)
                for i in range(h+1):
                    j = i - w
                    if 0 <= j <= a:
                        v = np.zeros(len(W))
                        for t in range(L-l+1):     # multiply by |x|^(2(L-l)) = 1
                            v[(i+t)*(s.a+1) + (j+t)] += np.math.comb(L-l, t) if hasattr(np, 'math') else __import__('math').comb(L-l, t)
                        for u in prev: v = v - u*(u@g@v)
                        for u in prev: v = v - u*(u@g@v)
                        n = np.sqrt(max(v@g@v, 0))
                        if n > 1e-9: v = v/n; prev.append(v); Q.append(v); s.lev.append(l); s.wt.append(w)
        s.Q = np.array(Q).T; s.lev = np.array(s.lev); s.wt = np.array(s.wt); assert len(s.lev) == (L+1)*(L+1+abs(k)), (len(s.lev), k, L)
    @staticmethod
    def gram(h, a):                                # exact inner products of x0^(h-i) x1^i conj(x0^(a-j) x1^j) on the unit sphere
        from math import factorial as f
        G = np.zeros(((h+1)*(a+1),)*2)
        for i, j, m, n in itertools.product(range(h+1), range(a+1), range(h+1), range(a+1)):
            if i - j == m - n: q = i + n; r = h + a - q; G[i*(a+1)+j, m*(a+1)+n] = f(q)*f(r)/f(h+a+1)
        return G
    def _raw(s, x): return (mono(x, s.h)[..., :, None]*mono(x, s.a).conj()[..., None, :]).reshape(len(x), -1)
    def eval(s, x, xp):                            # value, d, dbar, d dbar at w = 0
        H, A, dH, dA = mono(x, s.h), mono(x, s.a).conj(), dmono(x, xp, s.h), dmono(x, xp, s.a).conj()
        o = lambda u, v: (u[..., :, None]*v[..., None, :]).reshape(len(x), -1)@s.Q
        v = o(H, A); return v, o(dH, A), o(H, dA), o(dH, dA) - s.a*v
def table(fs, D):                                  # index tuples with total level <= D
    I = np.array([i for i in itertools.product(*[range(len(f.lev)) for f in fs]) if sum(f.lev[j] for f, j in zip(fs, i)) <= D]); return I
