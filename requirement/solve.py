# Metric, bundle metrics, harmonic forms and masses on the tetra-quadric. Everything is linear algebra on normal matrices summed over chunks of points.
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, itertools, multiprocessing as mp, tq
CH, NP = 500, int(os.environ.get('NPROC', 4))
L2, L5, LH = (-1, -3, 2, 2), (1, 1, 0, -2), (0, 2, -2, 0)
herm = lambda A: A.conj().swapaxes(-1, -2)
def chunks(P): return [slice(i, min(i+CH, P.N)) for i in range(0, P.N, CH)]
_job = None
def _run(s): return _job(s)
def _sum(cs):
    tot = None
    for c in cs:
        r = _job(c); tot = list(r) if tot is None else [np.add(a, b, out=a) for a, b in zip(tot, r)]
    return tot
def pmap(f, P, add=True):                                    # sum (or list) of f over chunks of points, 4 processes
    global _job; _job = f
    with mp.get_context('fork').Pool(NP) as pool:
        if not add: return [np.concatenate(z) for z in zip(*pool.imap(_run, chunks(P)))]
        tot = pool.map(_sum, [chunks(P)[i::NP] for i in range(NP)], chunksize=1)
    return [sum(z)/P.N for z in zip(*tot)]
class Scalars:                                               # real functions, total level 1..D, invariant under Gamma and (the polynomials are real) complex conjugation
    def __init__(s, D, perm=False):                       # perm: also invariant under permutations of the four P1s
        s.f = tq.Factor(0, D); f = s.f; W = np.where(f.wt >= 0)[0]
        s.T = []; lev = []; par = []; sw = []; rng = np.random.default_rng(3)
        x = rng.normal(size=(50, 2)) + 1j*rng.normal(size=(50, 2)); x /= np.linalg.norm(x, axis=1, keepdims=True); xp = x*0
        v, vs = f.eval(x, xp)[0], f.eval(x[:, ::-1], xp)[0]
        for j in W:
            for im in ((0, 1) if f.wt[j] else (0,)):
                g = (lambda v: (v[:, j].imag if im else v[:, j].real)); r = (g(vs)@g(v))/(g(v)@g(v)); assert abs(abs(r)-1) < 1e-6
                s.T.append((j, im, np.sqrt(2) if f.wt[j] else 1.)); lev.append(f.lev[j]); par.append(f.wt[j] % 2); sw.append(round(r))
        lev, par, sw = map(np.array, (lev, par, sw)); n = len(lev)
        s.I = np.array([i for i in itertools.product(range(n), repeat=4) if 0 < lev[list(i)].sum() <= D and par[list(i)].sum() % 2 == 0 and sw[list(i)].prod() == 1 and sum(s.T[j][1] for j in i) % 2 == 0])
        s.lev = lev[s.I].sum(1); o = np.argsort(s.lev, kind='stable'); s.I, s.lev = s.I[o], s.lev[o]
        key = np.sort(s.I, 1) if perm else s.I; o = np.lexsort((*key.T, s.lev)); s.I, s.lev, key = s.I[o], s.lev[o], key[o]
        new = np.r_[True, (key[1:] != key[:-1]).any(1)]; s.at = np.where(new)[0]; s.orb = np.cumsum(new)-1; s.w = 1/np.sqrt(np.diff(np.r_[s.at, len(new)])); s.perm = perm
        s.n = len(s.at); s.lev = s.lev[s.at]
    def red(s, a): return np.add.reduceat(a, s.at, axis=1)*s.w if s.perm else a
    def one(s, x, xp):                                       # per P1: value, d (complex), d dbar (real)
        v, d, db, dd = s.f.eval(x, xp); a, b, c = [], [], []
        for j, im, k in s.T:                                 # Re F = (F + Fbar)/2, with d(Fbar) = conj(dbar F)
            if im: a.append(k*v[:, j].imag); b.append(k*(d[:, j]-db[:, j].conj())/2j); c.append(k*dd[:, j].imag)
            else: a.append(k*v[:, j].real); b.append(k*(d[:, j]+db[:, j].conj())/2); c.append(k*dd[:, j].real)
        return [np.stack(t, 1) for t in (a, b, c)]
    def eval(s, P, c, M=None, hess=None):                    # values, ambient d_i, and tr(M ddbar f) for a hermitian M(N,4,4) if given
        F = [[t[:, s.I[:, i]] for t in s.one(P.x[c, i], P.xp[c, i])] for i in range(4)]
        v = [F[i][0] for i in range(4)]; pr = lambda ex: np.prod([v[i] for i in range(4) if i not in ex], 0) if len(ex) < 4 else 1
        tr = 0; H = None
        val, d = (pr(()), [F[i][1]*pr((i,)) for i in range(4)]) if M is None and hess is None else (np.zeros((len(v[0]), 0)), [])
        if hess is not None: H = np.zeros((len(val), 4, 4), complex); hess = hess[s.orb]*s.w[s.orb]
        if M is not None or hess is not None:
            for i in range(4):
                t = F[i][2]*pr((i,))
                if M is not None: tr = tr + M[:, i, i].real[:, None]*t
                if hess is not None: H[:, i, i] = t@hess
                for j in range(i):
                    t = F[i][1]*F[j][1].conj()*pr((i, j))     # d_i dbar_j f
                    if M is not None: tr = tr + 2*(M[:, j, i][:, None]*t).real
                    if hess is not None: H[:, i, j] = t@hess; H[:, j, i] = H[:, i, j].conj()
        return s.red(val) if d else val, [s.red(t) for t in d], s.red(tr) if M is not None else 0, H
def metric(P, H, c=slice(None)):                             # H = ambient d_i dbar_j phi; G on X in the orthonormal basis B
    B = P.B[c]; G = np.einsum('nia,nij,njb->nab', B, H + np.eye(4), B.conj()); return G, np.linalg.det(G).real
def Minv(P, G, c):                                           # M_ji with tr = sum M[j,i] (ddbar f)[i,j]
    B = P.B[c]; return np.einsum('njb,nba,nia->nji', B.conj(), np.linalg.inv(G), B)
def hess(S, coef, P): return pmap(lambda c: (S.eval(P, c, hess=coef)[3],), P, add=False)[0]
def sigma(P, H):
    G, d = metric(P, H); r = abs(1 - d/P.om/d.mean()); return dict(plain=r.mean(), weighted=(P.om*r).mean()/P.om.mean(), vol=d.mean(), mineig=np.linalg.eigvalsh(G).min())
def fit_metric(S, P, it=8, ridge=1e-8, start=None, log=None):  # Gauss-Newton on int |Omega|^2 (det G/|Omega|^2 - 1)^2
    q = np.zeros(S.n) if start is None else np.r_[start, np.zeros(S.n-len(start))]; lam = 1e-3; H = hess(S, q, P)
    loss = lambda H: (lambda G, d: np.inf if np.linalg.eigvalsh(G).min() <= 0 else ((d-P.om)**2/P.om).mean())(*metric(P, H)); L = loss(H)
    for k in range(it):
        def f(c):
            G, d = metric(P, H[c], c); J = S.eval(P, c, Minv(P, G, c))[2]*(d/np.sqrt(P.om[c]))[:, None]; r = (d-P.om[c])/np.sqrt(P.om[c]); return J.T@J, J.T@r
        A, b = pmap(f, P); D = np.diag(A)
        for _ in range(8):
            q2 = q - np.linalg.solve(A + np.diag(D*lam + ridge*D.mean()), b); H2 = hess(S, q2, P); l2 = loss(H2)
            if l2 < L: break
            lam *= 10
        else: break
        done = L - l2 < 1e-4*L; q, H, L, lam = q2, H2, l2, lam/30
        if log: log(f'   GN {k} loss {L:.3e} lam {lam:.1e}')
        if done: break
    return q
def bundle(S, P, H, ridge=1e-9):                             # beta coefficients for L2, L5, LH: weak form of Delta beta = sum k_i tr(e_i e_i)
    K = np.array([L2, L5, LH]).T.astype(float)
    def f(c):
        G, d = metric(P, H[c], c); M = Minv(P, G, c); v, dv, _, _ = S.eval(P, c)
        W = np.linalg.cholesky(M + 1e-12*np.trace(M, axis1=1, axis2=2).real[:, None, None]*np.eye(4)); dv = np.stack(dv, 0)      # A = sum d M_ji d_i f dbar_j f
        E = np.einsum('nja,jnk->ank', W.conj(), dv.conj())*np.sqrt(d)[None, :, None]; E = E.reshape(-1, v.shape[1])
        s = np.einsum('nii->ni', M).real@K; return (E.real.T@E.real + E.imag.T@E.imag), -(v*d[:, None]).T@s, (s*d[:, None]).sum(0)
    A, b, chk = pmap(f, P); return np.linalg.solve(A + ridge*np.trace(A)/S.n*np.eye(S.n), b), chk
class Sections:                                              # smooth sections of O(k1..k4), total level <= D, split by Gamma character
    def __init__(s, k, D):
        s.k = k; s.f = [tq.Factor(q, D) for q in k]; s.b = {}; rng = np.random.default_rng(4)
        x = rng.normal(size=(50, 2)) + 1j*rng.normal(size=(50, 2)); x /= np.linalg.norm(x, axis=1, keepdims=True); im, sg = [], []
        for f in s.f:
            v, vs = f.eval(x, x*0)[0], f.eval(x[:, ::-1], x*0)[0]; idx = {(l, w): i for i, (l, w) in enumerate(zip(f.lev, f.wt))}
            j = np.array([idx[l, f.k-w] for l, w in zip(f.lev, f.wt)]); r = np.array([(v[:, j[i]].conj()@vs[:, i])/(v[:, j[i]].conj()@v[:, j[i]]) for i in range(len(j))])
            assert abs(abs(r)-1).max() < 1e-6 and abs(r.imag).max() < 1e-6; im.append(j); sg.append(np.round(r.real))
        I = tq.table(s.f, D); par = sum(s.f[i].wt[I[:, i]] for i in range(4)) % 2; J = np.stack([im[i][I[:, i]] for i in range(4)], 1); sn = np.prod([sg[i][I[:, i]] for i in range(4)], 0)
        s.lev = {}
        for a in (0, 1):
            for e in (1, -1):
                keep = [n for n in np.where(par == a)[0] if tuple(I[n]) < tuple(J[n]) or (tuple(I[n]) == tuple(J[n]) and sn[n] == e)]
                s.b[1-2*a, e] = (I[keep], J[keep], e*sn[keep]); s.lev[1-2*a, e] = sum(s.f[i].lev[I[keep][:, i]] for i in range(4))
    def dbar(s, P, c, ch):                                   # ambient components of dbar(section): list of 4 arrays
        F = [f.eval(P.x[c, i], P.xp[c, i]) for i, f in enumerate(s.f)]; I, J, e = s.b[ch]; o = []
        T = lambda A, i: np.prod([F[j][2 if j == i else 0][:, A[:, j]] for j in range(4)], 0)
        return [(T(I, i) + e*T(J, i))/np.sqrt(2) for i in range(4)]
CHARS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
class Forms:                                                 # reference representatives, ambient (0,1) components, by Gamma character
    def __init__(s, C):
        s.C = C; f = tq.Factor(-1, 1); x = np.random.default_rng(5).normal(size=(40, 4))@np.array([[1, 0], [1j, 0], [0, 1], [0, 1j]]); x /= np.linalg.norm(x, axis=1, keepdims=True)
        xp = np.stack([-x[:, 1].conj(), x[:, 0].conj()], 1); db = f.eval(x, xp)[2]; s.f = f; s.S = {}
        for m in range(3):
            for r in range(2):                               # dbar S = x^(2,m) conj(x_r)
                t = tq.mono(x, 2)[:, m]*x[:, r].conj(); q = np.linalg.lstsq(db, t, rcond=None)[0]; assert abs(db@q-t).max() < 1e-10; s.S[m, r] = q
    def L5(s, P, c, ch):                                     # character of the form is minus that of the polynomial (dw changes sign)
        a, e = -ch[0], -ch[1]; x, y = P.x[c, 0], P.x[c, 1]; q = x[:, 0]*y[:, 0] + e*x[:, 1]*y[:, 1] if a == 1 else x[:, 0]*y[:, 1] + e*x[:, 1]*y[:, 0]
        o = np.zeros((len(q), 4, 1), complex); o[:, 3, 0] = q; return o
    def LH(s, P, c, ch):
        a, e = -ch[0], -ch[1]; y = P.x[c, 1]
        if a == -1: assert e == 1; q = y[:, 0]*y[:, 1]
        else: q = y[:, 0]**2 + e*y[:, 1]**2
        o = np.zeros((len(q), 4, 1), complex); o[:, 2, 0] = q; return o
    def L2(s, P, c, ch):                                     # two forms per character
        x = P.x[c]; v = s.f.eval(x[:, 0], P.xp[c, 0])[0]; pc = np.einsum('abcd,nb,nc,nd->na', s.C, *[tq.mono(x[:, i], 2) for i in (1, 2, 3)])
        U = [sum(pc[:, m]*(v@s.S[m, r]) for m in range(3)) for r in range(2)]; y3 = tq.mono(x[:, 1], 3).conj(); o = np.zeros((len(x), 4, 2), complex)
        for n, b in enumerate([0, 2] if ch[0] == 1 else [1, 3]): o[:, 1, n] = U[0]*y3[:, b] + ch[1]*U[1]*y3[:, 3-b]
        return o
def white(P, H, c, meas):                                    # matrix turning ambient (0,1) components into an orthonormal frame, with sqrt(volume)
    G, d = metric(P, H[c], c); C = np.linalg.cholesky(G.conj()); w = d if meas == 'det' else P.om[c]
    return np.linalg.solve(C, P.B[c].conj().transpose(0, 2, 1))*np.sqrt(w)[:, None, None]
def betas(S, bc, P): return pmap(lambda c: (S.eval(P, c)[0]@bc,), P, add=False)[0]
def harmonic(Sec, ref, ch, P, H, beta, ridge=1e-9):          # minimise the norm of ref + dbar(section)
    def f(c):
        W = white(P, H, c, 'det')*np.exp(beta[c]/2)[:, None, None]; D = Sec.dbar(P, c, ch)
        D = sum(W[:, :, i, None]*D[i][:, None, :] for i in range(4)).reshape(-1, D[0].shape[1]); r = (W@ref(P, c, ch)).reshape(len(D), -1); return (D.real.T@D.real + D.imag.T@D.imag), (D.real.T@r.real + D.imag.T@r.imag)     # real by conjugation symmetry
    A, b = pmap(f, P); n = len(A); return -np.linalg.solve(A + ridge*np.trace(A).real/n*np.eye(n), b)
def total(Sec, ref, ch, co, P): # ambient components of the harmonic form on sample P
    return pmap(lambda c: (ref(P, c, ch) + (0 if co is None else np.stack([d@co for d in Sec.dbar(P, c, ch)], 1)),), P, add=False)[0]
def norm(P, H, beta, nu, meas='det'):
    v = np.einsum('nai,nik->nak', white(P, H, slice(None), meas), nu)*np.exp(beta/2)[:, None, None]; return np.einsum('nak,nal->kl', v.conj(), v)/P.N
def yuk(P, n2, n5, nh):                                      # integral of nu2 nu5 nuH Omega; one number per L2 state
    Bb = P.B.conj(); t = lambda n: np.einsum('nia,nik->nka', Bb, n); a, b, c = t(n2), t(n5)[:, 0], t(nh)[:, 0]
    return np.einsum('nka,na,n->k', a, np.cross(b, c), P.Om)/P.N
def mass(lam, K2, k5, kh): return np.sqrt((lam.conj()@np.linalg.solve(K2.T, lam)).real/(k5*kh))   # up to one overall constant
