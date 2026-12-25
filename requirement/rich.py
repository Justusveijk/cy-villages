# Better metric basis: polynomials plus low-degree polynomials times functions of s = |dp|^2, which is small where the shape is nearly singular.
# On X, s = sum_i kappa_i^2 |p_i|^2 / prod kappa_j^2, so at a point d_a s = sum_i p_ia conj(p_i), d_a dbar_b s = sum_i p_ia conj(p_ib) + delta_ab (2|p_a|^2 - 2 s).
# python rich.py <shape> <points> <D> <D2>    -> results/rich_<shape>_<D>_<D2>.npz
import sys, time, numpy as np, tq, solve as s
def dds(P):
    x, xp = P.x, P.xp; m = [tq.mono(x[:, i], 2) for i in range(4)]; d = [tq.dmono(x[:, i], xp[:, i], 2) for i in range(4)]; e = [2*tq.mono(xp[:, i], 2) for i in range(4)]
    e = [np.stack([2*xp[:, i, 0]**2, 2*xp[:, i, 0]*xp[:, i, 1], 2*xp[:, i, 1]**2], 1) for i in range(4)]; h = np.zeros((P.N, 4, 4), complex)
    for i in range(4):
        for j in range(4): h[:, i, j] = np.einsum('abcd,na,nb,nc,nd->n', P.C, *[(e[k] if i == j else d[k]) if k in (i, j) else m[k] for k in range(4)])
    v = (abs(P.dp)**2).sum(1); n = (abs(P.dp)**2).sum(1)*0 + 1; ds = np.einsum('nia,ni->na', h, P.dp.conj()); H = np.einsum('nia,nib->nab', h, h.conj()); I = np.arange(4)
    H[:, I, I] += 2*abs(P.dp)**2 - 2*v[:, None]; return v, ds, H
class Rich(s.Scalars):
    CS = (0.02, 0.2, 1.)                                     # h = log(s/s0 + c), s0 fixed per shape
    def __init__(self, D, D2, perm, s0):
        self.hi, self.lo = s.Scalars(D, perm), s.Scalars(max(D2, 2), perm); self.D2 = D2; self.s0 = s0
        self.nl = 1 + (self.lo.n if D2 else 0); self.n = self.hi.n + len(self.CS)*self.nl
    def eval(self, P, c, M=None, hess=None):
        if not hasattr(P, 'dds'): P.dds = dds(P)
        v, ds, Hs = (t[c] for t in P.dds); nh = self.hi.n; one = np.ones((len(v), 1))
        _, _, tr, H = self.hi.eval(P, c, M, None if hess is None else hess[:nh]); trs = [tr]
        if self.D2:
            val, d, _, _ = self.lo.eval(P, c); val = np.hstack([one, val]); d = [np.hstack([0*one, t]) for t in d]
            if M is not None: tl = np.hstack([0*one, self.lo.eval(P, c, M)[2]])
        else: val = one; d = [0*one]*4; tl = 0*one
        if M is not None: Mds = np.einsum('nji,nj->ni', M, ds.conj()); q1 = np.einsum('ni,ni->n', Mds, ds).real; q2 = np.einsum('nji,nij->n', M, Hs).real
        for k, a in enumerate(self.CS):
            h = np.log(v/self.s0 + a); h1 = 1/(v + a*self.s0); h2 = -h1**2
            if M is not None: trs.append(h[:, None]*tl + 2*h1[:, None]*sum(Mds[:, i, None]*d[i] for i in range(4)).real + val*(h2*q1 + h1*q2)[:, None])
            if hess is not None:
                q = hess[nh+k*self.nl:nh+(k+1)*self.nl]; f = val@q; g = np.stack([t@q for t in d], 1)
                if self.D2: H = H + h[:, None, None]*self.lo.eval(P, c, hess=q[1:])[3]
                t = h1[:, None, None]*g[:, :, None]*ds.conj()[:, None, :]; H = H + t + s.herm(t) + (f*h2)[:, None, None]*ds[:, :, None]*ds.conj()[:, None, :] + (f*h1)[:, None, None]*Hs
        return None, None, (np.hstack(trs) if M is not None else 0), H
def make(sh, D, D2): C = tq.poly_generic() if sh == 1 else tq.poly_sym(); return Rich(D, D2, sh == 2, 1/tq.Points(C, 20000, 7).rho.mean())
def hess(f, P): z = np.load(f); return s.hess(make(*map(int, z['sh'])), z['q'], P)
if __name__ == '__main__':
    sh, N, D, D2 = map(int, sys.argv[1:5]); C = tq.poly_generic() if sh == 1 else tq.poly_sym(); P, V = tq.Points(C, N, 10), tq.Points(C, 12000, 99); t = time.time(); S = make(sh, D, D2)
    P.dds, V.dds = dds(P), dds(V); q = s.fit_metric(S, P, ridge=1e-10, log=lambda m: print(m, round(time.time()-t), flush=True)); np.savez(f'results/rich_{sh}_{D}_{D2}.npz', q=q, sh=[sh, D, D2])
    print(f'shape {sh} rich {D} {D2} params {S.n} fresh points:', {k: round(float(v), 4) for k, v in s.sigma(V, s.hess(S, q, V)).items()}, round(time.time()-t), 's', flush=True)
