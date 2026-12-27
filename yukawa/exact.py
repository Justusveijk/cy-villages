# Route 1 of PLAN.md: kappa and K without any metric, with independent checks.   python exact.py SHAPE {exact|fd} [N points]     SHAPE like c0, c0_0.2, c1_0.2
import sys, os, itertools, numpy as np, jax, jax.numpy as jnp, geo, forms
H = os.path.dirname(os.path.abspath(__file__))
def shape(tag): a = tag[1:].split('_'); c = forms.recipe(int(a[0])); return forms.neighbour(c, float(a[1]), int(a[0])) if len(a) > 1 else c
def ring(c, Q):                                                                    # kappa_abc up to one factor: the linear functional on degree (9,9) polynomials that kills all multiples of dp
    P = lambda k: [m for m in itertools.product(range(k+1), repeat=3) if sum(m) == k]; n9 = {m: i for i, m in enumerate(P(9))}; C = c.reshape(10, 10); E = [tuple(e) for e in geo.E3]; add = lambda a, b: tuple(i+j for i, j in zip(a, b))
    R = []
    for s in (0, 1):
        for i in range(3):
            for u in P(6):
                for v in P(7):
                    r = np.zeros((55, 55), complex)
                    for a, e in enumerate(E):
                        if e[i]:
                            f = list(e); f[i] -= 1; t = n9[add(tuple(f), v)]
                            for b, g in enumerate(E):
                                co = (C[a, b] if s == 0 else C[b, a])*e[i]; k = n9[add(g, u)]
                                if s == 0: r[t, k] += co
                                else: r[k, t] += co
                    R.append(r.ravel())
    R = np.array(R); w, U = np.linalg.eigh(R.conj().T@R); lam = U[:, 0].reshape(55, 55); print(f'ring: smallest eigenvalues {w[0]:.1e} {w[1]:.1e} (one zero expected)', flush=True)
    def poly_mul(A, ka, B, kb):
        Pa, Pb, Pc = P(ka), P(kb), {m: i for i, m in enumerate(P(ka+kb))}; T = np.array([[Pc[add(a, b)] for b in Pb] for a in Pa]); o = np.zeros((len(Pc),)*2, complex)
        for i in range(len(Pa)):
            for j in range(len(Pa)):
                if A[i, j]: np.add.at(o, (T[i][:, None], T[j][None, :]), A[i, j]*B)
        return o
    q = [Q[:, a].reshape(10, 10) for a in range(Q.shape[1])]; n = len(q); k = np.zeros((n,)*3, complex)
    for a in range(n):
        for b in range(a, n):
            ab = poly_mul(q[a], 3, q[b], 3)
            for d in range(b, n):
                v = (poly_mul(ab, 6, q[d], 3)*lam).sum()
                for t in itertools.permutations((a, b, d)): k[t] = v
    return k
def polar(E): eps = np.zeros((3, 3, 3)); [eps.__setitem__(p, np.linalg.det(np.eye(3)[list(p)])) for p in itertools.permutations(range(3))]; return jnp.einsum('ijk,lmn,ail,bjm,ckn->abc', eps, eps, E, E, E, optimize=True)/6
def integrals(c, Q, z):                                                            # one batch: all the means needed for K and kappa
    C, Qm = c.reshape(10, 10), Q.T.reshape(-1, 10, 10)
    def f(z):
        o = forms.one(z, C, Qm); w = o['om']/jnp.linalg.det(o['fs']).real; E = -o['q'][:, None, None]*o['B']; A = o['A']
        return w, w*A, w*(jnp.outer(A, A.conj()) - jnp.einsum('aij,bji->ab', E, E.conj())), w*polar(E)
    return [np.asarray(x) for x in jax.lax.map(lambda b: jax.tree.map(lambda x: x.mean(0), jax.vmap(f)(b)), z.reshape(-1, 1000, 6))]
def assemble(V, A, S, k): return (-S/V + np.outer(A, A.conj())/V**2), k/V
def ratios(K, kap):                                                                # singular values of the normalised mass matrix of H (index 0), and all normalised numbers
    L = np.linalg.inv(np.linalg.cholesky(K)); m = np.linalg.svd(L@kap[0]@L.T, compute_uv=False)/K[0, 0].real**.5; return m
def jack(B, fn):                                                                   # value and jackknife error of fn(batch means)
    n = len(B[0]); tot = [b.sum(0) for b in B]; J = np.array([fn(*[(t - b[i])/(n-1) for t, b in zip(tot, B)]) for i in range(n)]); return fn(*[t/n for t in tot]), np.sqrt((n-1)/n*((abs(J - J.mean(0))**2).sum(0)))
if __name__ == '__main__':
    tag, mode = sys.argv[1:3]; N = int(float(sys.argv[3])) if len(sys.argv) > 3 else 400000; c = shape(tag); Q = forms.deformations(c); rng = np.random.default_rng(7)
    if mode == 'exact':
        kr = ring(c, Q); G = 20; B = [[] for _ in range(4)]; go = lambda: integrals(c, Q, geo.lines(c, (N//G//3000 + 1)*1000, rng)[:N//G//1000*1000])
        for _ in range(G): [b.append(x.mean(0)) for b, x in zip(B, go())]
        B = [np.array(b) for b in B]; K, Ke = jack(B, lambda *a: assemble(*a)[0]); km, ke = jack(B, lambda *a: assemble(*a)[1]); s = np.vdot(kr, km)/np.vdot(kr, kr)
        print(f'{tag} K eigenvalues', np.round(np.linalg.eigvalsh(K), 5), 'largest relative error', f'{(Ke/np.sqrt(np.outer(np.diag(K).real, np.diag(K).real))).max():.4f}')
        print(f'{tag} kappa, integral against ring: rms difference/rms size {np.sqrt((abs(km - s*kr)**2).sum()/(abs(s*kr)**2).sum()):.4f}, rms pull {np.sqrt((abs(km - s*kr)**2).sum()/(ke**2).sum()):.2f}')
        m, me = jack(B, lambda *a: ratios(assemble(*a)[0], s*kr)); r, re = jack(B, lambda *a: (lambda q: q/q[0])(ratios(assemble(*a)[0], kr)))
        print(f'{tag} masses', np.round(m, 4)); print(f'{tag} m_k/m1 ', np.round(r, 5)); print(f'{tag} error  ', np.round(re, 5), flush=True)
        np.savez(f'{H}/results/exact_{tag}_{N}.npz', K=K, Ke=Ke, kappa=s*kr, kappa_int=km, kappa_int_err=ke, ratios=r, ratios_err=re, masses=m)
    else:                                                                          # K from second differences of log V over nearby shapes, same random lines for all
        G = 16; vol = lambda c, s: (lambda p: (p['om'].astype('f8')/np.linalg.det(p['fs'].astype('c16')).real).mean())(geo.points(c, N//G, np.random.default_rng(100 + s))); h = .05
        B = [np.array(b) for b in zip(*[[x.mean(0) for x in integrals(c, Q, geo.lines(c, (N//G//3000 + 1)*1000, np.random.default_rng(100 + s))[:N//G//1000*1000])] for s in range(G)])]; K, Ke = jack(B, lambda *a: assemble(*a)[0])
        for a in (0, 1, 5):
            d = np.array([[np.log(vol(c + h*w*Q[:, a], s)) for w in (0, 1, -1, 1j, -1j)] for s in range(G)]); v = -(d[:, 1:].sum(1) - 4*d[:, 0])/h**2/4; print(f'{tag} K[{a},{a}] differences {v.mean():.4f} +- {v.std(ddof=1)/G**.5:.4f}   direct {K[a, a].real:.4f} +- {Ke[a, a]:.4f}', flush=True)
