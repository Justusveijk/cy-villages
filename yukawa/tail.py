# Where the volume of a trained metric is wrong, and which points carry K.   python tail.py TARGET WEIGHTS.f4   (CPU, small basis)
import sys, numpy as np, jax, jax.numpy as jnp, geo, exact, forms, solve
tag, f = sys.argv[1:3]; c = exact.shape(tag); th = np.fromfile(f, 'f4'); F = solve.Forms(c, [(1, 1, .1, 0)]); N = 20000; q = lambda K: (lambda m: m/m[0])(exact.ratios(K, kr)); kr = exact.ring(c, forms.deformations(c)); T = F.fit([th], N, 1)[0][0]
@jax.jit
def g(z, h):
    X, _, o = F.des(z); m = solve.metric(jnp.asarray(th), z, o); d0 = jnp.linalg.det(o['fs']).real; w = h*o['om']/d0; v = h*jnp.linalg.det(m).real/d0; E = jax.vmap(solve.white)(jnp.einsum('nmab,mq->nqab', X, T), m); return w, v, jnp.einsum('nakl,nbkl->nab', E, E.conj())
z, h = forms.sample(c, N, np.random.default_rng(2)); w, v, E = [np.concatenate(x) for x in zip(*[[np.asarray(a) for a in g(z[i:i+500], h[i:i+500])] for i in range(0, N, 500)])]
G = geo.grads(z, c); a = (abs(z[:, :3])**2).sum(1), (abs(z[:, 3:])**2).sum(1); r = (a[0]*(abs(G[:, :3])**2).sum(1) + a[1]*(abs(G[:, 3:])**2).sum(1))/(a[0]*a[1])**3
zz = geo.lines(c, 100000, np.random.default_rng(9)); G = geo.grads(zz, c); a = (abs(zz[:, :3])**2).sum(1), (abs(zz[:, 3:])**2).sum(1); rr = np.sort((a[0]*(abs(G[:, :3])**2).sum(1) + a[1]*(abs(G[:, 3:])**2).sum(1))/(a[0]*a[1])**3); print(tag, f'{len(rr)} uniform points: smallest |dp|^2 over median {rr[0]/np.median(rr):.1e}')
m = r > np.quantile(rr, .1); x = v/w; x /= np.median(x[m]); Ed = np.einsum('naa->n', E).real; e0 = E[:, 0, 0].real; print('share of points | volume of metric / true volume, mean and rms error | share of true volume, of trace K, of K[H,H]'); ed = [0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
for lo, hi in zip(ed, ed[1:]):
    s = (r >= (np.quantile(rr, lo) if lo else 0)) & (r < (np.quantile(rr, hi) if hi < 1 else 9e9))
    if s.any(): W = w[s]; print(f'{lo:g} to {hi:g} ({s.sum()} pts): {(W*x[s]).sum()/W.sum():.3f} {np.sqrt((W*(x[s]-1)**2).sum()/W.sum()):.3f} | {W.sum()/w.sum():.4f} {(W*Ed[s]).sum()/(w*Ed).sum():.4f} {(W*e0[s]).sum()/(w*e0).sum():.4f}')
K = lambda u: np.einsum('n,nab->ab', u, E)/u.sum(); print('m2/m1, first order: true volume', q(K(w))[1].round(4), ' metric volume', q(K(w*x))[1].round(4), ' metric volume but true below the 0.1%, 1%, 10% quantile', [q(K(np.where(r < np.quantile(rr, k), w, w*x)))[1].round(4) for k in (.001, .01, .1)])
