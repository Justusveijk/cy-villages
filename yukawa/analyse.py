# Turns yukawa_TARGET.npz into the numbers of PLAN.md.   python analyse.py FILE...
import sys, numpy as np, exact
def root(K): w, U = np.linalg.eigh(K); return (U*np.sqrt(w))@U.conj().T
def carry(Kg, KO, Kx): S = root(KO); I = np.linalg.inv(S); M = I@root(S@Kx@S)@I; return M@Kg@M       # M is the positive matrix with M KO M = Kx: removes the finite-basis error common to KO and Kg, in any basis of the fields
def table(f):
    D = np.load(f); kr = D['ring']; q = lambda K: (lambda m: m/m[0])(exact.ratios(K, kr)); B = [D['exact_V'], D['exact_A'], D['exact_S'], D['exact_k']]; ke = lambda V, A, S, k: exact.assemble(V, A, S, k)[0]; Kx, Kxe = exact.jack(B, ke); rx, rxe = exact.jack(B, lambda *a: q(ke(*a)))
    out = {'exact': (rx, rxe)}
    for i, n in enumerate(D['names']):                                             # route 2, with the error that route 3 shows on the same fresh points taken out. Error: fresh points (e1) and the separate points behind Kx (e2)
        b = [D[k][i] for k in ('KO', 'Kg', 'VO', 'Vg')]; r2 = lambda KO, Kg, VO, Vg: carry(Kg/Vg, KO/VO, Kx); m = [x.mean(0) for x in b]; r, e1 = exact.jack(b, lambda *a: q(r2(*a))); e2 = exact.jack(B, lambda *a: q(carry(m[1]/m[3], m[0]/m[2], ke(*a))))[1]; out[str(n)] = (r, np.hypot(e1, e2), *exact.jack(b, lambda *a: q(a[1]/a[3])), float(D['sigma'][i]), float(D['mineig'][i]))
    return D, Kx, Kxe, rx, rxe, out
def report(f):
    D, Kx, Kxe, rx, rxe, o = table(f); q = lambda K: (lambda m: m/m[0])(exact.ratios(K, D['ring'])); Li = np.linalg.inv(np.linalg.cholesky(Kx)); ev = lambda K: np.linalg.eigvalsh(Li@K@Li.conj().T); B = [D['exact_V'], D['exact_k']]; km, ke = exact.jack(B, lambda V, k: k/V); s = np.vdot(D['ring'], km)/np.vdot(D['ring'], D['ring'])
    print(f, '\nkappa integral against ring: rms difference/size', round(float(np.sqrt((abs(km - s*D['ring'])**2).sum()/(abs(s*D['ring'])**2).sum())), 4), 'pull', round(float(np.sqrt((abs(km - s*D['ring'])**2).sum()/(ke**2).sum())), 2))
    bad = D['bad']; print('exact ratios m_k/m1', np.round(rx[1:], 5), '\n             errors', np.round(rxe[1:], 5))
    for i, n in enumerate(D['names']):
        r, e, r0, e0, sg, mn = o[str(n)]; k3 = ev(D['KO'][i].mean(0)/D['VO'][i].mean()); print(f'{n:14s} sigma {sg:.4f} min-eig {mn:.4f} non-positive {bad[i]} m2/m1 {r[1]:.5f} +- {e[1]:.5f} ({100*(r[1]/rx[1]-1):+.2f}% of exact)  worst ratio {100*abs(r[1:]/rx[1:]-1).max():.2f}%  uncorrected {r0[1]:.5f}  route 3/exact {k3[0]:.3f} to {k3[-1]:.3f}')
    print('unsolved forms', np.round(q(D['un'].mean(0)/D['unV'].mean())[1:4], 4), 'K/exact', np.round(ev(D['un'].mean(0)/D['unV'].mean())[[0, -1]], 3), flush=True)
if __name__ == '__main__': [report(f) for f in sys.argv[1:]]
