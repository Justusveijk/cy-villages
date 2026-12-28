# Village minus scratch on the same points (paired jackknife; Kx is redrawn from its own points, where most of its error cancels against the exact ratio), and the exact ratio against the one from volume Omega.   python paired.py FILE...
import sys, numpy as np, exact, analyse
for f in sys.argv[1:]:
    D, Kx, Kxe, rx, rxe, o = analyse.table(f); n = list(map(str, D['names'])); q = lambda K: (lambda m: m/m[0])(exact.ratios(K, D['ring'])); g = lambda i: [D[k][i] for k in ('KO', 'Kg', 'VO', 'Vg')]; r2 = lambda a, K: q(analyse.carry(a[1]/a[3], a[0]/a[2], K)); X = [D['exact_' + k] for k in 'VASk']; ke = lambda *a: exact.assemble(*a)[0]; last = max(int(k.split('_')[2]) for k in n[1:])
    i3 = n.index(f'scratch_0_{last}'); print(f.split('/')[-1], 'exact m2/m1', f'{rx[1]:.4f} +- {rxe[1]:.4f}', ' volume Omega, finite basis', *('%.4f +- %.4f' % (a[1], b[1]) for a, b in [exact.jack(g(i3), lambda *a: q(a[0]/a[2]))]))
    for s in (0, 1):
        i, j = n.index(f'village_{s}_{last}'), n.index(f'scratch_{s}_{last}'); F = lambda a, K: np.array([r2(a[:4], K)/r2(a[4:], K), r2(a[:4], K)/q(K), r2(a[4:], K)/q(K)]) - 1; G = g(i) + g(j)
        v, e1 = exact.jack(G, lambda *a: F(a, Kx)); e2 = exact.jack(X, lambda *a: F([x.mean(0) for x in G], ke(*a)))[1]; (d, dv, ds), (e, ve, se) = v, np.hypot(e1, e2); w = abs(d[1:]).argmax() + 1
        print(f'  seed {s}: village/scratch - 1 = {100*d[1]:+.2f} +- {100*e[1]:.2f}%   village/exact {100*dv[1]:+.2f} +- {100*ve[1]:.2f}%   scratch/exact {100*ds[1]:+.2f} +- {100*se[1]:.2f}%   worst of ten, village/scratch: m{w+1}/m1 {100*d[w]:+.2f} +- {100*e[w]:.2f}%')
