# Village minus scratch on the same points (paired jackknife), and the exact ratio against the one from volume Omega.   python paired.py FILE...
import sys, numpy as np, exact, analyse
for f in sys.argv[1:]:
    D, Kx, Kxe, rx, rxe, o = analyse.table(f); n = list(map(str, D['names'])); q = lambda K: (lambda m: m/m[0])(exact.ratios(K, D['ring'])); g = lambda i: [D[k][i] for k in ('KO', 'Kg', 'VO', 'Vg')]; r2 = lambda a: q(analyse.carry(a[1]/a[3], a[0]/a[2], Kx)); last = max(int(k.split('_')[2]) for k in n[1:])
    i3 = n.index(f'scratch_0_{last}'); print(f.split('/')[-1], 'exact m2/m1', f'{rx[1]:.4f} +- {rxe[1]:.4f}', ' volume Omega, finite basis', *('%.4f +- %.4f' % (a[1], b[1]) for a, b in [exact.jack(g(i3), lambda *a: q(a[0]/a[2]))]))
    for s in (0, 1):
        i, j = n.index(f'village_{s}_{last}'), n.index(f'scratch_{s}_{last}'); d, e = exact.jack(g(i) + g(j), lambda *a: r2(a[:4])/r2(a[4:]) - 1); w = abs(d[1:]).argmax() + 1
        ve, se = [np.hypot(o[n[k]][1][1], rxe[1]*o[n[k]][0][1]/rx[1])/rx[1] for k in (i, j)]
        print(f'  seed {s}: village/scratch - 1 = {100*d[1]:+.2f} +- {100*e[1]:.2f}%   village/exact {100*(o[n[i]][0][1]/rx[1]-1):+.2f} +- {100*ve:.2f}%   scratch/exact {100*(o[n[j]][0][1]/rx[1]-1):+.2f} +- {100*se:.2f}%   worst of ten, village/scratch: m{w+1}/m1 {100*d[w]:+.2f} +- {100*e[w]:.2f}%')
