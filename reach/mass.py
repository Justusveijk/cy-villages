# Part 3 of PLAN.md: m2/m1 with a centre's S networks used untrained on a neighbour, against the exact value.   python mass.py c0_0.1 DIR
import sys, os, base64, numpy as np, shapes, exact, forms, solve, gn, geo, analyse
SM = os.environ.get('SMOKE'); tag, d = sys.argv[1:3]; c = exact.shape(tag); N = np.load(f"{d}/S_{tag.split('_')[0]}.npz"); names = ['village_0_0', 'village_1_0']; ths = [N['w0'][-1], N['w1'][-1]]
gn.CP = np.asarray(c.reshape(10, 10), 'c8'); gn.S0 = float(np.median(geo.size2(geo.lines(c, 20000, np.random.default_rng(3)), c))); solve.SZ = gn.sizes(8, 2) if SM else gn.sizes(96, 3)
NF, NE, NX = (2000, 3000, 4000) if SM else (60000, 60000, 1000000); F = solve.Forms(c, [(1, 1, .1, 0)] if SM else [(2, 1, .1, 0), (1, 2, .1, 0), (1, 1, .1, 1), (1, 1, .01, 1)])
kr = exact.ring(c, forms.deformations(c)); Ts = F.fit(ths, NF, 11); EV = F.evaluate(ths, Ts, NE, 12); B = F.exact(Ts[0][0], NX, 13); un = np.concatenate([np.eye(11), np.zeros((Ts[0].shape[1] - 11, 11))]); un = F.evaluate([ths[0]], [np.array([un, un])], NE//6, 12)[0]; f = f'{d}/mass_{tag}.npz'
np.savez_compressed(f, names=names, ring=kr, exact_V=B[0], exact_A=B[1], exact_S=B[2], exact_k=B[3], sigma=[e[3] for e in EV], mineig=[e[1] for e in EV], bad=[e[2] for e in EV], **{q: np.array([e[0][i] for e in EV]) for i, q in enumerate(('KO', 'Kg', 'VO', 'Vg'))}, un=np.array(un[0][1]), unV=un[0][3])
print('MASS', tag); analyse.report(f); s = base64.b64encode(open(f, 'rb').read()).decode(); [print(f'DATA mass_{tag}.npz {i//100000} {s[i:i+100000]}') for i in range(0, len(s), 100000)]
