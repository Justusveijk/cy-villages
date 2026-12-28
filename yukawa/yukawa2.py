# PLAN2.md: the metric route again for repaired networks, with the exact numbers of the first run.   ARM=P|S python yukawa2.py TARGET DIR
import sys, os, base64, time, numpy as np, exact, solve, gn, train, analyse
SM = os.environ.get('SMOKE'); tag, d = sys.argv[1:3]; t0 = time.time(); c = exact.shape(tag); train.setarm(c); solve.SZ = gn.sizes(8, 2) if SM else gn.sizes(96, 3); W = np.load(f'{d}/{tag}.npz'); say = lambda *a: print(*a, f'({time.time()-t0:.0f}s)', flush=True)
names = [k for k in sorted(W.files) if int(k.split('_')[2]) in (0, 4, train.ST)]; ths = [W[k] for k in names]; F = solve.Forms(c, [(1, 1, .1, 0)] if SM else [(2, 1, .1, 0), (1, 2, .1, 0), (1, 1, .1, 1), (1, 1, .01, 1)]); N = 2000 if SM else 60000
Ts = F.fit(ths, N, 11); say('fit'); EV = F.evaluate(ths, Ts, N, 12); O = np.load(f'{os.path.dirname(os.path.abspath(__file__))}/results/yukawa_{tag}.npz'); f = f'{d}/repair{train.ARM}_{tag}.npz'
np.savez_compressed(f, **{k: O[k] for k in O.files if k.startswith('exact') or k in ('ring', 'un', 'unV')}, names=names, sigma=[e[3] for e in EV], mineig=[e[1] for e in EV], bad=[e[2] for e in EV], **{q: np.array([e[0][i] for e in EV]) for i, q in enumerate(('KO', 'Kg', 'VO', 'Vg'))})
def dump(name, raw): s = base64.b64encode(raw).decode(); [print(f'DATA {name} {i//100000} {s[i:i+100000]}') for i in range(0, len(s), 100000)]
dump(os.path.basename(f), open(f, 'rb').read()); [dump(f'{train.ARM}_{tag}_{k}.f4', W[k].astype('f4').tobytes()) for k in names if k in (f'village_0_{train.ST}', f'scratch_0_{train.ST}')]; print('ARM', train.ARM); analyse.report(f); say('done')
