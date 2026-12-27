# Routes 1 to 3 of PLAN.md for one target, all metrics stored by train.py.   python yukawa.py TARGET DIR
import sys, os, json, base64, time, numpy as np, exact, forms, solve, gn
SM = os.environ.get('SMOKE'); tag, d = sys.argv[1:3]; t0 = time.time(); c = exact.shape(tag); W = np.load(f'{d}/{tag}.npz'); say = lambda *a: print(*a, f'({time.time()-t0:.0f}s)', flush=True)
if SM: solve.SZ = gn.sizes(8, 2)
NF, NE, NX = (2000, 3000, 4000) if SM else (60000, 60000, 1000000); BL = [(1, 1, .1, 0)] if SM else [(2, 1, .1, 0), (1, 2, .1, 0), (1, 1, .1, 1), (1, 1, .01, 1)]
kr = exact.ring(c, forms.deformations(c)); names = ['untrained'] + sorted(W.files); ths = [None] + [W[k] for k in names[1:]]; F = solve.Forms(c, BL)
Ts = F.fit(ths, NF, 11); say('fit', Ts[0].shape); EV = F.evaluate(ths, Ts, NE, 12); say('evaluated'); best = names.index(max((k for k in names if k.startswith('scratch_0')), key=lambda k: int(k.split('_')[2])))
B = F.exact(Ts[best][0], NX, 13); say('exact'); un = np.concatenate([np.eye(11), np.zeros((Ts[0].shape[1] - 11, 11))]); un = F.evaluate([ths[best]], [np.array([un, un])], NE//6, 12)[0]
np.savez_compressed(f'{d}/yukawa_{tag}.npz', names=names, ring=kr, exact_V=B[0], exact_A=B[1], exact_S=B[2], exact_k=B[3], sigma=[e[3] for e in EV], mineig=[e[1] for e in EV], bad=[e[2] for e in EV], **{f'{q}': np.array([e[0][i] for e in EV]) for i, q in enumerate(('KO', 'Kg', 'VO', 'Vg'))}, un=np.array(un[0][1]), unV=un[0][3])
def dump(name, raw): s = base64.b64encode(raw).decode(); [print(f'DATA {name} {i//100000} {s[i:i+100000]}') for i in range(0, len(s), 100000)]
dump(f'yukawa_{tag}.npz', open(f'{d}/yukawa_{tag}.npz', 'rb').read()); [dump(f'{tag}_{k}.f4', W[k].astype('f4').tobytes()) for k in W.files if k.split('_')[1] == '0' and k.endswith(f"_{names[best].split('_')[2]}")]; say('printed')
import analyse; analyse.report(f'{d}/yukawa_{tag}.npz')
if tag == 'c0_0.2':                                                                # check 3: a larger basis must not move the answer
    ks = ['untrained', names[best], names[best].replace('scratch', 'village')]; F = solve.Forms(c, BL if SM else [(2, 2, .1, 0)] + BL[2:]); ths = [ths[names.index(k)] for k in ks]; Ts = F.fit(ths, NF, 11); EV = F.evaluate(ths, Ts, NE, 12)
    D = dict(np.load(f'{d}/yukawa_{tag}.npz')); D |= dict(names=ks, sigma=[e[3] for e in EV], mineig=[e[1] for e in EV], bad=[e[2] for e in EV], **{q: np.array([e[0][i] for e in EV]) for i, q in enumerate(('KO', 'Kg', 'VO', 'Vg'))})
    print('LARGER BASIS', Ts[0].shape[1], 'columns'); np.savez_compressed(f'{d}/larger_{tag}.npz', **D); analyse.report(f'{d}/larger_{tag}.npz'); dump(f'larger_{tag}.npz', open(f'{d}/larger_{tag}.npz', 'rb').read()); say('larger basis')
