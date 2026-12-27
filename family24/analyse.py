# Prints the numbers PLAN.md asks for from results/kaggle_family24.log, or those of PLAN5.md: python family24/analyse.py [LOG]
import re, os, sys, itertools, numpy as np
L = open(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)) + '/results/kaggle_family24.log').read(); cur, sc, zs, ov = {}, {}, {}, []
for t, c in re.findall(r'^### (\S+) .*\n  seconds:held-out sigma (.*)$', L, re.M): cur[t] = np.array([[float(x) for x in q.split(':')] for q in c.split(' (')[0].split()])
for v, s, t, a, w, u, c, b, e in re.findall(r'^([PQ]) (\S+) (\S+): sigma (\S+) weighted (\S+) uncorrected (\S+) c (\S+) non-positive (\d+) min eig (\S+)', L, re.M):
    (zs if 'base' in t else sc)[(v, s, t.split('_')[1] if 'base' not in t else t)] = [float(a), float(w), float(u), float(c), int(b), float(e)]
print('overlap of fresh and training points:', re.findall(r'also in training (\d+)', L), ' largest patch loss', max(map(float, re.findall(r'patch (\S+)', L)))); print('FS ratio', re.findall(r'Fubini-Study ratio (\S+),', L))
print('\nshape arm: sigma weighted uncorrected c non-positive min-eig held-out')
for k in sorted(sc): print(*k, *sc[k], cur[f'{k[0]}_{k[2]}_{k[1]}'][-1, 1])
N = ['r0.2_0', 'r0.2_1']; g = lambda v, a, i, S=N: np.mean([sc[(v, s, f'{a}{d}')][i] for s in S for d in (0, 1)])
for v in 'PQ': print(f'\n1. {v} V at 0.2: sigma {g(v,"V",0):.4f} weighted {g(v,"V",1):.4f} uncorrected {g(v,"V",2):.4f}, non-positive points', [sc[(v, s, f'V{d}')][4] for s in N for d in (0, 1)], f'| S {g(v,"S",0):.4f} {g(v,"S",1):.4f} {g(v,"S",2):.4f}', [sc[(v, s, f'S{d}')][4] for s in N for d in (0, 1)])
def first(t, y): c = cur[t]; i = np.where(c[:, 1] <= y)[0]; return c[i[0], 0] if len(i) else np.inf
for S, n in ((N, '0.2'), (['r0.8_0'], '0.8')):
    if (('P', S[0], 'V0') not in sc): continue
    P = [(v, s, d) for v in 'PQ' for s in S for d in (0, 1)]
    for i, m in ((0, 'corrected'), (2, 'uncorrected'), (1, 'weighted')): q = np.array([sc[(v, s, f'V{d}')][i]/sc[(v, s, f'S{d}')][i] - 1 for v, s, d in P]); print(f'2. eps {n} V vs S, {m}: {q.mean()*100:+.1f}%, pairs', np.round(q*100, 1), 'median', np.round(np.median(q)*100, 1))
    h = np.array([cur[f'{v}_V{d}_{s}'][-1, 1]/cur[f'{v}_S{d}_{s}'][-1, 1] - 1 for v, s, d in P]); print(f'   held-out {h.mean()*100:+.1f}%')
    k = 0
    for v, s, d in P: y = 1.1*cur[f'{v}_S{d}_{s}'][-1, 1]; a, b = first(f'{v}_V{d}_{s}', y), first(f'{v}_S{d}_{s}', y); k += a <= b/2; print(f'   {v} {s} seed {d}: level {y:.4f} V {a:.0f}s S {b:.0f}s ratio {a/b:.2f}')
    print('   at most half:', k, 'of', len(P), 'median ratio', round(float(np.median([first(f'{v}_V{d}_{s}', y)/first(f'{v}_S{d}_{s}', y) for v, s, d in P for y in [1.1*cur[f'{v}_S{d}_{s}'][-1, 1]]])), 2)); k = 0
    for v in 'PQ':
        for s in S: y = 1.1*cur[f'{v}_S0_{s}'][-1, 1]; a, b, c = [first(f'{v}_{t}0_{s}', y) for t in 'VXS']; k += a <= b/2; print(f'3. {v} {s}: V {a:.0f}s X {b:.0f}s S {c:.0f}s, V/X {a/b:.2f}, final fresh X {sc[(v, s, "X0")][0]:.4f} V {sc[(v, s, "V0")][0]:.4f}')
    print('   at most half:', k)
E = [.02, .05, .1, .2, .4, .8]
for i, m in ((0, 'corrected'), (2, 'uncorrected')):
    for v, u in ('PQ', 'QP'):
        o = [np.mean([zs[(v, f'r{e}_{j}', f'{v}_base0')][i] for j in (2, 3)]) for e in E]; x = [np.mean([zs[(v, f'r{e}_{j}', f'{u}_base0')][i] for j in (2, 3)]) for e in E]
        print(f'4. {v} {m}: centre {zs[(v, "r0_0", f"{v}_base0")][i]:.4f} own', np.round(o, 4), 'other', np.round(x, 3), 'log slopes', np.round(np.diff(np.log(o))/np.diff(np.log(E)), 2), f'other/own at 0.2 {x[3]/o[3]:.1f}')
