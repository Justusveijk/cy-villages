# Train one shape and store every step.   ARM=S|N python train.py BASE[:axis:distance] SEED... OUTDIR   (e.g. n0 0 1 out, or n0:8:0.2 0 out)
import sys, os, time, zlib, numpy as np, shapes, geo, gn
SM = os.environ.get('SMOKE'); ARM = os.environ.get('ARM', 'S'); NT, NV, NK, ST = (1000, 1000, 40000, 3) if SM else (45000, 5000, 1000000, 36); W, D = (8, 2) if SM else (96, 3)
tag, *sd, out = sys.argv[1:]; rng = lambda *a: np.random.default_rng(zlib.crc32(repr(a).encode())); b, *x = tag.split(':'); c, M = shapes.centre(b)
if x: c = shapes.step(c, shapes.move(M, shapes.night_axis(b, int(x[0]))), float(x[1]))
s0 = float(np.median(geo.size2(geo.lines(c, 20000, np.random.default_rng(3)), c)))
if ARM == 'S': gn.CP = np.asarray(c.reshape(10, 10), 'c8'); gn.S0 = s0
P = geo.points(c, NT+NV, rng(tag, 'p')); k = np.float32(geo.kappa(c, NK, rng(tag, 'k'))[0]); TR, VA = [{**{q: a[s] for q, a in P.items()}, 'kappa': k} for s in (slice(0, NT), slice(NT, None))]
if ARM == 'S': X = geo.arrays(geo.tail(c, 1000 if SM else 30000, 20000 if SM else 3000000, rng(tag, 'tail')), c); TR = {**{q: np.concatenate([TR[q], X[q]]) for q in X}, 'kappa': k}
T = gn.Trainer(W, D); R = {}
for s in map(int, sd):
    th, cur, tm = T.train(gn.init(T.sz, s), TR, VA, ST, keep=range(1, ST+1)); R |= {f'w{s}': np.array([T.kept[i] for i in range(1, ST+1)]), f'curve{s}': cur}
    print(f'TRAIN {ARM} {tag} seed {s} seconds {tm:.0f} curve', ' '.join(f'{v:.5f}' for v in cur), flush=True)
np.savez(f"{out}/{ARM}_{tag.replace(':', '_')}.npz", **R)
