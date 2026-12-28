# One target of PLAN.md: trains and stores the networks.   python train.py {base|target} VILLAGE [DIST] OUTDIR   (single precision, separate from the double precision Yukawa step)
import sys, os, zlib, numpy as np, jax, geo, gn, exact
SM = os.environ.get('SMOKE'); NT, NV, NK, ST = (1000, 500, 20000, 2) if SM else (45000, 5000, 1000000, 36); W, D = (8, 2) if SM else (96, 3); KEEP = (1, 2, 4, 8, 16, ST)
rng = lambda *a: np.random.default_rng(zlib.crc32(repr(a).encode()))
def data(tag): c = exact.shape(tag); P = geo.points(c, NT+NV, rng(tag, 'p')); k = np.float32(geo.kappa(c, NK, rng(tag, 'k'))[0]); return [{**{q: a[s] for q, a in P.items()}, 'kappa': k} for s in (slice(0, NT), slice(NT, None))]
ARM = os.environ.get('ARM', 'N')                                                   # N: plain. P: 30k extra training points near the almost-singular spots. S: the same points, and log|dp|^2 as network input (PLAN2.md)
def setarm(c): gn.CP = np.asarray(c.reshape(10, 10), 'c8') if ARM == 'S' else None; gn.S0 = float(np.median(geo.size2(geo.lines(c, 20000, np.random.default_rng(3)), c)))
if __name__ == '__main__':
    jax.config.update('jax_enable_x64', False); tag, out = sys.argv[1:3]; c = exact.shape(tag); setarm(c); T = gn.Trainer(W, D); DA = data(tag); R = {}
    if ARM != 'N':
        P = geo.arrays(geo.tail(c, 1000 if SM else 30000, 20000 if SM else 3000000, rng(tag, 'tail')), c); DA[0] = {**{q: np.concatenate([DA[0][q], P[q]]) for q in P}, 'kappa': DA[0]['kappa']}
    for sd in (0, 1):
        for start in (['scratch'] if '_' not in tag else ['scratch', 'village']):
            t0 = gn.init(T.sz, sd) if start == 'scratch' else np.load(f"{out}/{tag.split('_')[0]}.npz")[f'scratch_{sd}_{ST}']
            th, cur, tm = T.train(t0, *DA, ST, keep=KEEP); R |= {f'{start}_{sd}_{k}': v for k, v in T.kept.items()}
            if start == 'village': R[f'village_{sd}_0'] = t0
            print(f'TRAIN {ARM} {tag} {start} seed {sd} seconds {tm:.0f} curve', ' '.join(f'{x:.5f}' for x in cur), flush=True)
    np.savez(f'{out}/{tag}.part.npz', **R); os.replace(f'{out}/{tag}.part.npz', f'{out}/{tag}.npz')
