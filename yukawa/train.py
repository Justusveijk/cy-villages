# One target of PLAN.md: trains and stores the networks.   python train.py {base|target} VILLAGE [DIST] OUTDIR   (single precision, separate from the double precision Yukawa step)
import sys, os, zlib, numpy as np, jax, geo, gn, exact; jax.config.update("jax_enable_x64", False)
SM = os.environ.get('SMOKE'); NT, NV, NK, ST = (1000, 500, 20000, 2) if SM else (45000, 5000, 1000000, 36); W, D = (8, 2) if SM else (96, 3); KEEP = (1, 2, 4, 8, 16, ST)
rng = lambda *a: np.random.default_rng(zlib.crc32(repr(a).encode()))
def data(tag): c = exact.shape(tag); P = geo.points(c, NT+NV, rng(tag, 'p')); k = np.float32(geo.kappa(c, NK, rng(tag, 'k'))[0]); return [{**{q: a[s] for q, a in P.items()}, 'kappa': k} for s in (slice(0, NT), slice(NT, None))]
if __name__ == '__main__':
    tag, out = sys.argv[1:3]; T = gn.Trainer(W, D); DA = data(tag); R = {}
    for sd in (0, 1):
        for start in (['scratch'] if '_' not in tag else ['scratch', 'village']):
            t0 = gn.init(T.sz, sd) if start == 'scratch' else np.load(f"{out}/{tag.split('_')[0]}.npz")[f'scratch_{sd}_{ST}']
            th, cur, tm = T.train(t0, *DA, ST, keep=KEEP); R |= {f'{start}_{sd}_{k}': v for k, v in T.kept.items()}
            if start == 'village': R[f'village_{sd}_0'] = t0
            print(f'TRAIN {tag} {start} seed {sd} seconds {tm:.0f} curve', ' '.join(f'{x:.5f}' for x in cur), flush=True)
    np.savez(f'{out}/{tag}.part.npz', **R); os.replace(f'{out}/{tag}.part.npz', f'{out}/{tag}.npz')
