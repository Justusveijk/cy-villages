# Night 11: classical metric fitted on a 12-shape village, zero-shot radius vs the single-shape metric.
#   python pooled.py fit | eval <eps,...>
import os, sys, numpy as np
_a = sys.argv[1:]; sys.argv = [sys.argv[0], '--k=3', '--ntrain=60000', '--nval=30000']
import bicubic_balanced as B, bicubic_sampler as S
WD = '../2026-12-26'; c0 = S.recipe(0)

def light(c, n, seed):
    z, J, om2 = S.patch(c, S.sample(c, n, seed)); G1, G2 = S.fs_blocks(z, J)
    w = om2 / S.mixed(G1, G2)[:, 1]; s = (z[:, None, :] ** B.MK[None]).prod(-1)
    return dict(s=s, w=w / w.mean())

if __name__ == '__main__':
    if _a[0] == 'fit':
        vs = [light(S.recipe(5000 + i, c0, 0.05), 10000, 50 + i) for i in range(12)]
        pooled = dict(s=np.concatenate([v['s'] for v in vs]), w=np.concatenate([v['w'] for v in vs]))
        A, it = B.solve(pooled, np.eye(B.NK)); np.save(f'{WD}/A_pooled.npy', A)
        Ab, itb = B.solve(B.data(c0, 60000, 1), np.eye(B.NK)); np.save(f'{WD}/A_single.npy', Ab)
        va = B.data(c0, 30000, 2)
        print(f'pooled iters {it}; on base: sigma pooled {B.sigma(va, A):.4f}, single {B.sigma(va, Ab):.4f}')
    else:
        Ap, As = np.load(f'{WD}/A_pooled.npy'), np.load(f'{WD}/A_single.npy')
        for e in [float(x) for x in _a[1].split(',')]:
            c = S.recipe(1000 + int(100 * e), c0, e)            # rep 0 recipes of nights 9-10
            tr, va = B.data(c, 60000, 70 + int(100 * e)), B.data(c, 30000, 80 + int(100 * e))
            Ao, _ = B.solve(tr, np.eye(B.NK)); so = B.sigma(va, Ao)
            print(f'eps {e}: own {so:.4f}  single-shape penalty {B.sigma(va, As)/so:.3f}  pooled penalty {B.sigma(va, Ap)/so:.3f}', flush=True)
