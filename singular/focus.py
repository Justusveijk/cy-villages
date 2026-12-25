# Picks extra training points from a pool: python focus.py SHAPE.npz POOL1.npz,POOL2.npz N OUT   -> OUT_F.npz (smallest |dp|^2), OUT_U.npz (random). numpy only.
import sys, itertools, numpy as np
def grad2(X, coef):                               # |dp|^2 as in optimizer/small_gn.py, for all points
    C = coef.reshape(10, 10); E = np.array([m for m in itertools.product(range(4), repeat=3) if sum(m) == 3]); o = []
    for i in range(0, len(X), 10000):
        x = X[i:i+10000].astype('f8'); u = [x[:, k:k+3] + 1j*x[:, k+6:k+9] for k in (0, 3)]; u = [z/np.linalg.norm(z, axis=1, keepdims=True) for z in u]; r = []
        for z in u:
            pw = np.stack([z**0, z, z**2, z**3], 2); dp = np.stack([0*z, z**0, 2*z, 3*z**2], 2); q, d = pw[:, np.arange(3), E], dp[:, np.arange(3), E]
            r.append((q.prod(2), np.stack([np.prod([d[:, :, k] if k == j else q[:, :, k] for k in range(3)], 0) for j in range(3)], 1)))
        (ma, da), (mb, db) = r; g = np.concatenate([np.einsum('nia,ab,nb->ni', da, C, mb, optimize=True), np.einsum('na,ab,nib->ni', ma, C, db, optimize=True)], 1); o.append((abs(g)**2).sum(1))
    return np.concatenate(o)
if __name__ == '__main__':
    f, pool, n, out = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3]), sys.argv[4]; D = np.load(f); P = [np.load(p) for p in pool]
    P = {k: np.concatenate([p[k] for p in P]) for k in ('X_train', 'om_train', 'w_train', 'pb_train', 'fs_train')}; s = grad2(P['X_train'], D['coef']); s0 = np.median(grad2(D['X_train'], D['coef']))
    F = np.argsort(s)[:n]; U = np.random.default_rng(0).choice(len(s), n, replace=False)
    for t, i in (('F', F), ('U', U)): np.savez(f'{out}_{t}.npz', **{k: v[i] for k, v in P.items()})
    print(f'pool {len(s)} points; s/s0 quantiles 0.1% 1% 15% 50%:', np.round(np.quantile(s, [.001, .01, .15, .5])/s0, 4), 'largest chosen', round(s[F].max()/s0, 4), flush=True)
