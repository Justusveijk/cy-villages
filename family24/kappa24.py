# Independent value of kappa from the known density of the line sampler. Usage: python kappa24.py MILLIONS SEED [DATA.npz]
# With a data file from points24.py, only that shape is computed and the kappa in the file is replaced.
# Lines in P3 over a random P1 point have density w1 w3^2, lines in P1 over a random P3 point have density w3^3 (Shiffman-Zelditch).
# On the (2,4) hypersurface those forms integrate to 12 and 2 (det g_FS counts 14 = 12 + 2), and g_FS = g1 + g3 with g1 of rank 1.
import sys; from geometry24 import *
def kappa(c, millions, seed):
    rng = np.random.default_rng(seed); W = []; T = []
    while sum(map(len, W)) < millions*1e6:
        X = lines(c, 60000, rng); J, g, el = pullback(X, c); F = fs(X, J); om = 1/abs(g[np.arange(len(X)), el])**2
        J3 = J.copy(); J3[:, :, :2] = 0; d3 = np.linalg.det(fs(X, J3)).real; d = np.linalg.det(F).real
        p = (d3/2 + 2*(d - d3)/12)/3                                             # one third of the points lie on lines in P1
        W.append(om/p); T.append(d/p)
    W, T = np.concatenate(W), np.concatenate(T); B = np.array([b.mean() for b in np.array_split(np.random.default_rng(0).permutation(W), 20)])
    k = 14/W.mean(); return k, f'{len(W)} points, volume of (1,1) {T.mean():.4f} (exact 14), kappa {k:.7f} +- {k*B.std()/20**.5/W.mean():.7f}'
if __name__ == '__main__':
    MM, seed = float(sys.argv[1]), int(sys.argv[2])
    if len(sys.argv) > 3:
        D = dict(np.load(sys.argv[3])); k, t = kappa(D['coef'], MM, seed); old = float(D['kappa']); D['kappa'] = np.float32(k); np.savez(sys.argv[3], **D)
        print(f'kappa {sys.argv[3]}: {t}, replaces {old:.7f}, ratio {k/old:.4f}')
    else:
        for v in 'PQ':
            for name in ('r0_0', 'r0.2_0', 'r0.2_1'): print(f'{v} {name}:', kappa(S.coeffs(v, name), MM, seed)[1], flush=True)
