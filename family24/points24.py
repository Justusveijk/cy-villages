# Samples points on one (2,4) shape with cymetric and precomputes pullbacks for optimizer/small_gn.py --amb=1,3 --deg=2,4.
#   REPO=... VILLAGE=P SHAPE=r0.2_0 KIND=train|fresh|select SEED=1 N=50000 OUT=x.npz python points24.py
# fast_pool draws candidates in one vectorised step (cymetric solves them one by one), because 200,000 are needed per shape and only their positions matter.
# train: 90% training and 10% held-out points. fresh: scoring points, coordinates only.
# select (needs TRAIN=the shape's train file): draws N candidates, keeps the NF with the smallest |dp|^2 and precomputes their pullbacks.
import sys, os, shutil; sys.path.insert(0, os.environ['REPO'] + '/family24')
import numpy as np, shapes24 as S
v, name, kind, out = [os.environ[k] for k in ('VILLAGE', 'SHAPE', 'KIND', 'OUT')]; c = S.coeffs(v, name)
from cymetric.pointgen.pointgen_cicy import CICYPointGenerator
pg = CICYPointGenerator([S.MONOMIALS], [c], S.KMODULI, S.AMBIENT, verbose=0); d = f'data_{out}'
np.random.seed(int(os.environ.get('SEED', 0)) + 7919*(kind == 'fresh') + 104729*(kind == 'select'))     # after the constructor, which reseeds numpy
def fast_pool(n):                                 # half the points from lines in P3 (4 roots), half from lines in P1 (2 roots), like cymetric's two assignments
    g = lambda m, k: np.random.normal(size=(m, k)) + 1j*np.random.normal(size=(m, k)); C = c.reshape(3, 35); mon = lambda z, E: np.prod(z[..., None, :]**E, -1); o = []
    for deg, m in ((2, n//2), (4, n - n//2)):
        a, b, a2, b2 = g(m, 2), g(m, 4), g(m, 2), g(m, 4); t = np.exp(2j*np.pi*np.arange(deg+1)/(deg+1))
        at = lambda t: (a + t[:, None]*a2, b) if deg == 2 else (a, b + t[:, None]*b2)
        q = np.stack([np.einsum('na,ab,nb->n', mon(u, S.E1), C, mon(w, S.E3), optimize=True) for u, w in (at(np.full(m, x)) for x in t)], 1)
        k = np.fft.fft(q, axis=1)/(deg+1)         # coefficients of the polynomial in t, constant term first
        M = np.zeros((m, deg, deg), complex); M[:, np.arange(1, deg), np.arange(deg-1)] = 1; M[:, :, -1] = -k[:, :-1]/k[:, -1:]
        u, w = at(np.linalg.eigvals(M)[:, 0]); o.append(np.concatenate([u, w], 1))
    z = pg._rescale_points(np.concatenate(o)); ok = abs(pg.cy_condition(z)).max(1) < 1e-8; z = z[ok]; return np.concatenate([z.real, z.imag], 1)
if kind != 'select':
    kappa = float(pg.prepare_dataset(int(os.environ['N']), d)); q = np.load(f'{d}/dataset.npz')
    X, y = [np.concatenate([q[f'{a}_train'], q[f'{a}_val']]) for a in 'Xy']
else:
    X = fast_pool(int(os.environ['N'])); s = S.grad2(X, c); i = np.argsort(s)[:int(os.environ['NF'])]; chosen = s[i].max()/np.median(s)
    print(f'pool {v} {name}: {len(s)} points, s/median at quantiles 0.1% 1% 15%:', np.round(np.quantile(s, [.001, .01, .15])/np.median(s), 3), f'largest chosen {chosen:.3f}'); X = X[i]
    z = X[:, :6] + 1j*X[:, 6:]; om = pg.holomorphic_volume_form(z); y = np.stack([np.full(len(z), np.nan), abs(om)**2], 1)     # no weights: --fitk must not be used with these
if kind != 'select': pg.prepare_basis(d, kappa=kappa); shutil.copy(f'{d}/basis.pickle', f'{out}.basis')     # score24.py and select reuse it
if kind == 'fresh': shutil.rmtree(d, ignore_errors=True); np.savez(out, X=X, y=y, kappa=kappa); print(f'{kind} {v} {name}: {len(X)} points, kappa {kappa:.7f}'); sys.exit()
import tensorflow as tf
from cymetric.models.tfhelper import prepare_tf_basis
from cymetric.models.tfmodels import PhiFSModel
B = prepare_tf_basis(np.load((out if kind == 'train' else os.environ['TRAIN']) + '.basis', allow_pickle=True)); m = PhiFSModel(tf.keras.Sequential([tf.keras.Input((12,)), tf.keras.layers.Dense(1)]), B, alpha=[1.]*5)
def pre(X):
    pb, fs = [], []
    for j in range(0, len(X), 5000):
        x = tf.constant(X[j:j+5000], tf.float32); p = m.pullbacks(x); pb.append(p.numpy()); fs.append(m.fubini_study_pb(x, pb=p).numpy())
    return np.concatenate(pb), np.concatenate(fs)
def pack(X, y, k): pb, fs = pre(X); return {f'X_{k}': X.astype('f4'), f'om_{k}': y[:, -1].astype('f4'), f'w_{k}': y[:, -2].astype('f4'), f'pb_{k}': pb, f'fs_{k}': fs}
if kind == 'select': np.savez(out, **pack(X, y, 'train'))
else:
    n = len(q['X_train']); r = {**pack(X[:n], y[:n], 'train'), **pack(X[n:], y[n:], 'val')}; np.savez(out, kappa=np.float32(kappa), coef=c, **r)
    f = np.linalg.det(r['fs_train']).real/(kappa*r['om_train']); w = r['w_train']; s = S.grad2(X, c)
    # The volume is topological, so the weighted mean of det g_FS/(kappa Omega) must be 1. This tests weights, pullbacks and intersection numbers together.
    print(f'train {v} {name}: {n} + {len(X)-n} points, kappa {kappa:.7f}, volume of (1,1) {pg.vol_j_norm}, weighted mean of the Fubini-Study ratio {(w*f).sum()/w.sum():.4f}, its sigma {abs(1-f).mean():.4f}, min s/median {s.min()/np.median(s):.4f}')
shutil.rmtree(d, ignore_errors=True)
