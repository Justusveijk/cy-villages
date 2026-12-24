# Independent check: put a network trained by small_gn.py into cymetric's own PhiFSModel and score it there.
#   REPO=... [BASE=A] SHAPE=r0.2_0 W=runs/x.npz[,runs/y.npz adds a second network] python rescore.py   (needs specialist_{BASE}.weights.h5 and the sampled shape here)
import sys, os; sys.argv = ['x', '--base=' + os.environ.get('BASE', 'A')]; sys.path.insert(0, os.environ['REPO'] + '/scripts')
import numpy as np, tensorflow as tf, convergence as C
from cymetric.pointgen.pointgen_cicy import CICYPointGenerator
name = os.environ['SHAPE']; eps, i = map(float, name[1:].split('_')); b = C.recipe(C.BASE_SEED); c = b if eps == 0 else C.recipe(500+10*C.BASE_SEED+int(i), b, eps)
s = C.make_shape(name, c); NETS = []
for q in os.environ['W'].split(','):
    Z = np.load(q); th, sizes = Z['th'], list(Z['sizes']); P, k = [], 0   # same order as jax's ravel: (W, b) per layer
    for m, n in zip(sizes, sizes[1:]): P.append((th[k:k+m*n].reshape(m, n), th[k+m*n:k+m*n+n])); k += m*n + n
    assert k == len(th); NETS.append(P)
class Net(tf.keras.Model):
    def call(self, x, training=False):
        o = []
        for q in (0, 3):
            a, e = x[:, q:q+3], x[:, q+6:q+9]; n2 = tf.reduce_sum(a*a + e*e, 1, keepdims=True)
            o.append((a*a + e*e)/n2 - 1/3)
            o.append(tf.stack([a[:, u]*a[:, v] + e[:, u]*e[:, v] for u, v in ((0,1),(0,2),(1,2))], 1)/n2)
            o.append(tf.stack([e[:, u]*a[:, v] - a[:, u]*e[:, v] for u, v in ((0,1),(0,2),(1,2))], 1)/n2)
        out = 0.
        for P in NETS:
            h = 2*tf.concat(o, 1)
            for W, bb in P[:-1]: h = tf.tanh(h@W + bb)
            out = out + 0.1*(h@P[-1][0])
        return out
m = C.wrap(Net(), s['B'], 1e-3)
def report(tag, X, y):
    X = X.astype('f4'); g = np.concatenate([m(tf.constant(X[j:j+1000])).numpy() for j in range(0, len(X), 1000)])
    r = np.linalg.det(g).real/(float(m.kappa)*y[:, -1]); ev = np.linalg.eigvalsh(g)
    t = float(tf.reduce_mean(m.compute_transition_loss(tf.constant(X[:5000]))))
    w = y[:, -2]
    c = np.sum(w*r)/w.sum(); rc = np.abs(1 - r/c)     # the volume is topological, so the weighted mean ratio should be 1; c measures the error in kappa
    print(f'{C.BASE} {name} {tag}: kappa-corrected sigma {rc.mean():.5f} weighted {np.sum(w*rc)/w.sum():.5f} c {c:.5f} |',
          f' sigma {np.abs(1-r).mean():.5f}  weighted {np.sum(w*np.abs(1-r))/w.sum():.5f}  patch loss {t:.2e}  smallest eigenvalue {ev.min():.2e}  points {len(X)}', flush=True)
print('saved sigma', float(Z['sigma'])); report('held-out', s['d']['X_val'], s['d']['y_val'])
d = f'fresh_{C.BASE}_{name}'                              # new points, never seen in training
if not os.path.exists(f'{d}/dataset.npz'):
    pg = CICYPointGenerator([C.MONOMIALS], [c], C.KMODULI, C.AMBIENT, verbose=0); np.random.seed(int(os.environ.get('PSEED', 777))); pg.prepare_dataset(int(os.environ.get('NFRESH', 10000)), d)
q = np.load(f'{d}/dataset.npz'); X = np.concatenate([q['X_train'], q['X_val']]); y = np.concatenate([q['y_train'], q['y_val']])
print('overlap with training points:', len(set(map(bytes, X[:, :4].round(6))) & set(map(bytes, s['d']['X_train'][:, :4].round(6)))))
report('fresh', X, y)
