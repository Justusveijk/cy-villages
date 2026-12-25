# Independent check: put a network trained by small_gn.py into cymetric's own PhiFSModel and score it there.
#   REPO=... [BASE=A] SHAPE=r0.2_0 W=runs/x.npz[,runs/y.npz adds a second network] python rescore.py   (needs specialist_{BASE}.weights.h5 and the sampled shape here)
import sys, os; sys.argv = ['x', '--base=' + os.environ.get('BASE', 'A')]; sys.path.insert(0, os.environ['REPO'] + '/scripts')
import numpy as np, tensorflow as tf, convergence as C
from cymetric.pointgen.pointgen_cicy import CICYPointGenerator
name = os.environ['SHAPE']; eps, i = map(float, name[1:].split('_')); b = C.recipe(C.BASE_SEED); c = b if eps == 0 else C.recipe(500+10*C.BASE_SEED+int(i), b, eps)
s = C.make_shape(name, c); c0 = c; NETS = []
for q in os.environ['W'].split(','):
    Z = np.load(q); th, sizes = Z['th'], list(Z['sizes']); P, k = [], 0   # same order as jax's ravel: (W, b) per layer
    for m, n in zip(sizes, sizes[1:]): P.append((th[k:k+m*n].reshape(m, n), th[k+m*n:k+m*n+n])); k += m*n + n
    assert k == len(th); NETS.append((P, (Z['coef'], float(Z['s0'])) if 's0' in Z else None))
EX3 = np.array(C.deg3(3))
def mono3(z):                                         # as in small_gn.py: cubic monomials (N, 10) and gradient (N, 3, 10)
    e = tf.ones_like(z); pw = tf.stack([e, z, z*z, z*z*z], 2); dp = tf.stack([0*z, e, 2*z, 3*z*z], 2)
    q, d = [tf.stack([tf.gather(t[:, i], EX3[:, i], axis=1) for i in range(3)], 0) for t in (pw, dp)]
    return q[0]*q[1]*q[2], tf.stack([d[0]*q[1]*q[2], q[0]*d[1]*q[2], q[0]*q[1]*d[2]], 1)
def sing(x, cs):                                      # log(s/s0 + c)
    P = tf.constant(cs[0], tf.complex64); u = [tf.complex(x[:, i:i+3], x[:, i+6:i+9]) for i in (0, 3)]
    u = [z/tf.cast(tf.sqrt(tf.reduce_sum(tf.math.real(z)**2 + tf.math.imag(z)**2, 1, keepdims=True)), tf.complex64) for z in u]
    (ma, da), (mb, db) = mono3(u[0]), mono3(u[1]); g = tf.concat([tf.einsum('nia,ab,nb->ni', da, P, mb), tf.einsum('na,ab,nib->ni', ma, P, db)], 1)
    return tf.math.log(tf.reduce_sum(tf.math.real(g)**2 + tf.math.imag(g)**2, 1, keepdims=True)/cs[1] + tf.constant([[.02, .2, 1.]]))
class Net(tf.keras.Model):
    def call(self, x, training=False):
        o = []
        for q in (0, 3):
            a, e = x[:, q:q+3], x[:, q+6:q+9]; n2 = tf.reduce_sum(a*a + e*e, 1, keepdims=True)
            o.append((a*a + e*e)/n2 - 1/3)
            o.append(tf.stack([a[:, u]*a[:, v] + e[:, u]*e[:, v] for u, v in ((0,1),(0,2),(1,2))], 1)/n2)
            o.append(tf.stack([e[:, u]*a[:, v] - a[:, u]*e[:, v] for u, v in ((0,1),(0,2),(1,2))], 1)/n2)
        out = 0.
        for P, cs in NETS:
            h = 2*tf.concat(o, 1)
            if cs is not None: h = tf.concat([h, sing(x, cs)], 1)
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
    bad = np.where(ev.min(1) <= 0)[0]                 # rank in |dp|^2 (0 = most singular) of the points where the metric is not positive
    sys.path.insert(0, os.environ['REPO'] + '/singular'); from focus import grad2
    q = grad2(X, c0).argsort().argsort()/len(X); print(f'{C.BASE} {name} {tag}: non-positive points {len(bad)}, ranks in s {np.round(np.sort(q[bad])[:10], 4)}, share of the squared error in the lowest 1% of s {np.sum((w*rc**2)[q < .01])/np.sum(w*rc**2):.3f}', flush=True)
print('saved sigma', float(Z['sigma'])); report('held-out', s['d']['X_val'], s['d']['y_val'])
d = f'fresh_{C.BASE}_{name}'                              # new points, never seen in training
if not os.path.exists(f'{d}/dataset.npz'):
    pg = CICYPointGenerator([C.MONOMIALS], [c], C.KMODULI, C.AMBIENT, verbose=0); np.random.seed(int(os.environ.get('PSEED', 777))); pg.prepare_dataset(int(os.environ.get('NFRESH', 10000)), d)
q = np.load(f'{d}/dataset.npz'); X = np.concatenate([q['X_train'], q['X_val']]); y = np.concatenate([q['y_train'], q['y_val']])
key = lambda q: set(map(bytes, q[:, :4].astype('f4').round(4)))     # extra points are stored in single precision
print('overlap with training points:', len(key(X) & key(np.concatenate([s['d']['X_train']] + [np.load(e)['X_train'] for e in os.environ.get('EXTRA', '').split(',') if e]))))
report('fresh', X, y)
