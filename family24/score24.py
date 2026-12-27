# Independent check: puts networks from optimizer/small_gn.py into cymetric's own PhiFSModel and scores them on fresh points.
# Without TRAIN it is a zero-shot test: a village network applied as it is, only reading the new shape's polynomial for its near-singular input.
#   REPO=... VILLAGE=P SHAPE=r0.2_0 FRESH=f.npz TRAIN=a.npz,b.npz W=runs/x.npz,runs/y.npz python score24.py
import sys, os; sys.path.insert(0, os.environ['REPO'] + '/family24')
import numpy as np, tensorflow as tf, shapes24 as S
from cymetric.models.tfhelper import prepare_tf_basis
from cymetric.models.tfmodels import PhiFSModel
v, name = os.environ['VILLAGE'], os.environ['SHAPE']; c = S.coeffs(v, name); F = np.load(os.environ['FRESH']); X, y = F['X'].astype('f4'), F['y']
TR = [t for t in os.environ.get('TRAIN', '').split(',') if t]; kap = float(np.load(TR[0])['kappa']) if TR else float(F['kappa']); med = np.median(S.grad2(X, c))
B = prepare_tf_basis(np.load((TR[0] if TR else os.environ['FRESH']) + '.basis', allow_pickle=True))
def key(q): return set(map(bytes, q[:, [1, 2, 3, 4, 7, 9]].astype('f4').round(4)))
if TR: print(f'{v} {name}: fresh points also in training {len(key(X) & key(np.concatenate([np.load(t)["X_train"] for t in TR])))}', flush=True)
def monos(z, E):                                  # (N, len(E)) values and (N, n, len(E)) gradient, by repeated multiplication as in optimizer/rescore.py
    n, d, e = z.shape[1], int(E[0].sum()), tf.ones_like(z); pw = [e]
    for _ in range(d): pw.append(pw[-1]*z)
    dp = tf.stack([0*z] + [k*pw[k-1] for k in range(1, d+1)], 2); pw = tf.stack(pw, 2); q, g = [[tf.gather(t[:, i], E[:, i], axis=1) for i in range(n)] for t in (pw, dp)]
    prod = lambda t: __import__('functools').reduce(lambda a, b: a*b, t)
    return prod(q), tf.stack([prod([g[i] if i == j else q[i] for i in range(n)]) for j in range(n)], 1)
class Net(tf.keras.Model):
    def __init__(self, f):
        super().__init__(); Z = np.load(f); th, sz, k = Z['th'], list(Z['sizes']), 0; self.P = []; self.cs = None
        if 's0' in Z: assert not TR or np.allclose(Z['coef'].ravel(), c, atol=1e-6); self.cs = (tf.constant(c.reshape(3, 35), tf.complex64), float(Z['s0']) if TR else med)
        for m, n in zip(sz, sz[1:]): self.P.append((th[k:k+m*n].reshape(m, n), th[k+m*n:k+m*n+n])); k += m*n + n
        assert k == len(th)
    def call(self, x, training=False):          # no tf.abs on complex numbers: TensorFlow drops part of its second derivative
        z = [tf.complex(x[:, s:s+n], x[:, 6+s:6+s+n]) for s, n in ((0, 2), (2, 4))]; z = [q/tf.cast(tf.sqrt(tf.reduce_sum(tf.math.real(q)**2 + tf.math.imag(q)**2, 1, keepdims=True)), tf.complex64) for q in z]; o = []
        for q in z:
            n = q.shape[1]; iu = [(i, j) for i in range(n) for j in range(i+1, n)]; h = tf.einsum('ni,nj->nij', q, tf.math.conj(q))
            o += [tf.math.real(tf.linalg.diag_part(h)) - 1/n, tf.stack([tf.math.real(h[:, i, j]) for i, j in iu], 1), tf.stack([tf.math.imag(h[:, i, j]) for i, j in iu], 1)]
        h = 2*tf.concat(o, 1)
        if self.cs:
            (ma, da), (mb, db) = monos(z[0], S.E1), monos(z[1], S.E3); C, s0 = self.cs; g = tf.concat([tf.einsum('nia,ab,nb->ni', da, C, mb), tf.einsum('na,ab,nib->ni', ma, C, db)], 1)
            h = tf.concat([h, tf.math.log(tf.reduce_sum(tf.math.real(g)**2 + tf.math.imag(g)**2, 1, keepdims=True)/s0 + tf.constant([[.02, .2, 1.]]))], 1)
        for W, b in self.P[:-1]: h = tf.tanh(h@W + b)
        return 0.1*(h@self.P[-1][0])
s = S.grad2(X, c); rank = s.argsort().argsort()/len(s); w = y[:, -2]
for f in os.environ['W'].split(','):
    m = PhiFSModel(Net(f), B, alpha=[1.]*5); g = np.concatenate([m(tf.constant(X[j:j+1000])).numpy() for j in range(0, len(X), 1000)])
    r = np.linalg.det(g).real/(kap*y[:, -1]); e = np.linalg.eigvalsh(g).min(1); k = (w*r).sum()/w.sum(); q = abs(1 - r/k); bad = np.where(e <= 0)[0]
    t = float(tf.reduce_mean(m.compute_transition_loss(tf.constant(X[:3000]))))
    print(f'{v} {name} {os.path.basename(f)[:-4]}: sigma {q.mean():.5f} weighted {(w*q).sum()/w.sum():.5f} uncorrected {abs(1-r).mean():.5f} c {k:.4f} non-positive {len(bad)} min eig {e.min():.2e} patch {t:.1e} n {len(X)}'
          f' | ranks of bad {np.round(np.sort(rank[bad])[:5], 4)} share of squared error in lowest 1% of s {(w*q*q)[rank < .01].sum()/(w*q*q).sum():.3f}', flush=True)
