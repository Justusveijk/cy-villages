# One extra chunk of 50k training points for a shape, precomputed for optimizer/small_gn.py (--extra=...).
#   REPO=... [BASE=A] SHAPE=r0.2_0 CHUNK=1 [NCHUNK=50000] OUT=x1.npz python more_points.py
# cymetric's generator reseeds numpy in its constructor, so the seed is set after it; otherwise every chunk is the same points.
import sys, os; sys.argv = ['x', '--base=' + os.environ.get('BASE', 'A')]; sys.path.insert(0, os.environ['REPO'] + '/scripts')
import numpy as np, tensorflow as tf, convergence as C
from cymetric.pointgen.pointgen_cicy import CICYPointGenerator
from cymetric.models.tfhelper import prepare_tf_basis
name, k = os.environ['SHAPE'], int(os.environ['CHUNK']); eps, i = map(float, name[1:].split('_')); b = C.recipe(C.BASE_SEED)
c = b if eps == 0 else C.recipe(500 + 10*C.BASE_SEED + int(i), b, eps); d = f'chunk_{C.BASE}_{name}_{k}'
pg = CICYPointGenerator([C.MONOMIALS], [c], C.KMODULI, C.AMBIENT, verbose=0); np.random.seed(1000 + k)
kappa = pg.prepare_dataset(int(os.environ.get('NCHUNK', 50000)), d); pg.prepare_basis(d, kappa=kappa)
q = np.load(f'{d}/dataset.npz'); X = np.concatenate([q['X_train'], q['X_val']]).astype('f4'); y = np.concatenate([q['y_train'], q['y_val']])
m = C.wrap(C.new_core(), prepare_tf_basis(np.load(f'{d}/basis.pickle', allow_pickle=True)), 1e-3); pb, fs = [], []
for j in range(0, len(X), 5000):
    x = tf.constant(X[j:j+5000]); p = m.pullbacks(x); pb.append(p.numpy()); fs.append(m.fubini_study_pb(x, pb=p).numpy())
np.savez(os.environ['OUT'], X_train=X, om_train=y[:, -1].astype('f4'), w_train=y[:, -2].astype('f4'), pb_train=np.concatenate(pb), fs_train=np.concatenate(fs))
print(f'chunk {k}: {len(X)} points, kappa {float(kappa):.8f}, first point {X[0, :3]}')
