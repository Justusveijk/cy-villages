# Zero-shot test of the fixed coordinate form on specialist A (CPU is enough). See canon/PLAN.md.
# Run from a folder holding specialist_A.weights.h5:  python canon/zeroshot.py
import os, sys, csv, time, numpy as np, tensorflow as tf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canon import MONOMIALS, align, act, random_gauge, dist, unit
tf.get_logger().setLevel('ERROR'); tfk = tf.keras
from cymetric.pointgen.pointgen_cicy import CICYPointGenerator
from cymetric.models.tfhelper import prepare_tf_basis
from cymetric.models.tfmodels import PhiFSModel
from cymetric.models.metrics import TotalLoss, SigmaLoss

N_POINTS = int(os.environ.get('N_POINTS', 20000)); DATA = f'canon_data_{N_POINTS}'; LOG = 'canon_zeroshot_log.csv'
AMBIENT = np.array([2, 2]); KMODULI = np.ones(2)

def recipe(seed, base=None, eps=0.0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=100) + 1j*rng.normal(size=100); c /= np.linalg.norm(c)
    if base is not None: c = base + eps*c; c /= np.linalg.norm(c)
    return c
def make_shape(name, coeffs, pseed=0):
    d = f'{DATA}/{name}'
    if not os.path.exists(os.path.join(d, 'basis.pickle')):
        pg = CICYPointGenerator([MONOMIALS], [coeffs], KMODULI, AMBIENT, verbose=0)   # sets numpy seed 2021
        if pseed: np.random.seed(pseed)                                                  # so reseed after it
        kappa = pg.prepare_dataset(N_POINTS, d); pg.prepare_basis(d, kappa=kappa)
        np.save(os.path.join(d, 'coeffs.npy'), coeffs)
    data = np.load(os.path.join(d, 'dataset.npz'))
    X = np.concatenate([data['X_train'], data['X_val']]); y = np.concatenate([data['y_train'], data['y_val']])
    return X, y, prepare_tf_basis(np.load(os.path.join(d, 'basis.pickle'), allow_pickle=True))

core = tfk.Sequential([tfk.Input(shape=(12,))] + [tfk.layers.Dense(256, activation='gelu') for _ in range(4)] + [tfk.layers.Dense(1, use_bias=False)])
core.load_weights('specialist_A.weights.h5')
def sigma_of(name, c, pseed=0):
    X, y, B = make_shape(name, c, pseed)
    m = PhiFSModel(core, B, alpha=[1.]*5); m.compile(custom_metrics=[TotalLoss(), SigmaLoss()], optimizer=tfk.optimizers.legacy.Adam(1e-3))
    return float(m.evaluate(X, y, batch_size=2000, verbose=0)[1])

base = recipe(0)
jobs = []   # (group, eps, shape, arm, recipe, point seed)
for i in range(3):
    c = recipe(100 + i, base, 0.05); A, B = random_gauge(0.3, 40 + i); cg = unit(act(c, A, B))
    jobs += [('inject', 0.05, f'A_{i}', 'original', c, 0), ('inject', 0.05, f'A_{i}', 'changed', cg, 0),
             ('inject', 0.05, f'A_{i}', 'changed_aligned', None, 0)]
for eps in [0.1, 0.2, 0.4, 0.8]:
    for i in range(3):
        c = recipe(500 + i, base, eps)
        jobs += [('radius', eps, f'r{eps}_{i}', 'raw', c, 0), ('radius', eps, f'r{eps}_{i}', 'aligned', 'GL', 0),
                 ('radius', eps, f'r{eps}_{i}', 'aligned_U', 'U', 0)]
for ps in [11, 12, 13]:   # point-sampling noise (seed fixed after the generator's own seeding)
    jobs += [('noise', 0.2, 'r0.2_0', f'raw_s{ps}', recipe(500, base, 0.2), ps)]

done = set()
if os.path.exists(LOG): done = {(r[0], r[2], r[3]) for r in csv.reader(open(LOG)) if r[0] != 'group'}
else: csv.writer(open(LOG, 'w', newline='')).writerow(['group', 'eps', 'shape', 'arm', 'dist_to_base', 'sigma', 'seconds'])
raw = None
for g, eps, s, arm, c, ps in jobs:
    if c is None: c = 'GL'
    if isinstance(c, str): c = align(raw, base, group=c)[0]   # aligned version of the last raw recipe
    else: raw = c
    if (g, s, arm) in done: continue
    t = time.time(); sg = sigma_of(f'{s}_{arm}', c, ps); d = dist(c, base)
    csv.writer(open(LOG, 'a', newline='')).writerow([g, eps, s, arm, f'{d:.4f}', f'{sg:.5f}', f'{time.time()-t:.0f}'])
    print(f'{g:7s} {s:8s} {arm:16s} dist {d:.3f} sigma {sg:.4f} ({time.time()-t:.0f}s)', flush=True)
print('done')
