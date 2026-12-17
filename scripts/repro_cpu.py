# CPU reproduction of one headline number: warm-start vs scratch at eps=0.2, village A,
# shape r0.2_0. Same seeds, data, model, LR schedule and early stopping as convergence.py,
# but checkpoints every epoch (weights + Adam state + early-stopping counters) so a killed
# job resumes where it stopped. Run from a folder holding specialist_A.weights.h5:
#   python scripts/repro_cpu.py [--arms=warm,scratch] [--shape=0]
import os, sys, csv, time, json
sys.argv += ['--base=A']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convergence as C
import tensorflow as tf

arms = next((a.split('=')[1] for a in sys.argv if a.startswith('--arms=')), 'warm,scratch').split(',')
i = int(next((a.split('=')[1] for a in sys.argv if a.startswith('--shape=')), '0'))
eps = 0.2
base = C.recipe(C.BASE_SEED)
name = f'r{eps}_{i}'
t0 = time.time()
s = C.make_shape(name, C.recipe(500 + 10*C.BASE_SEED + i, base, eps))
print(f"sample+load {name}: {time.time()-t0:.0f}s, train points {len(s['d']['X_train'])}", flush=True)
dist = C.recipe_dist(s['c'], base)
spec = C.new_core(); spec.load_weights(C.SPEC); W = spec.get_weights()
summary_path = f'repro_cpu_{name}.json'
out = json.load(open(summary_path)) if os.path.exists(summary_path) else {'shape': name, 'dist': dist}

def run_arm(mode):
    init_w, lr = (W, C.LR_WARM) if mode == 'warm' else (None, C.LR)
    ckdir, state_p, rows_p = f'ckpt_{name}_{mode}', f'ckpt_{name}_{mode}/state.json', f'rows_{name}_{mode}.csv'
    k = C.new_core()
    if init_w is not None: k.set_weights(init_w)
    m = C.wrap(k, s['B'], lr)
    ck = tf.train.Checkpoint(core=k, opt=m.optimizer)
    if os.path.exists(state_p):
        st = json.load(open(state_p)); ck.restore(tf.train.latest_checkpoint(ckdir))
        print(f"   resuming {mode} at epoch {st['ep']}", flush=True)
    else:
        st = dict(ep=0, best=float('inf'), since=0, seconds=0.0)
        with open(rows_p, 'w', newline='') as f: csv.writer(f).writerow([eps, name, dist, mode, 0, C.sigma(m, s['d'])])
    while st['ep'] < C.E_MAX and st['since'] < C.PATIENCE:
        t1 = time.time(); st['ep'] += 1; ep = st['ep']
        m.optimizer.learning_rate.assign(lr * 0.5**(ep / C.HALF_LIFE))
        C.two_phase_epoch(m, s['d'])
        val = C.sigma(m, s['d'])
        if val < st['best'] - C.MIN_DELTA: st['best'], st['since'] = val, 0
        else: st['since'] += 1
        st['seconds'] += time.time() - t1; st['final'] = val
        with open(rows_p, 'a', newline='') as f: csv.writer(f).writerow([eps, name, dist, mode, ep, val])
        ck.save(f'{ckdir}/ck'); json.dump(st, open(state_p, 'w'))
        if ep in (1, 5) or ep % 10 == 0:
            print(f"      {mode:8s} ep {ep:3d}  sigma {val:.4f}  best {st['best']:.4f}  ({st['seconds']:.0f}s)", flush=True)
    return dict(epochs=st['ep'], final=st['final'], best=st['best'], seconds=st['seconds'],
                s_per_epoch=st['seconds']/max(st['ep'], 1))

for mode in arms:
    if mode in out: print(f"{mode} already done: {out[mode]}"); continue
    out[mode] = run_arm(mode)
    print(json.dumps(out[mode]), flush=True)
    json.dump(out, open(summary_path, 'w'), indent=1)
print(json.dumps(out, indent=1))
