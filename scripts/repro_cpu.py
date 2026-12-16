# CPU reproduction of one headline number: warm-start vs scratch at eps=0.2, village A,
# shape r0.2_0 (same seeds, data, model, LR schedule and early stopping as convergence.py).
# Run from a work folder that holds specialist_A.weights.h5. Times sampling and each epoch.
#   python scripts/repro_cpu.py [--arms=warm,scratch] [--shape=0]
import os, sys, csv, time, json
sys.argv += ['--base=A']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convergence as C
import numpy as np

arms = next((a.split('=')[1] for a in sys.argv if a.startswith('--arms=')), 'warm,scratch').split(',')
i = int(next((a.split('=')[1] for a in sys.argv if a.startswith('--shape=')), '0'))
eps = 0.2
base = C.recipe(C.BASE_SEED)
name = f'r{eps}_{i}'
t0 = time.time()
s = C.make_shape(name, C.recipe(500 + 10*C.BASE_SEED + i, base, eps))
t_sample = time.time() - t0
print(f"sample+load {name}: {t_sample:.0f}s, train points {len(s['d']['X_train'])}", flush=True)
dist = C.recipe_dist(s['c'], base)
core = C.new_core(); core.load_weights(C.SPEC); W = core.get_weights()
out = {'shape': name, 'dist': dist, 'sample_s': t_sample, 'threads': os.cpu_count()}
for mode in arms:
    init_w, lr = (W, C.LR_WARM) if mode == 'warm' else (None, C.LR)
    rows = []; t1 = time.time()
    ep, val, best = C.finetune_to_plateau(s, init_w, lr, False, rows, (eps, name, dist, mode))
    dt = time.time() - t1
    with open('repro_cpu_log.csv', 'a', newline='') as f: csv.writer(f).writerows(rows)
    out[mode] = dict(epochs=ep, final=val, best=best, seconds=dt, s_per_epoch=dt/max(ep, 1))
    print(json.dumps(out[mode]), flush=True)
json.dump(out, open(f'repro_cpu_{name}.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
