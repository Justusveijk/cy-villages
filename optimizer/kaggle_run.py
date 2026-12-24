# Kaggle script kernel for the GPU part of PLAN.md (2x T4). Only the log is needed: every result is printed.
import subprocess, os, sys, time, re
W = '/kaggle/working'; R = f'{W}/repo'; X = f'{W}/work'; T0 = time.time()
def sh(c, env=None):
    print(f'$ {c[:300]}', flush=True); r = subprocess.run(['bash', '-c', c], cwd=W, env={**os.environ, **(env or {})}); print(f'[{r.returncode}, {time.time()-T0:.0f}s]', flush=True)
    if r.returncode: sys.exit(r.returncode)
sh('nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/cy311 --python 3.11 --python-preference only-managed -q && uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && '
   'uv pip install --python /kaggle/cy311/bin/python -q "git+https://github.com/pythoncymetric/cymetric.git" "numpy<2" && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" h5py && '
   f'git clone -q --depth 1 -b claude/project-thread-5oh4lk https://github.com/Justusveijk/cy-villages.git {R} && mkdir -p {X} && cp {R}/weights/*.h5 {X}/')
sh("/kaggle/jx/bin/python -c 'import jax; print(jax.devices()); assert jax.devices()[0].platform == \"gpu\"'")
shapes = dict(base='r0_0', r02_0='r0.2_0', r02_1='r0.2_1', r08_0='r0.8_0')
sh(f'cd {X}; ' + ' '.join(f'SHAPE={s} OUT={o}.npz REPO={R} CUDA_VISIBLE_DEVICES= /kaggle/cy311/bin/python {R}/optimizer/prepare.py > {o}.log 2>&1 &' for o, s in shapes.items()) + ' wait; tail -qn1 *.log; ls *.npz | wc -l')
def batch(jobs):                                  # two GPUs, one queue each
    qs = [jobs[0::2], jobs[1::2]]
    ps = [subprocess.Popen(['bash', '-c', '; '.join(f'/kaggle/jx/bin/python {R}/optimizer/small_gn.py --batch=0 --steps=2000 {j} > {t}.out 2>&1' for t, j in q)], cwd=X, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}) for g, q in enumerate(qs) if q]
    [p.wait() for p in ps]; out = {}
    for t, _ in jobs:
        s = open(f'{X}/{t}.out').read(); print(f'\n### {t} ({time.time()-T0:.0f}s)\n{s[-6000:]}', flush=True)
        m = re.findall(r'^final (\S+) (\S+)', s, re.M); out[t] = float(m[-1][1]) if m else 9.
    return out
sizes = {'64x2': (64, 2), '128x2': (128, 2), '64x3': (64, 3), '96x3': (96, 3)}
r = batch([(f'base_{k}', f'--data=base.npz --width={w} --depth={d} --seconds=780 --tag=base_{k}') for k, (w, d) in sizes.items()])
best = min(sizes, key=lambda k: r[f'base_{k}']); w, d = sizes[best]; print('BASE', r, 'KEPT', best, flush=True)
r2 = batch([(f'{s}_{i}', f'--data={s}.npz --width={w} --depth={d} --seconds=600 --tag={s}_{i} --init=' + (f'runs/base_{best}.npz' if i == 'village' else 'none')) for s in ('r02_0', 'r02_1', 'r08_0') for i in ('scratch', 'village')])
print('SUMMARY', best, r, r2, f'{time.time()-T0:.0f}s')
