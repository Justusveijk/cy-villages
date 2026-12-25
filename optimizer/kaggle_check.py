# Kaggle script kernel for the checks in PLAN.md after the first GPU run (2x T4). Only the log is needed: every result is printed.
import subprocess, os, sys, time, re
W = '/kaggle/working'; R = f'{W}/repo'; X = f'{W}/work'; T0 = time.time()
def sh(c, env=None):
    print(f'$ {c[:300]}', flush=True); r = subprocess.run(['bash', '-c', c], cwd=W, env={**os.environ, **(env or {})}); print(f'[{r.returncode}, {time.time()-T0:.0f}s]', flush=True)
    if r.returncode: sys.exit(r.returncode)
sh('nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/cy311 --python 3.11 --python-preference only-managed -q && uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && '
   'uv pip install --python /kaggle/cy311/bin/python -q "git+https://github.com/pythoncymetric/cymetric.git" "numpy<2" && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" h5py && '
   f'git clone -q --depth 1 -b claude/project-thread-5oh4lk https://github.com/Justusveijk/cy-villages.git {R} && mkdir -p {X} && cp {R}/weights/*.h5 {X}/')
sh("/kaggle/jx/bin/python -c 'import jax; print(jax.devices()); assert jax.devices()[0].platform == \"gpu\"'")
shapes = dict(base='r0_0', r02_0='r0.2_0')
sh(f'cd {X}; ' + ' '.join(f'SHAPE={s} OUT={o}.npz REPO={R} CUDA_VISIBLE_DEVICES= /kaggle/cy311/bin/python {R}/optimizer/prepare.py > {o}.log 2>&1 &' for o, s in shapes.items()) + ' wait; tail -qn1 *.log; ls *.npz | wc -l')
def batch(jobs):                                  # two GPUs, one queue each
    qs = jobs; jobs = [j for q in qs for j in q]
    ps = [subprocess.Popen(['bash', '-c', '; '.join(("timeout 900 bash -c 'until [ -f runs/base.npz ]; do sleep 2; done'; " if 'init' in j else '') + f'/kaggle/jx/bin/python {R}/optimizer/small_gn.py --batch=0 --steps=2000 --width=96 --depth=3 {j} > {t}.out 2>&1' for t, j in q)], cwd=X, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)}) for g, q in enumerate(qs) if q]
    [p.wait() for p in ps]; out = {}
    for t, _ in jobs:
        s = open(f'{X}/{t}.out').read(); print(f'\n### {t} ({time.time()-T0:.0f}s)\n{s[-1500:]}', flush=True)
        m = re.findall(r'^final (\S+) (\S+)', s, re.M); out[t] = float(m[-1][1]) if m else 9.
    return out
r = batch([[('base', '--data=base.npz --seconds=600 --tag=base'), ('village', '--data=r02_0.npz --seconds=300 --tag=village --init=runs/base.npz')],
           [('adam', '--data=r02_0.npz --opt=adam --seconds=600 --tag=adam'), ('adam_village', '--data=r02_0.npz --opt=adam --lr=3e-4 --seconds=300 --tag=adam_village --init=runs/base.npz')]])
print('SUMMARY', r)
for t in ('village', 'adam', 'adam_village'):
    sh(f'cd {X}; REPO={R} SHAPE=r0.2_0 W=runs/{t}.npz CUDA_VISIBLE_DEVICES= /kaggle/cy311/bin/python {R}/optimizer/rescore.py 2>&1 | grep -E "sigma|overlap|Error"')
