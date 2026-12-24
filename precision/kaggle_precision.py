# Kaggle script kernel for precision/PLAN.md (2x T4). Only the log is needed: every result is printed.
import subprocess, os, sys, time, re, threading
from concurrent.futures import ThreadPoolExecutor
W = '/kaggle/working'; R = f'{W}/repo'; X = f'{W}/work'; T0 = time.time()
def sh(c):
    print(f'$ {c[:300]}', flush=True); r = subprocess.run(['bash', '-c', c], cwd=W); print(f'[{r.returncode}, {time.time()-T0:.0f}s]', flush=True)
    if r.returncode: sys.exit(r.returncode)
sh('nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/cy311 --python 3.11 --python-preference only-managed -q && uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && '
   'uv pip install --python /kaggle/cy311/bin/python -q "git+https://github.com/pythoncymetric/cymetric.git" "numpy<2" && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" h5py && '
   f'git clone -q --depth 1 -b claude/project-thread-765l5b https://github.com/Justusveijk/cy-villages.git {R} && mkdir -p {X} && cp {R}/weights/*.h5 {X}/')
sh("/kaggle/jx/bin/python -c 'import jax; print(jax.devices()); assert jax.devices()[0].platform == \"gpu\"'")
JX, TFP, S = '/kaggle/jx/bin/python', '/kaggle/cy311/bin/python', 'r0.2_0'
def run(c, gpu=''):
    return subprocess.run(['bash', '-c', c], cwd=X, env={**os.environ, 'REPO': R, 'BASE': 'A', 'CUDA_VISIBLE_DEVICES': gpu, 'TF_CPP_MIN_LOG_LEVEL': '3'}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
def sample(c): print(run(c).strip().splitlines()[-1], f'({time.time()-T0:.0f}s)', flush=True)
CH = range(1, 9)
with ThreadPoolExecutor(4) as e:
    list(e.map(sample, [f'SHAPE={s} OUT={s}.npz {TFP} {R}/optimizer/prepare.py' for s in ('r0_0', S)] + [f'SHAPE={S} CHUNK={k} OUT=x{k}.npz {TFP} {R}/precision/more_points.py' for k in CH]))
print(run(f"""{JX} -c "
import numpy as np
k = lambda q: set(map(bytes, q[:, :4].round(6)))
s = [k(np.load(f)['X_train']) for f in ['{S}.npz'] + [f'x{{i}}.npz' for i in range(1, 9)]]
print('distinct training points', len(set().union(*s)), 'of', sum(map(len, s)))" """), flush=True)
EX = '--fitk=1 --extra=' + ','.join(f'x{k}.npz' for k in CH)
done = {}; ev = {t: threading.Event() for t in ('base0', 'base1', 'A0', 'A1', 'B0', 'B1', 'C0', 'D0', 'E0')}
def train(tag, sec, seed, gpu, args, data=S, need=()):
    [ev[q].wait() for q in need]
    if any(done.get(q) is None for q in need): print(f'### {tag} skipped, {need} failed', flush=True); ev[tag].set(); return
    o = run(f'{JX} {R}/optimizer/small_gn.py --batch=0 --steps=2000 --width=96 --depth=3 --data={data}.npz --seconds={sec} --seed={seed} --tag={tag} {args}', gpu)
    m = re.findall(r'^final (\S+) (\S+)', o, re.M); done[tag] = float(m[-1][1]) if m else None
    print(f'\n### {tag} ({time.time()-T0:.0f}s)\n' + ('\n'.join(l for l in o.splitlines() if re.match(r'\s*(1|2|5|\d*0) +|params|final|kappa|training', l)) if m else o[-2500:]), flush=True); ev[tag].set()
def guard(jobs, gpu):
    for j in jobs:
        try: train(*j[:3], gpu, *j[3:])
        except Exception as x: print('###', j[0], 'error', x, flush=True); ev[j[0]].set()
g0 = [('base0', 450, 0, '', 'r0_0'), ('A0', 600, 0, '--init=runs/base0.npz', S, ('base0',)), ('B0', 3600, 0, f'--init=runs/A0.npz {EX}', S, ('A0',)),
      ('C0', 3600, 10, f'--frozen=runs/B0.npz {EX}', S, ('B0',)), ('E0', 600, 10, '--frozen=runs/A0.npz --fitk=1', S, ('A0',))]
g1 = [('base1', 450, 1, '', 'r0_0'), ('A1', 600, 1, '--init=runs/base1.npz', S, ('base1',)), ('B1', 3600, 1, f'--init=runs/A1.npz {EX}', S, ('A1',)),
      ('D0', 3600, 0, f'--init=runs/B0.npz {EX}', S, ('B0',))]
with ThreadPoolExecutor(2) as e: list(e.map(guard, [g0, g1], '01'))
print('SUMMARY held-out', done, f'{time.time()-T0:.0f}s', flush=True)
def score(tw):
    t, w = tw; o = run(f'NFRESH=20000 SHAPE={S} W={w} {TFP} {R}/optimizer/rescore.py')
    print('\n'.join(f'{t} | {l}' for l in o.splitlines() if re.search('sigma|overlap|Error', l)), flush=True)
jobs = [(t, {'C0': 'runs/B0.npz,runs/C0.npz', 'E0': 'runs/A0.npz,runs/E0.npz'}.get(t, f'runs/{t}.npz')) for t in ('A0', 'A1', 'B0', 'B1', 'C0', 'D0', 'E0') if done.get(t)]
if jobs: score(jobs[0])                             # samples the fresh points once, the rest reuse them
with ThreadPoolExecutor(3) as e: list(e.map(score, jobs[1:]))
print('DONE', f'{time.time()-T0:.0f}s')
