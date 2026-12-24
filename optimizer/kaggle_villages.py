# Kaggle script kernel for the four-village run in PLAN.md (2x T4). Only the log is needed: every result is printed.
import subprocess, os, sys, time, re
W = '/kaggle/working'; R = f'{W}/repo'; X = f'{W}/work'; T0 = time.time()
def sh(c, env=None):
    print(f'$ {c[:300]}', flush=True); r = subprocess.run(['bash', '-c', c], cwd=W, env={**os.environ, **(env or {})}); print(f'[{r.returncode}, {time.time()-T0:.0f}s]', flush=True)
    if r.returncode: sys.exit(r.returncode)
sh('nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/cy311 --python 3.11 --python-preference only-managed -q && uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && '
   'uv pip install --python /kaggle/cy311/bin/python -q "git+https://github.com/pythoncymetric/cymetric.git" "numpy<2" && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" h5py && '
   f'git clone -q --depth 1 -b claude/project-thread-5oh4lk https://github.com/Justusveijk/cy-villages.git {R} && mkdir -p {X} && cp {R}/weights/*.h5 {X}/')
sh("/kaggle/jx/bin/python -c 'import jax; print(jax.devices()); assert jax.devices()[0].platform == \"gpu\"'")
from concurrent.futures import ThreadPoolExecutor
JX, TFP = '/kaggle/jx/bin/python', '/kaggle/cy311/bin/python'
V, SH, SEEDS = 'ABCD', ['r0.2_0', 'r0.2_1', 'r0.8_0'], [0, 1]
def run(c, gpu=''):
    r = subprocess.run(['bash', '-c', c], cwd=X, env={**os.environ, 'REPO': R, 'CUDA_VISIBLE_DEVICES': gpu}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return r.stdout
def sample(a):
    v, s = a; o = run(f'BASE={v} SHAPE={s} OUT={v}_{s}.npz {TFP} {R}/optimizer/prepare.py'); print(v, s, 'old specialist, no training:', o.strip().splitlines()[-1], flush=True)
with ThreadPoolExecutor(4) as e: list(e.map(sample, [(v, s) for v in V for s in ['r0_0'] + SH]))
print(f'sampled {time.time()-T0:.0f}s', flush=True)
fin = {}
def train(tag, data, sec, seed, init, gpu):
    o = run(f'{JX} {R}/optimizer/small_gn.py --batch=0 --steps=2000 --width=96 --depth=3 --data={data}.npz --seconds={sec} --seed={seed} --tag={tag} --init={init}', gpu)
    m = re.findall(r'^final (\S+) (\S+)', o, re.M); fin[tag] = float(m[-1][1]) if m else None
    print(f'\n### {tag} ({time.time()-T0:.0f}s)\n' + ('\n'.join(l for l in o.splitlines() if re.match(r'\s*(1|2|5|10|20|30|40|50) +|params|final', l)) if m else o[-1500:]), flush=True)
def village(a):                                   # one GPU per village at a time
    v, gpu = a
    for sd in SEEDS:
        train(f'{v}_base_{sd}', f'{v}_r0_0', 450, sd, 'none', gpu)
        for s in SH:
            train(f'{v}_{s}_village_{sd}', f'{v}_{s}', 240, sd, f'runs/{v}_base_{sd}.npz', gpu)
            train(f'{v}_{s}_scratch_{sd}', f'{v}_{s}', 480, sd, 'none', gpu)
def queue(gpu): [village((v, gpu)) for v in V[int(gpu)::2]]
with ThreadPoolExecutor(2) as e: list(e.map(queue, '01'))
print('SUMMARY', fin, f'{time.time()-T0:.0f}s', flush=True)
def score(a):
    v, s = a; o = run(f'BASE={v} SHAPE={s} W=runs/{v}_{s}_village_0.npz {TFP} {R}/optimizer/rescore.py')
    print('\n'.join(l for l in o.splitlines() if re.search('sigma|overlap|Error', l)), flush=True)
with ThreadPoolExecutor(4) as e: list(e.map(score, [(v, s) for v in V for s in SH]))
print('DONE', f'{time.time()-T0:.0f}s')
