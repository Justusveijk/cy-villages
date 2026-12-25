# Kaggle script kernel for singular/PLAN.md (2x T4). Only the log is needed: every result is printed.
import subprocess, os, sys, time, re
from concurrent.futures import ThreadPoolExecutor
W = '/kaggle/working'; R = f'{W}/repo'; X = f'{W}/work'; T0 = time.time()
def sh(c):
    print(f'$ {c[:300]}', flush=True); r = subprocess.run(['bash', '-c', c], cwd=W); print(f'[{r.returncode}, {time.time()-T0:.0f}s]', flush=True)
    if r.returncode: sys.exit(r.returncode)
sh('nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/cy311 --python 3.11 --python-preference only-managed -q && uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && '
   'uv pip install --python /kaggle/cy311/bin/python -q "git+https://github.com/pythoncymetric/cymetric.git" "numpy<2" && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" h5py && '
   f'git clone -q --depth 1 -b claude/project-thread-765l5b https://github.com/Justusveijk/cy-villages.git {R} && mkdir -p {X} && cp {R}/weights/*.h5 {X}/ && git -C {R} log -1 --format=%H')
sh("/kaggle/jx/bin/python -c 'import jax; print(jax.devices()); assert jax.devices()[0].platform == \"gpu\"'")
JX, TFP, S = '/kaggle/jx/bin/python', '/kaggle/cy311/bin/python', 'r0.2_0'
def run(c, gpu=''):
    return subprocess.run(['bash', '-c', c], cwd=X, env={**os.environ, 'REPO': R, 'CUDA_VISIBLE_DEVICES': gpu, 'TF_CPP_MIN_LOG_LEVEL': '3'}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
def sample(a): v, s = a; print(v, s, run(f'BASE={v} SHAPE={s} OUT={v}_{s}.npz {TFP} {R}/optimizer/prepare.py').strip().splitlines()[-1], f'({time.time()-T0:.0f}s)', flush=True)
with ThreadPoolExecutor(4) as e: list(e.map(sample, [(v, s) for v in 'AB' for s in ('r0_0', S)]))
OPT = {'N': '', 'S': '--sing=coef', 'W': '--sing=coef_wrong'}; fin = {}
def train(tag, data, sec, seed, arm, init, gpu):
    o = run(f'{JX} {R}/optimizer/small_gn.py --batch=0 --steps=2000 --width=96 --depth=3 --data={data}.npz --seconds={sec} --seed={seed} --tag={tag} --init={init} {OPT[arm]}', gpu)
    m = re.findall(r'^final (\S+) (\S+)', o, re.M); fin[tag] = float(m[-1][1]) if m else None
    print(f'\n### {tag} ({time.time()-T0:.0f}s)\n' + ('\n'.join(l for l in o.splitlines() if re.match(r'\s*(1|2|5|\d*0) +|params|final', l)) if m else o[-2500:]), flush=True)
def queue(a):
    v, gpu = a
    for arm, sd in (('N', 0), ('S', 0), ('W', 0), ('N', 1), ('S', 1)):
        try: train(f'{v}{arm}{sd}_base', f'{v}_r0_0', 450, sd, arm, 'none', gpu); train(f'{v}{arm}{sd}', f'{v}_{S}', 600, sd, arm, f'runs/{v}{arm}{sd}_base.npz', gpu)
        except Exception as x: print('###', v, arm, sd, 'error', x, flush=True)
with ThreadPoolExecutor(2) as e: list(e.map(queue, [('A', '0'), ('B', '1')]))
print('SUMMARY held-out', fin, f'{time.time()-T0:.0f}s', flush=True)
def score(t):
    o = run(f'NFRESH=20000 BASE={t[0]} SHAPE={S} W=runs/{t}.npz {TFP} {R}/optimizer/rescore.py'); print('\n'.join(f'{t} | {l}' for l in o.splitlines() if re.search('sigma|overlap|Error', l)), flush=True)
J = [t for t in fin if '_' not in t and fin[t]]
with ThreadPoolExecutor(2) as e: list(e.map(score, [t for t in J if t[1:] == 'N0']))      # samples the fresh points once per village
with ThreadPoolExecutor(3) as e: list(e.map(score, [t for t in J if t[1:] != 'N0']))
print('DONE', f'{time.time()-T0:.0f}s')
