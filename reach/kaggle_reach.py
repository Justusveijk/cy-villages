# Kaggle script kernel for reach/PLAN.md (2x T4). Everything needed is printed.   SMOKE=1 REPO=... PY=... for a tiny CPU run.
import subprocess, os, sys, time, threading, glob, gzip, base64, numpy as np
T0 = time.time(); SM = os.environ.get('SMOKE'); BR = 'claude/project-thread-t9otnt'; W = '/tmp/smoke_reach' if SM else '/kaggle/working'; R = os.environ.get('REPO', f'{W}/repo'); PY = os.environ.get('PY', '/kaggle/jx/bin/python'); LIMIT = 5*3600; FAILED = []; O = f'{W}/nets'
os.makedirs(O, exist_ok=True)
if not SM:
    r = subprocess.run(['bash', '-c', 'nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" scipy && '
        f'git clone -q --depth 1 -b {BR} https://github.com/Justusveijk/cy-villages.git {R} && git -C {R} log -1 --format=%H && /kaggle/jx/bin/python -c "import jax; print(jax.devices()); assert len(jax.devices()) == 2 and jax.devices()[0].platform == \'gpu\'"'])
    if r.returncode: sys.exit(r.returncode)
def run(gpu, arm, *a):
    left = LIMIT - (time.time() - T0)
    try: c = subprocess.run([PY, '-u', f'{R}/reach/{a[0]}', *a[1:], O], cwd=f'{R}/reach', timeout=max(left, 1), stderr=subprocess.STDOUT, env={**os.environ, 'ARM': arm, 'PYTHONPATH': f'{R}/yukawa', 'CUDA_VISIBLE_DEVICES': '' if SM else str(gpu), 'OPENBLAS_NUM_THREADS': '1'}).returncode
    except subprocess.TimeoutExpired: c = 'time limit'
    except Exception as x: c = repr(x)
    if c != 0: FAILED.append((arm, *a))
    print('###', arm, *a, 'gpu', gpu, 'exit', c, f'({time.time()-T0:.0f}s)', flush=True)
def dump(f, raw): s = base64.b64encode(gzip.compress(raw)).decode(); [print(f'DATA {f}.gz {i//100000} {s[i:i+100000]}', flush=True) for i in range(0, len(s), 100000)]
def lane(gpu, jobs):
    for arm, *a in jobs:
        run(gpu, arm, *a); f = f'{O}/scan_{arm}_{a[1]}.json'
        if a[0] == 'scan.py' and os.path.exists(f): dump(os.path.basename(f), open(f, 'rb').read())
full = lambda arm, b: [(arm, 'train.py', b, '0', '1'), (arm, 'scan.py', b)]
mass = lambda b: [('S', 'mass.py', f'{b}_{d}') for d in ('0.05', '0.1')]
A = full('S', 'n0') + full('S', 'c0') + mass('c0') + [('S', 'train.py', 'n0:0:0.2', '0'), ('S', 'train.py', 'n0:8:0.2', '0')] + full('N', 'c0')
B = full('S', 'n1') + full('S', 'c1') + mass('c1') + full('N', 'n0')
L = [threading.Thread(target=lane, args=a) for a in ((0, A), (1, B))]; [t.start() for t in L]; [t.join() for t in L]
for f in sorted(glob.glob(f'{O}/S_??.npz')):                                       # the sharp networks
    z = np.load(f); [dump(f'{os.path.basename(f)[:-4]}_{s}.f4', z[f'w{s}'][-1].astype('f4').tobytes()) for s in (0, 1)]
print('FAILED' if FAILED else 'DONE', *FAILED, f'({time.time()-T0:.0f}s)', flush=True); sys.exit(bool(FAILED))
