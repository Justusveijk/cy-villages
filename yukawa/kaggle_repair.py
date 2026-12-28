# Kaggle script kernel for yukawa/PLAN2.md (2x T4, one arm per GPU).   SMOKE=1 REPO=... PY=... for a tiny CPU run.
import subprocess, os, sys, time, threading
T0 = time.time(); SM = os.environ.get('SMOKE'); BR = 'claude/project-thread-idg36g'; W = '/tmp/smoke_rep' if SM else '/kaggle/working'; R = os.environ.get('REPO', f'{W}/repo'); PY = os.environ.get('PY', '/kaggle/jx/bin/python'); LIMIT = 6*3600; FAILED = []
[os.makedirs(f'{W}/nets{a}', exist_ok=True) for a in 'PS']
if not SM:
    r = subprocess.run(['bash', '-c', 'nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" && '
        f'git clone -q --depth 1 -b {BR} https://github.com/Justusveijk/cy-villages.git {R} && git -C {R} log -1 --format=%H && /kaggle/jx/bin/python -c "import jax; print(jax.devices()); assert len(jax.devices()) == 2 and jax.devices()[0].platform == \'gpu\'"'])
    if r.returncode: sys.exit(r.returncode)
def run(gpu, arm, *a):
    left = LIMIT - (time.time() - T0)
    try: c = subprocess.run([PY, '-u', f'{R}/yukawa/{a[0]}', *a[1:], f'{W}/nets{arm}'], cwd=f'{R}/yukawa', timeout=max(left, 1), stderr=subprocess.STDOUT, env={**os.environ, 'ARM': arm, 'CUDA_VISIBLE_DEVICES': '' if SM else str(gpu), 'OPENBLAS_NUM_THREADS': '2'}).returncode
    except subprocess.TimeoutExpired: c = 'time limit'
    except Exception as x: c = repr(x)
    if c != 0: FAILED.append((arm, *a))
    print('###', arm, *a, 'gpu', gpu, 'exit', c, f'({time.time()-T0:.0f}s)', flush=True)
def lane(gpu, arm):
    for t in ('c0', 'c0_0.5', 'c0_0.2', 'c1', 'c1_0.2'):
        run(gpu, arm, 'train.py', t)
        if '_' in t: run(gpu, arm, 'yukawa2.py', t)
L = [threading.Thread(target=lane, args=a) for a in ((0, 'P'), (1, 'S'))]; [t.start() for t in L]; [t.join() for t in L]; print('FAILED' if FAILED else 'DONE', *FAILED, f'({time.time()-T0:.0f}s)', flush=True); sys.exit(bool(FAILED))
