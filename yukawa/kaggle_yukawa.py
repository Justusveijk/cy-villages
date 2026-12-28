# Kaggle script kernel for yukawa/PLAN.md (2x T4). Training and the Yukawa step run as separate processes; everything needed is printed.   SMOKE=1 REPO=... PY=... for a tiny CPU run.
import subprocess, os, sys, time, threading
T0 = time.time(); SM = os.environ.get('SMOKE'); BR = 'claude/project-thread-idg36g'; W = '/tmp/smoke_yuk' if SM else '/kaggle/working'; R = os.environ.get('REPO', f'{W}/repo'); PY = os.environ.get('PY', '/kaggle/jx/bin/python'); LIMIT = 6*3600; FAILED = []
os.makedirs(f'{W}/nets', exist_ok=True)
if not SM:
    r = subprocess.run(['bash', '-c', 'nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" && '
        f'git clone -q --depth 1 -b {BR} https://github.com/Justusveijk/cy-villages.git {R} && git -C {R} log -1 --format=%H && /kaggle/jx/bin/python -c "import jax; print(jax.devices()); assert len(jax.devices()) == 2 and jax.devices()[0].platform == \'gpu\'"'])
    if r.returncode: sys.exit(r.returncode)
def run(gpu, *a):
    left = LIMIT - (time.time() - T0)
    try: c = subprocess.run([PY, '-u', f'{R}/yukawa/{a[0]}', *a[1:], f'{W}/nets'], cwd=f'{R}/yukawa', timeout=max(left, 1), stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '' if SM else str(gpu), 'OPENBLAS_NUM_THREADS': '2'}).returncode
    except subprocess.TimeoutExpired: c = 'time limit'
    except Exception as x: c = repr(x)
    if c != 0: FAILED.append(a)
    print('###', *a, 'gpu', gpu, 'exit', c, f'({time.time()-T0:.0f}s)', flush=True)
def lane(gpu, jobs): [run(gpu, *j) for j in jobs]
def target(t): return [('train.py', t), ('yukawa.py', t)]
L = [threading.Thread(target=lane, args=a) for a in ((0, [('train.py', 'c0')] + target('c0_0.2')), (1, [('train.py', 'c1')] + target('c1_0.2')))]; [t.start() for t in L]; L[0].join(); lane(0, target('c0_0.5')); L[1].join(); print('FAILED' if FAILED else 'DONE', *FAILED, f'({time.time()-T0:.0f}s)', flush=True); sys.exit(bool(FAILED))
