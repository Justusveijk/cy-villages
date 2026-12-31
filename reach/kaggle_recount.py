# Kaggle script kernel for the follow-up in reach/PLAN.md: recount.py on 2x T4.
import subprocess, base64, sys, time
T0 = time.time(); W = '/kaggle/working'; R = f'{W}/repo'
r = subprocess.run(['bash', '-c', 'pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" scipy && '
    f'git clone -q --depth 1 -b claude/project-thread-t9otnt https://github.com/Justusveijk/cy-villages.git {R} && git -C {R} log -1 --format=%H && /kaggle/jx/bin/python -c "import jax; assert len(jax.devices()) == 2"'])
if r.returncode: sys.exit(r.returncode)
go = lambda g, b: (b, subprocess.Popen(['/kaggle/jx/bin/python', '-u', 'recount.py', b], cwd=f'{R}/reach', env={**__import__('os').environ, 'PYTHONPATH': f'{R}/yukawa', 'CUDA_VISIBLE_DEVICES': str(g), 'OPENBLAS_NUM_THREADS': '1'})); bad = 0
for pair in (('n1', 'c1'), ('n0', 'c0')):
    for b, p in [go(g, b) for g, b in enumerate(pair)]:
        c = p.wait(3600); bad |= c != 0; print('###', b, 'exit', c, f'({time.time()-T0:.0f}s)', flush=True)
        if c == 0: s = base64.b64encode(open(f'{R}/reach/results/recount_{b}.npz', 'rb').read()).decode(); [print(f'DATA recount_{b}.npz {i//100000} {s[i:i+100000]}', flush=True) for i in range(0, len(s), 100000)]
sys.exit(int(bad))
