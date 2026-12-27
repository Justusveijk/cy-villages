# Kaggle script kernel for transfer/PLAN.md (2x T4, one worker process per GPU, shared job list). Only the log is needed: every result is printed.
# SMOKE=1 REPO=... PY=python kaggle_curve.py  runs a tiny version on a CPU.
import subprocess, os, sys, time
T0 = float(os.environ.get('T0', time.time())); SM = os.environ.get('SMOKE'); BR = 'claude/project-thread-vwsge8'
W = '/tmp/smoke_curve' if SM else '/kaggle/working'; R = os.environ.get('REPO', f'{W}/repo'); PY = os.environ.get('PY', '/kaggle/jx/bin/python'); LIMIT = 6*3600
say = lambda *a: print(*a, f'({time.time()-T0:.0f}s)', flush=True)
if len(sys.argv) < 3 or sys.argv[1] != 'worker':
    os.makedirs(W, exist_ok=True)
    if not SM:
        r = subprocess.run(['bash', '-c', 'nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" && '
            f'git clone -q --depth 1 -b {BR} https://github.com/Justusveijk/cy-villages.git {R} && git -C {R} log -1 --format=%H && /kaggle/jx/bin/python -c "import jax; print(jax.devices()); assert len(jax.devices()) == 2 and jax.devices()[0].platform == \'gpu\'"'])
        if r.returncode: sys.exit(r.returncode)
    P = [subprocess.Popen([PY, '-u', f'{R}/transfer/kaggle_curve.py', 'worker', str(i)], cwd=W, env={**os.environ, 'T0': str(T0), 'REPO': R, 'PY': PY, 'CUDA_VISIBLE_DEVICES': '' if SM else str(i), 'OPENBLAS_NUM_THREADS': '2'}) for i in (0, 1)]
    c = [p.wait() for p in P]; say('DONE', c); sys.exit(max(c))
me = int(sys.argv[2]); sys.path.insert(0, f'{R}/transfer'); import base64, traceback, numpy as np, geo, gn, gram, village
from concurrent.futures import ThreadPoolExecutor
NT, NV, NK, NF = (1000, 500, 20000, 1000) if SM else (45000, 5000, 1000000, 50000); S, MX = (2, 3) if SM else (36, 40); T = gn.Trainer(*((8, 2) if SM else (96, 3)))
C = {v: geo.recipe(s) for v, s in geo.SEED.items()}; V = 'ABCD'
def data(c, tag):
    D = village.shape(c, tag, NT+NV, NK); k = D.pop('kappa'); return [{**{q: a[s] for q, a in D.items()}, 'kappa': k} for s in (slice(0, NT), slice(NT, None))]
def job(tag, c, D, sd, start='none', stop=0.):                                     # one training run; returns its curve
    th, cur, tm = T.train(gn.init(T.sz, sd) if start == 'none' else np.load(f'{W}/base_{start}.npz')['th'], *D, S if start == 'none' else MX, stop, 3)
    F = village.shape(c, (tag, 'fresh'), NF, NK if NF > 2000 else 20000); F['kappa'] = D[0]['kappa']; e = np.asarray(T.eig(th, tuple(F[q] for q in gn.K)))
    say(f'RUN {tag} start {start} seed {sd} level {stop:.5f} steps {len(cur)-1} train-seconds {tm:.0f} fresh {T.sigma(th, F)[0]:.5f} min-eig {e.min():.4f} non-positive {(e <= 0).sum()} curve', ' '.join(f'{x:.5f}' for x in cur)); return th, cur
def wait(p):
    while not os.path.exists(p):
        if time.time() - T0 > LIMIT: raise SystemExit('time limit')
        time.sleep(3)
def save(p, **k): np.savez(p + '.part.npz', **k); os.replace(p + '.part.npz', p)
pre = ThreadPoolExecutor(1); D = {}
for v in V[me::2]: D[v] = pre.submit(data, C[v], f'base {v}')
for v in V[me::2]:
    th, cur = job(f'base {v}', C[v], D[v].result(), 0); save(f'{W}/base_{v}.npz', th=th); print(f'WEIGHTS {v}', base64.b64encode(np.asarray(th, 'f4').tobytes()).decode(), flush=True)
    d = village.measure(T, th, v, *((2000, 500, 20000) if SM else ())); r = 'random0'
    if v != 'D': save(f'{W}/dir_{v}.npz', **{q: d[q] for q in ('stiffest', 'softest', r)})
# job list: (name, starts, second scratch run); built the same way in both workers, claimed one by one
jobs = []
for k, (a, b) in enumerate([(a, b) for i, a in enumerate(V) for b in V[i+1:]]):
    a, b = (a, b) if k % 2 == 0 else (b, a); far = [u for u in V if u not in (a, b)][k % 2]
    for t in (.1, .3, .5): jobs.append((t, ('pair', a, b, t), [a, b] + ([far] if t == .1 else []), t == .3))
jobs = [j[1:] for j in sorted(jobs, key=lambda j: (j[0] != .3, j[0] != .1))]        # if time runs out, the 50% shapes go first
dirs = [(('dir', v, q, .3), [v], False) for v in 'ABC' for q in ('stiffest', 'softest', 'random0')]; jobs = jobs[:12] + dirs + jobs[12:]
if SM: jobs = jobs[:2] + dirs[:1]
def coef(n):
    if n[0] == 'pair': return geo.between(C[n[1]], C[n[2]], n[3])
    wait(f'{W}/dir_{n[1]}.npz'); return geo.unit(C[n[1]] + n[3]*gram.cplx(np.load(f'{W}/dir_{n[1]}.npz')[n[2]]))
def claim():
    for j in jobs:
        try: os.mkdir(f'{W}/claim_' + '_'.join(map(str, j[0]))); return j
        except FileExistsError: pass
get = lambda: (lambda j: j and (j, coef(j[0]), data(coef(j[0]), ' '.join(map(str, j[0])))))(claim())
nxt = pre.submit(get)
while (q := nxt.result()) and time.time() - T0 < LIMIT:
    (n, starts, two), c, D = q; nxt = pre.submit(get); tag = ' '.join(map(str, n))
    try:
        _, cur = job(tag, c, D, 0); lv = 1.1*cur[-1]
        for u in starts:
            wait(f'{W}/base_{u}.npz'); print(f'DIST {tag} start {u} distance {geo.dist(c, C[u]):.4f}', flush=True); job(tag, c, D, 0, u, lv)
        if two: job(tag, c, D, 1)
    except Exception: print('### error', tag, traceback.format_exc()[-1500:], flush=True)
say('worker', me, 'finished')
