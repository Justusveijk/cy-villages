# Kaggle script kernel for family24/PLAN5.md (2x T4, one village per GPU). Only the log is needed: every result is printed.
# SMOKE=1 python kaggle_compare.py runs a tiny version on a CPU, with JX and TFP pointing to the two Pythons and R to the repo.
import subprocess, os, sys, time, re, threading
from concurrent.futures import ThreadPoolExecutor
T0 = time.time(); SM = os.environ.get('SMOKE'); BR = 'claude/project-thread-azc3o5'
W = '/tmp/smoke24c' if SM else '/kaggle/working'; R = os.environ['R'] if SM else f'{W}/repo'; X = f'{W}/work'; os.makedirs(X, exist_ok=True)
JX, TFP = (os.environ['JX'], os.environ['TFP']) if SM else ('/kaggle/jx/bin/python', '/kaggle/cy311/bin/python')
NT, NF, NFR, NR, TB, TR, WD = (2000, 200, 1000, 500, 8, 10, 12) if SM else (50000, 30000, 50000, 5000, 450, 750, 96)
say = lambda *a: print(*a, f'({time.time()-T0:.0f}s)', flush=True)
def sh(c):
    print(f'$ {c[:200]}', flush=True); r = subprocess.run(['bash', '-c', c], cwd=W); say(f'[{r.returncode}]')
    if r.returncode: sys.exit(r.returncode)
if not SM:
    sh('nvidia-smi -L; pip install -q uv; unset UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT; uv venv /kaggle/cy311 --python 3.11 --python-preference only-managed -q && uv venv /kaggle/jx --python 3.11 --python-preference only-managed -q && '
       'uv pip install --python /kaggle/cy311/bin/python -q "git+https://github.com/pythoncymetric/cymetric.git" "numpy<2" && uv pip install --python /kaggle/jx/bin/python -q "jax[cuda12]" h5py && '
       f'git clone -q --depth 1 -b {BR} https://github.com/Justusveijk/cy-villages.git {R} && git -C {R} log -1 --format=%H')
    sh("/kaggle/jx/bin/python -c 'import jax; print(jax.devices()); assert len(jax.devices()) == 2 and jax.devices()[0].platform == \"gpu\"'")
def run(c, gpu=''):
    e = {**os.environ, 'REPO': R, 'CUDA_VISIBLE_DEVICES': gpu, 'TF_CPP_MIN_LOG_LEVEL': '3', 'TF_NUM_INTRAOP_THREADS': '2'}
    return subprocess.run(['bash', '-c', c], cwd=X, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
def keep(o, pat):                                 # the lines that matter, or the end of the output if there are none
    l = [q for q in o.splitlines() if re.search(pat, q) and 'Generating' not in q]; return '\n'.join(l) if l else 'NO RESULT\n' + o[-1500:]
SH = ['r0.2_0', 'r0.2_1']; EPS = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]; ev, fin = {}, {}; L = threading.Lock()
def E(k):
    with L: return ev.setdefault(k, threading.Event())
def make(kind, v, s, n, out, extra=''): say(keep(run(f'KIND={kind} VILLAGE={v} SHAPE={s} N={n} OUT={out} {extra} {TFP} {R}/family24/points24.py'), f'^{kind if kind != "select" else "pool"} ')); kind == 'train' or E(out).set()       # training files wait for the corrected kappa
def shape(v, s):
    make('train', v, s, NT, f'{v}_{s}.npz'); say(keep(run(f'{TFP} {R}/family24/kappa24.py {0.02 if SM else 0.6} 1 {v}_{s}.npz'), '^kappa')); E(f'{v}_{s}.npz').set()
    if s != 'r0_0': say(v, s, keep(run(f'{JX} {R}/family24/tail24.py {v}_{s}.npz {NF} {0.2 if SM else 10} {v}_{s}_T.npz 31'), 'candidates')); E(f'{v}_{s}_T.npz').set()
def train(tag, v, s, sec, seed, init, gpu):
    ex = '' if s == 'r0_0' else f'--extra={v}_{s}_T.npz'
    for k in [f'{v}_{s}.npz'] + ([f'{v}_{s}_T.npz'] if ex else []) + ([init] if init else []): E(k).wait()
    o = run(f'{JX} {R}/optimizer/small_gn.py --batch={0 if not SM else 1000} --steps=2000 --width={WD} --depth=3 --sing=coef --amb=1,3 --deg=2,4 --data={v}_{s}.npz --seconds={sec} --seed={seed} --tag={tag} --init={f"runs/{init}.npz" if init else "none"} {ex}', gpu)
    m = re.findall(r'^final (\S+) (\S+)', o, re.M); fin[tag] = float(m[-1][1]) if m else None
    c = [q.split(',') for q in open(f'{X}/runs/{tag}.csv').read().splitlines()[1:]] if m else []
    say(f'\n### {tag}', '; '.join(re.findall(r'training points \d+|params \d+', o)), 'final', fin[tag], '\n  seconds:held-out sigma', ' '.join(f'{float(q[1]):.0f}:{float(q[2]):.4f}' for q in c) if m else o[-2500:]); E(tag).set()
def queue(a):
    v, u, gpu = a
    J = [(f'{v}_base{sd}', v, 'r0_0', TB, sd, '') for sd in (0, 1)]
    for s in SH:
        J += [(f'{v}_V0_{s}', v, s, TR, 0, f'{v}_base0'), (f'{v}_S0_{s}', v, s, TR, 0, ''), (f'{v}_X0_{s}', v, s, TR, 0, f'{u}_base0'), (f'{v}_V1_{s}', v, s, TR, 1, f'{v}_base1'), (f'{v}_S1_{s}', v, s, TR, 1, '')]
    for j in J:
        try: train(*j, gpu)
        except Exception as x: print('###', j[0], 'error', x, flush=True); E(j[0]).set()
def score(v, s, fresh, tags, trained):
    for k in [fresh] + tags: E(k).wait()
    tags = [t for t in tags if fin.get(t)]; t = f'TRAIN={v}_{s}.npz,{v}_{s}_T.npz' if trained else ''
    if tags: say(keep(run(f'VILLAGE={v} SHAPE={s} FRESH={fresh} {t} W={",".join(f"runs/{q}.npz" for q in tags)} {TFP} {R}/family24/score24.py'), 'sigma|also in training'))
def zero(v, s): make('fresh', v, s, NR, f'{v}_{s}_z.npz', 'SEED=5'); score(v, s, f'{v}_{s}_z.npz', ['P_base0', 'Q_base0'], False)
g = ThreadPoolExecutor(2); G = [g.submit(queue, a) for a in (('P', 'Q', '0'), ('Q', 'P', '1'))]
with ThreadPoolExecutor(4) as e:                  # CPU work, in the order the GPUs need it
    A = [e.submit(shape, v, s) for s in ['r0_0'] + SH for v in 'PQ'] + [e.submit(make, 'fresh', v, s, NFR, f'{v}_{s}_fresh.npz') for s in SH for v in 'PQ']
    A += [e.submit(zero, v, s) for s in ['r0_0'] + ([f'r{x}_{i}' for x in EPS for i in (2, 3)] if not SM else ['r0.2_2']) for v in 'PQ']
    for f in A:
        try: f.result()
        except Exception as x: print('### sampling error', x, flush=True)
with ThreadPoolExecutor(3) as e:
    for s in SH:
        for v in 'PQ': e.submit(score, v, s, f'{v}_{s}_fresh.npz', [f'{v}_{t}_{s}' for t in ('V0', 'V1', 'S0', 'S1', 'X0')], True)
[f.result() for f in G]; print('SUMMARY held-out', fin); say('DONE')
