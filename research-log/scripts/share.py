# Night 4: is the stiff subspace shared across base shapes? See research-log/2026-12-19/PLAN.md.
#   python share.py run <base> <seed>     (base in 0,1,2; seed = line set)   |   python share.py report
import os, sys, numpy as np
os.environ.setdefault('NTR', '120000'); os.environ.setdefault('EPS0', '0.15')
_args = sys.argv[1:]; sys.argv = [sys.argv[0], 'none']
import width as W, gauge as G
from multiprocessing import Pool

WD = os.environ.get('SHARE_WD', '../2026-12-19/cache'); os.makedirs(WD, exist_ok=True)
BASES = {b: W.D.recipe(b) for b in (0, 1, 2)}
_path = None
def _pathdir():
    global _path
    if _path is None:
        rng = np.random.default_rng(5555); d = rng.normal(size=126) + 1j * rng.normal(size=126)
        q = G.gauge_basis(BASES[0])[0]; d = d - q @ (q.conj().T @ d); _path = d / np.linalg.norm(d)
    return _path
for _b, _t in ((10, 0.100), (11, 0.307), (12, 0.698)):
    _c = BASES[0] + _t * _pathdir(); BASES[_b] = _c / np.linalg.norm(_c)
_Q = {}
def Q(b):
    if b not in _Q: _Q[b] = G.gauge_basis(BASES[b])[0]
    return _Q[b]
def pdir(b, i):
    d = W.direction(i); q = Q(b); d = d - q @ (q.conj().T @ d); return d / np.linalg.norm(d)
def shape(b, d, eps):
    c = BASES[b] + eps * d; return c / np.linalg.norm(c)

def fname(b, seed, i): return f'{WD}/b{b}_s{seed}_{i}.npy'
def job(args):
    b, seed, i = args; f = fname(b, seed, i)
    if os.path.exists(f): return
    c = BASES[b] if i == 'base' else shape(b, pdir(b, i), W.EPS0)
    np.save(f, W.h_of(c, seed))

def R(b, seed):
    h0 = W.vec(np.load(fname(b, seed, 'base')))
    return np.stack([W.vec(np.load(fname(b, seed, i))) - h0 for i in range(W.NDIR)])

def top(Rm, m=10):
    w, V = np.linalg.eigh(Rm @ Rm.T); return V[:, ::-1][:, :m], w[::-1]

def overlap(A, B):
    s = np.linalg.svd(A.T @ B, compute_uv=False); return float((s**2).mean())

if __name__ == '__main__':
    if _args[0] == 'run':
        b, seed = int(_args[1]), int(_args[2])
        jobs = [(b, seed, 'base')] + [(b, seed, i) for i in range(W.NDIR)]
        with Pool(4) as p: p.map(job, jobs)
        print('done', b, seed)
    elif _args[0] == 'path':
        V0 = top(R(0, 11))[0]
        for b in (10, 11, 12):
            if not os.path.exists(fname(b, 11, 59)): continue
            dist = np.sqrt(max(0, 2 - 2 * abs(np.vdot(BASES[0], BASES[b]))))
            Rb = R(b, 11); Vb, w = top(Rb); s_ = np.sqrt(np.maximum(w, 0))
            print(f'base {b}: distance {dist:.3f}  overlap with c0 {overlap(V0, Vb):.3f}  PR {(s_**2).sum()**2/(s_**4).sum():.1f}  corr size {np.corrcoef(np.linalg.norm(R(0,11),axis=1), np.linalg.norm(Rb,axis=1))[0,1]:.3f}')
    else:
        sets = {'c0/s11': R(0, 11), 'c0/s12': R(0, 12), 'c1/s11': R(1, 11), 'c2/s11': R(2, 11)}
        tops = {}
        for k, r in sets.items():
            V, w = top(r); tops[k] = V
            s = np.sqrt(np.maximum(w, 0)); pr = (s**2).sum()**2 / (s**4).sum()
            print(f'{k}: response {np.linalg.norm(r, axis=1).mean():.3f}  PR {pr:.1f}')
        rng = np.random.default_rng(0)
        rnd = np.mean([overlap(np.linalg.qr(rng.normal(size=(60, 10)))[0], np.linalg.qr(rng.normal(size=(60, 10)))[0]) for _ in range(200)])
        print(f'random-subspace overlap: {rnd:.3f}')
        keys = list(sets)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                print(f'overlap {keys[i]} vs {keys[j]}: {overlap(tops[keys[i]], tops[keys[j]]):.3f}')
        # per-direction stiffness correlation (does the same raw input direction hurt everywhere?)
        n = {k: np.linalg.norm(r, axis=1) for k, r in sets.items()}
        for a, bb in (('c0/s11', 'c0/s12'), ('c0/s11', 'c1/s11'), ('c0/s11', 'c2/s11'), ('c1/s11', 'c2/s11')):
            print(f'corr of per-direction response size {a} vs {bb}: {np.corrcoef(n[a], n[bb])[0, 1]:.3f}')
