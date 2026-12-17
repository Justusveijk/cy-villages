# Donaldson balanced metrics on quintics: does warm-starting across complex structure behave like
# the neural "villages"? CPU only, numpy only. See research-log/2026-12-16/PLAN.md.
#
#   python donaldson_transfer.py [--k=3] [--ntrain=40000] [--nval=30000] [--quick]
import sys, itertools, csv, time, numpy as np

ARGS = dict(a[2:].split('=') for a in sys.argv[1:] if a.startswith('--') and '=' in a)
QUICK = '--quick' in sys.argv
K = int(ARGS.get('k', 3))
NTRAIN = int(ARGS.get('ntrain', 8000 if QUICK else 40000))
NVAL = int(ARGS.get('nval', 6000 if QUICK else 30000))
EPS = [float(x) for x in ARGS['eps'].split(',')] if 'eps' in ARGS else ([0.05, 0.4] if QUICK else [0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
NPER = 1 if QUICK else 3
TOL, MAXIT = 1e-4, 200
OUT = ARGS.get('out', f'donaldson_k{K}_log.csv')

MON5 = np.array([m for m in itertools.product(range(6), repeat=5) if sum(m) == 5])   # 126
MONK = np.array([m for m in itertools.product(range(K + 1), repeat=5) if sum(m) == K])
NK = len(MONK)

def recipe(seed, base=None, eps=0.0):
    rng = np.random.default_rng(seed)
    c = rng.normal(size=126) + 1j * rng.normal(size=126); c /= np.linalg.norm(c)
    if base is not None:
        c = base + eps * c; c /= np.linalg.norm(c)
    return c

def poly(c, z):            # z: (B,5)
    return (z[:, None, :] ** MON5[None]).prod(-1) @ c

def dpoly(c, z):           # (B,5) gradient
    out = np.empty(z.shape, complex)
    for i in range(5):
        e = MON5[:, i]; m = MON5.copy(); m[:, i] = np.maximum(e - 1, 0)
        out[:, i] = ((z[:, None, :] ** m[None]).prod(-1) * e[None]) @ c
    return out

def sample(c, n, seed):
    """Random lines in P^4 meet X in 5 points distributed by the FS volume form (Shiffman-Zelditch)."""
    rng = np.random.default_rng(seed)
    nl = n // 5 + 1
    p = rng.normal(size=(nl, 5)) + 1j * rng.normal(size=(nl, 5))
    q = rng.normal(size=(nl, 5)) + 1j * rng.normal(size=(nl, 5))
    w = np.exp(2j * np.pi * np.arange(6) / 6)
    vals = np.stack([poly(c, p + wj * q) for wj in w], 1)         # (nl,6) values at 6th roots of unity
    coef = np.fft.fft(vals, axis=1) / 6                           # coef[:,m] of t^m, since fft[m]=sum_j v_j w^{-jm}
    # build companion matrices for sum_m a_m t^m, degree 5
    a = coef / coef[:, 5:6]
    C = np.zeros((nl, 5, 5), complex); C[:, 1:, :-1] = np.eye(4); C[:, :, -1] = -a[:, :5]
    t = np.linalg.eigvals(C)                                      # (nl,5)
    z = (p[:, None, :] + t[..., None] * q[:, None, :]).reshape(-1, 5)
    return z[:n]

def patch(c, z):
    """Affine patch (largest |z| set to 1), eliminate coord with largest |dp/dz|.
    Returns z (rescaled), Jacobian J (B,3,5) of embedding wrt the 3 local coords, |Omega|^2."""
    B = len(z)
    m = np.abs(z).argmax(1); z = z / z[np.arange(B), m][:, None]
    dp = dpoly(c, z)
    dpm = np.abs(dp).copy(); dpm[np.arange(B), m] = -1
    e = dpm.argmax(1)
    J = np.zeros((B, 3, 5), complex)
    for b in range(B):
        free = [i for i in range(5) if i != m[b] and i != e[b]]
        for a, i in enumerate(free):
            J[b, a, i] = 1.0
            J[b, a, e[b]] = -dp[b, i] / dp[b, e[b]]
    om2 = 1.0 / np.abs(dp[np.arange(B), e]) ** 2
    return z, J, om2

def sections(z, kk_mon):
    s = (z[:, None, :] ** kk_mon[None]).prod(-1)
    ds = np.empty((len(z), 5, len(kk_mon)), complex)
    for i in range(5):
        e = kk_mon[:, i]; m = kk_mon.copy(); m[:, i] = np.maximum(e - 1, 0)
        ds[:, i] = (z[:, None, :] ** m[None]).prod(-1) * e[None]
    return s, ds

def detg(A, s, ds, J):
    """det of restricted metric dd-bar log(s^H A s) in local coords."""
    n = np.einsum('bn,nm,bm->b', s.conj(), A, s).real
    # d_i n = conj(s)^T A ds_i ; dbar_j n = conj(ds_j)^T A s ; d_i dbar_j n = conj(ds_j)^T A ds_i
    sA = s.conj() @ A                  # (B,N)
    di = np.einsum('bn,bin->bi', sA, ds)                          # d_i n
    Ads = np.einsum('mn,bin->bim', A, ds)                         # A ds_i
    ddb = np.einsum('bjm,bim->bij', ds.conj(), Ads)               # [i,j] = conj(ds_j)^T A ds_i
    g = ddb / n[:, None, None] - di[:, :, None] * di.conj()[:, None, :] / n[:, None, None] ** 2
    gX = np.einsum('bai,bij,bcj->bac', J, g, J.conj())
    return np.linalg.det(gX).real

class Shape:
    def __init__(self, c, seed):
        self.c = c
        for name, n, sd in (('tr', NTRAIN, seed), ('va', NVAL, seed + 10_000)):
            z = sample(c, n, sd)
            z, J, om2 = patch(c, z)
            s1, ds1 = sections(z, np.eye(5, dtype=int))
            wfs = om2 / detg(np.eye(5), s1, ds1, J)              # weight to integrate wrt |Omega|^2
            s, ds = sections(z, MONK)
            setattr(self, name, dict(z=z, J=J, om2=om2, w=wfs / wfs.mean(), s=s, ds=ds))

def T(A, d):
    s, w = d['s'], d['w']
    n = np.einsum('bn,nm,bm->b', s.conj(), A, s).real
    M = np.einsum('b,bn,bm->nm', w / n, s, s.conj()) / w.sum() * NK   # E[s s^H / n] * N
    Anew = np.linalg.inv(M)
    Anew = (Anew + Anew.conj().T) / 2
    return Anew / np.trace(Anew).real * NK

def sigma(A, d, ksec=True):
    if ksec: dg = detg(A, d['s'], d['ds'], d['J'])
    else:
        s1, ds1 = sections(d['z'], np.eye(5, dtype=int)); dg = detg(np.eye(5), s1, ds1, d['J'])
    r = dg / d['om2']; w = d['w']
    ratio = r / (np.sum(w * r) / w.sum())
    return float(np.sum(w * np.abs(1 - ratio)) / w.sum())

def solve(d, A0):
    A = A0.copy(); it = 0
    for it in range(1, MAXIT + 1):
        An = T(A, d); ch = np.linalg.norm(An - A) / np.linalg.norm(A); A = An
        if ch < TOL: break
    return A, it

def selfcheck():
    """Fermat quintic: FS sigma should be ~0.37-0.38 and balanced sigma must fall with k."""
    c = np.zeros(126, complex)
    for i in range(5):
        m = [0] * 5; m[i] = 5; c[[tuple(x) for x in MON5.tolist()].index(tuple(m))] = 1
    sh = Shape(c, 7)
    s_fs = sigma(None, sh.va, ksec=False)
    A, it = solve(sh.tr, np.eye(NK))
    print(f'[check] Fermat: sigma_FS={s_fs:.4f}  sigma_balanced(k={K})={sigma(A, sh.va):.4f}  iters={it}', flush=True)
    return s_fs

if __name__ == '__main__':
    t0 = time.time()
    selfcheck()
    c0 = recipe(0)
    base = Shape(c0, 1)
    A0, it0 = solve(base.tr, np.eye(NK))
    mc = [sigma(A0, Shape(c0, 100 + r).va) for r in range(3 if not QUICK else 1)]
    print(f'base: sigma_FS={sigma(None, base.va, False):.4f} sigma*={sigma(A0, base.va):.4f} iters={it0} '
          f'MC repeats={np.round(mc, 4)}', flush=True)
    stranger = Shape(recipe(99), 2); Astr, _ = solve(stranger.tr, np.eye(NK))
    rows = []
    jobs = [(e, j) for e in EPS for j in range(NPER)] + ([] if '--nonull' in sys.argv else [('null', 0)])
    for e, j in jobs:
        c = recipe(4242, c0, 0.1) if e == 'null' else recipe(1000 + 10 * j + int(100 * e), c0, e)   # null: eps-0.1 neighbour, warm-started from a stranger
        sh = Shape(c, 500 + len(rows))
        dist = float(np.sqrt(max(0.0, 2 - 2 * abs(np.vdot(c0, c)))))   # distance modulo overall phase
        init = Astr if e == 'null' else A0
        z_shot = sigma(init, sh.va)
        Ac, itc = solve(sh.tr, np.eye(NK)); Aw, itw = solve(sh.tr, init)
        row = dict(eps=e, rep=j, dist=round(dist, 4), sigma_FS=sigma(None, sh.va, False), zero_shot=z_shot,
                   sigma_cold=sigma(Ac, sh.va), sigma_warm=sigma(Aw, sh.va), it_cold=itc, it_warm=itw,
                   h_gap=float(np.linalg.norm(Ac - Aw) / np.linalg.norm(Ac)),
                   init_gap=float(np.linalg.norm(Ac - init) / np.linalg.norm(Ac)))
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, f'{time.time()-t0:.0f}s', flush=True)
    with open(OUT, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print('wrote', OUT)
