# Night 9: Donaldson balanced metrics on bicubics in P2 x P2 (CPU). See research-log/2026-12-24/PLAN.md.
#   python bicubic_balanced.py [--k=2] [--ntrain=60000] [--nval=30000]
import sys, itertools, csv, time, numpy as np
import bicubic_sampler as S

ARGS = dict(a[2:].split('=') for a in sys.argv[1:] if a.startswith('--') and '=' in a)
K = int(ARGS.get('k', 2)); NTR = int(ARGS.get('ntrain', 60000)); NVA = int(ARGS.get('nval', 30000))
EPS = [float(x) for x in ARGS.get('eps', '0.02,0.05,0.1,0.2,0.4,0.8').split(',')]; NPER = int(ARGS.get('nper', 2))
OUT = ARGS.get('out', f'../2026-12-24/bicubic_k{K}_log.csv'); TOL, MAXIT = 1e-4, 200

def degk(n, k): return [m for m in itertools.product(range(k + 1), repeat=n) if sum(m) == k]
MK = np.array([a + b for a in degk(3, K) for b in degk(3, K)], dtype=np.int64)
if K >= 3:   # on X the degree-(3,3) part has one relation (P itself): drop the monomial where the base recipe is largest
    _drop = [tuple(m) for m in MK.tolist()].index(tuple(S.MON[np.abs(S.recipe(0)).argmax()]))
    MK = np.delete(MK, _drop, 0)          # valid for K = 3 only; K >= 4 needs a proper quotient basis
    assert K == 3
NK = len(MK)

def sections(z):
    s = (z[:, None, :] ** MK[None]).prod(-1)
    ds = np.empty((len(z), 6, NK), complex)
    for i in range(6):
        e = MK[:, i]; m = MK.copy(); m[:, i] = np.maximum(e - 1, 0)
        ds[:, i] = (z[:, None, :] ** m[None]).prod(-1) * e[None]
    return s, ds

def data(c, n, seed):
    z, J, om2 = S.patch(c, S.sample(c, n, seed))
    G1, G2 = S.fs_blocks(z, J); dens = S.mixed(G1, G2)[:, 1]          # sampler A density omega1^2 ^ omega2
    w = om2 / dens; s, ds = sections(z)
    return dict(J=J, om2=om2, w=w / w.mean(), s=s, ds=ds, fsdet=np.linalg.det(G1 + G2).real)

def detg(A, d):
    s, ds, J = d['s'], d['ds'], d['J']
    n = np.einsum('bn,nm,bm->b', s.conj(), A, s).real
    di = np.einsum('bn,bin->bi', s.conj() @ A, ds)
    ddb = np.einsum('bjm,bim->bij', ds.conj(), np.einsum('mn,bin->bim', A, ds))
    g = ddb / n[:, None, None] - di[:, :, None] * di.conj()[:, None, :] / n[:, None, None] ** 2
    return np.linalg.det(np.einsum('bai,bij,bcj->bac', J, g, J.conj())).real

def sigma(d, A=None):
    r = (d['fsdet'] if A is None else detg(A, d)) / d['om2']; w = d['w']
    return float(np.sum(w * np.abs(1 - r / (np.sum(w * r) / w.sum()))) / w.sum())

def T(A, d):
    s, w = d['s'], d['w']; n = np.einsum('bn,nm,bm->b', s.conj(), A, s).real
    M = np.einsum('b,bn,bm->nm', w / n, s, s.conj()) / w.sum() * NK
    An = np.linalg.inv(M); An = (An + An.conj().T) / 2; return An / np.trace(An).real * NK

def solve(d, A0):
    A = A0.copy()
    for it in range(1, MAXIT + 1):
        An = T(A, d); ch = np.linalg.norm(An - A) / np.linalg.norm(A); A = An
        if ch < TOL: break
    return A, it

if __name__ == '__main__':
    t0 = time.time(); c0 = S.recipe(0)
    btr, bva = data(c0, NTR, 1), data(c0, NVA, 2)
    A0, it0 = solve(btr, np.eye(NK))
    print(f'k={K} N={NK}  base: sigma_FS={sigma(bva):.4f} sigma_bal={sigma(bva, A0):.4f} iters={it0}', flush=True)
    rows = []
    for e in EPS:
        for j in ([int(x) for x in ARGS['reps'].split(',')] if 'reps' in ARGS else range(NPER)):
            c = S.recipe(1000 + 10 * j + int(100 * e), c0, e)
            tr, va = data(c, NTR, 300 + len(rows)), data(c, NVA, 600 + len(rows))
            Ac, itc = solve(tr, np.eye(NK)); Aw, itw = solve(tr, A0)
            row = dict(eps=e, rep=j, dist=round(float(np.sqrt(max(0, 2 - 2 * abs(np.vdot(c0, c))))), 4),
                       sigma_FS=sigma(va), zero_shot=sigma(va, A0), sigma_cold=sigma(va, Ac), sigma_warm=sigma(va, Aw),
                       it_cold=itc, it_warm=itw)
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, f'{time.time()-t0:.0f}s', flush=True)
            with open(OUT, 'w', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
