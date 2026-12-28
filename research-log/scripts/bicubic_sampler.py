# Night 8: CPU point sampler for bicubic threefolds in P2 x P2, with a correctness test.
# See research-log/2026-12-23/PLAN.md.   python bicubic_sampler.py [--n=100000]
import sys, itertools, numpy as np

def deg3(n): return [m for m in itertools.product(range(4), repeat=n) if sum(m) == 3]
MON = np.array([a + b for a in deg3(3) for b in deg3(3)], dtype=np.int64)   # same order as scripts/radius.py

def recipe(seed, base=None, eps=0.0):                                         # same as scripts/radius.py
    rng = np.random.default_rng(seed)
    c = rng.normal(size=100) + 1j * rng.normal(size=100); c /= np.linalg.norm(c)
    if base is not None: c = base + eps * c; c /= np.linalg.norm(c)
    return c

def poly(c, z): return (z[:, None, :] ** MON[None]).prod(-1) @ c
def dpoly(c, z):
    out = np.empty(z.shape, complex)
    for i in range(6):
        e = MON[:, i]; m = MON.copy(); m[:, i] = np.maximum(e - 1, 0)
        out[:, i] = ((z[:, None, :] ** m[None]).prod(-1) * e[None]) @ c
    return out

def sample(c, n, seed, swap=False):
    """swap=False: x FS-uniform, random line in y (density omega1^2 ^ omega2). swap=True: roles exchanged."""
    rng = np.random.default_rng(seed); nl = n // 3 + 1
    g = lambda: rng.normal(size=(nl, 3)) + 1j * rng.normal(size=(nl, 3))
    fixed, p, q = g(), g(), g()
    w = np.exp(2j * np.pi * np.arange(4) / 4)
    def full(f, l): return np.concatenate([l, f], 1) if swap else np.concatenate([f, l], 1)
    vals = np.stack([poly(c, full(fixed, p + wj * q)) for wj in w], 1)
    a = np.fft.fft(vals, axis=1) / 4                                # coefficients of s^0..s^3
    a = a / a[:, 3:4]
    C = np.zeros((nl, 3, 3), complex); C[:, 1:, :-1] = np.eye(2); C[:, :, -1] = -a[:, :3]
    s = np.linalg.eigvals(C)
    lines = p[:, None, :] + s[..., None] * q[:, None, :]
    fx = np.repeat(fixed[:, None, :], 3, 1)
    z = (np.concatenate([lines, fx], -1) if swap else np.concatenate([fx, lines], -1)).reshape(-1, 6)
    return z[:n]

def patch(c, z):
    B = len(z); ar = np.arange(B)
    mx = np.abs(z[:, :3]).argmax(1); my = 3 + np.abs(z[:, 3:]).argmax(1)
    z = z.copy(); z[:, :3] /= z[ar, mx][:, None]; z[:, 3:] /= z[ar, my][:, None]
    dp = dpoly(c, z); dm = np.abs(dp).copy(); dm[ar, mx] = -1; dm[ar, my] = -1
    e = dm.argmax(1)
    J = np.zeros((B, 3, 6), complex)
    for b in range(B):
        free = [i for i in range(6) if i not in (mx[b], my[b], e[b])]
        for k, i in enumerate(free):
            J[b, k, i] = 1.0; J[b, k, e[b]] = -dp[b, i] / dp[b, e[b]]
    return z, J, 1.0 / np.abs(dp[ar, e]) ** 2

def fs_blocks(z, J):
    out = []
    for sl in (slice(0, 3), slice(3, 6)):
        x = z[:, sl]; n = (np.abs(x) ** 2).sum(1)
        g = np.eye(3)[None] / n[:, None, None] - x.conj()[:, :, None] * x[:, None, :] / n[:, None, None] ** 2
        G = np.zeros((len(z), 6, 6), complex); G[:, sl, sl] = g
        out.append(np.einsum('bai,bij,bcj->bac', J, G, J.conj()))
    return out

def mixed(G1, G2):
    """Coefficients c0..c3 of det(G1 + t G2)."""
    ts = np.array([0., 1., -1., 2.])
    P = np.stack([np.linalg.det(G1 + t * G2).real for t in ts], 1)
    return np.linalg.solve(np.vander(ts, 4, increasing=True), P.T).T

def sigma_fs(c, n, seed, swap, wrong=False, batches=5):
    z = sample(c, n, seed, swap); z, J, om2 = patch(c, z)
    G1, G2 = fs_blocks(z, J); co = mixed(G1, G2)
    dens = np.linalg.det(G1 + G2).real if wrong else (co[:, 2] if swap else co[:, 1])
    w = om2 / dens
    r = np.linalg.det(G1 + G2).real / om2                           # FS volume / Omega volume
    out = []
    for idx in np.array_split(np.arange(len(z)), batches):
        ww, rr = w[idx], r[idx]; ratio = rr / (np.sum(ww * rr) / ww.sum())
        out.append(np.sum(ww * np.abs(1 - ratio)) / ww.sum())
    return np.mean(out), np.std(out, ddof=1) / np.sqrt(batches)

if __name__ == '__main__':
    N = int(next((a.split('=')[1] for a in sys.argv if a.startswith('--n=')), 100000))
    print('check c0, c3 of det(G1+tG2) vanish (rank-2 blocks):', end=' ')
    c = recipe(0); z, J, _ = patch(c, sample(c, 2000, 1)); co = mixed(*fs_blocks(z, J))
    print(np.abs(co[:, [0, 3]]).max() / np.abs(co[:, [1, 2]]).max())
    for sd in (0, 1, 2):
        c = recipe(sd)
        A = sigma_fs(c, N, 10 + sd, False); Bs = sigma_fs(c, N, 20 + sd, True); W = sigma_fs(c, N, 10 + sd, False, wrong=True)
        se = np.hypot(A[1], Bs[1])
        print(f'recipe({sd}): sigma_FS A={A[0]:.4f}+-{A[1]:.4f}  B={Bs[0]:.4f}+-{Bs[1]:.4f}  |A-B|/se={abs(A[0]-Bs[0])/se:.1f}   '
              f'wrong-density={W[0]:.4f} |W-B|/se={abs(W[0]-Bs[0])/np.hypot(W[1], Bs[1]):.1f}', flush=True)

def density_test(c, n, seed):
    """Sampler A should have density omega1^2^omega2 (coefficient c1). Then E_A[c2/c1] = int J1 J2^2 / int J1^2 J2 = 3/3 = 1
    for every bicubic (intersection numbers). Sampler B: E_B[c1/c2] = 1. A wrong density would give a shape-dependent value."""
    res = []
    for swap in (False, True):
        z, J, _ = patch(c, sample(c, n, seed + 7 * swap, swap)); co = mixed(*fs_blocks(z, J))
        r = co[:, 1] / co[:, 2] if swap else co[:, 2] / co[:, 1]
        b = [x.mean() for x in np.array_split(r, 5)]
        res.append((np.mean(b), np.std(b, ddof=1) / np.sqrt(5)))
    return res

if __name__ == '__main__' and '--density' in sys.argv:
    for sd in (0, 1, 2):
        (a, sa), (b, sb) = density_test(recipe(sd), N, 40 + sd)
        print(f'recipe({sd}): E_A[c2/c1] = {a:.3f} +- {sa:.3f}   E_B[c1/c2] = {b:.3f} +- {sb:.3f}   (both must be 1)')
