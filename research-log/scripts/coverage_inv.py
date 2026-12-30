# Night 15: covering count of the 11-moduli family from measured radii (see 2026-12-30/PLAN.md).
import numpy as np, re
s = np.array([0.62, 0.611, 0.474, 0.386, 0.346, 0.326, 0.298, 0.275, 0.26, 0.203, 0.196, 0.176, 0.169, 0.163, 0.151, 0.144, 0.129, 0.123, 0.114, 0.102, 0.092, 0.083])  # night 14 base 0, 240k
rows = [l.split() for l in open('../2026-12-30/radius.txt') if l.startswith('dir')]
P = {}
for r in rows: P.setdefault(int(r[1]), []).append((float(r[3]), float(r[-1])))
D, EMAX = 1.4, 0.8
def radius(pts, th):
    pts = sorted(pts)
    if pts[0][1] >= th: return pts[0][0]
    for (e1, p1), (e2, p2) in zip(pts, pts[1:]):
        if p1 < th <= p2: return e1 * (e2 / e1) ** ((th - p1) / (p2 - p1))
    return np.inf
for th in (1.3, 1.5, 2.0):
    rk = {k: radius(v, th) for k, v in P.items()}
    fin = [(s[k], r) for k, r in rk.items() if np.isfinite(r)]
    if len(fin) >= 2:
        b, a = np.polyfit(np.log([f[0] for f in fin]), np.log([f[1] for f in fin]), 1)
        r_all = np.exp(a) * s ** b
    else: b = np.nan; r_all = np.full(22, fin[0][1] if fin else np.inf)
    for k, r in rk.items(): r_all[k] = r          # measured values override the fit
    f = np.maximum(1, D / (2 * np.minimum(r_all, np.inf)))
    f[r_all > EMAX] = 1
    print(f'threshold {th}: radii {{{", ".join(f"{k}: {v:.3f}" for k, v in rk.items())}}} slope {b:.2f} | '
          f'directions needing >1 village {int((f > 1).sum())} | count 10^{np.log10(f).sum():.1f}')
