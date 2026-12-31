# Night 16: rescale night 15's radii by the measured k=3/k=2 ratio and recount; extrapolate to sigma 0.045.
import numpy as np
exec(open('coverage_inv.py').read().split('for th in')[0])          # s, P (k=2 penalties), radius(), D
rows = [l.split() for l in open('../2026-12-31/radius_k3.txt') if l.startswith('dir')]
P3 = {}
for r in rows: P3.setdefault(int(r[1]), []).append((float(r[3]), float(r[9])))
r2 = {k: radius(v, 1.5) for k, v in P.items()}; r3 = {k: radius(v, 1.5) for k, v in P3.items()}
sig2, sig3 = 0.1889, 0.1149
ratio = {k: r3[k] / r2[k] for k in r3}; expo = {k: np.log(ratio[k]) / np.log(sig3 / sig2) for k in r3}
print('k=2 radii', {k: round(v, 3) for k, v in r2.items() if k in r3}, '| k=3 radii', {k: round(v, 3) for k, v in r3.items()})
print('ratio', {k: round(v, 3) for k, v in ratio.items()}, '| exponent', {k: round(v, 2) for k, v in expo.items()},
      f'| trend prediction (sigma ratio {sig3/sig2:.3f})^1.8 = {(sig3/sig2)**1.8:.3f}')
fin = [(s[k], r) for k, r in r2.items() if np.isfinite(r)]
b, a = np.polyfit(np.log([f[0] for f in fin]), np.log([f[1] for f in fin]), 1)
base = np.exp(a) * s ** b
for k, r in r2.items():
    if np.isfinite(r): base[k] = r
idx = np.arange(22); sc = np.where(idx < 5, ratio[0], ratio[8]); ex = np.where(idx < 5, expo[0], expo[8])
def count(r): f = np.maximum(1, D / (2 * r)); return np.log10(f).sum(), int((f > 1).sum())
print('k=2 (fit, no 0.8 cap): count 10^%.1f, %d directions' % count(base))
print('k=3 (rescaled): count 10^%.1f, %d directions' % count(base * sc))
for sg in (0.045, 0.02):
    print(f'extrapolated to sigma {sg}: count 10^%.1f, %d directions' % count(base * (sg / sig2) ** ex))
