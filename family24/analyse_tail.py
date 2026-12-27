# Every number of RESULTS2.md and RESULTS3.md. Usage: python analyse_tail.py results/kaggle_tail.log (or kaggle_both.log)
import re, sys
L = open(sys.argv[1]).read(); m = lambda q: sum(q)/len(q)
S = {t: [float(x) for x in r] for t, *r in re.findall(r'^[PQ] \S+ ([PQ]_\S+): sigma (\S+) weighted (\S+) uncorrected (\S+) c (\S+) non-positive (\d+)', L, re.M)}
C = {t: [float(x) for x in r] for t, *r in re.findall(r'^scan (\S+): (\d+) points, non-positive (\d+), error above 0.3 (\d+), above 1 (\d+), largest ([\d.]+), mean ([\d.]+)', L, re.M)}
B = {t: [float(x) for x in re.findall(r': ([\d.]+)', r)] for t, r in re.findall(r'^scan (\S+): mean error by rank (.*?) \(', L, re.M)}
assert len(S) == len(C) == len(B) == 12
print('run: sigma weighted uncorrected c non-positive/50k | scan: points non-positive >0.3 >1 largest mean')
for t in sorted(S): print(t, *S[t], '|', *C[t])
P = [(v, s) for v in 'PQ' for s in ('r0.2_0', 'r0.2_1')]; g = lambda a, i, D=S: [D[f'{v}_{a}_{s}'][i] for v, s in P]
f, t0, t1 = (sum(g(a, 1, C)) for a in ('F0', 'T0', 'T1'))
print(f'\n1. non-positive in 50k: T {g("T0", 4) + g("T1", 4)}, F {g("F0", 4)}; scans, four shapes: F0 {f:.0f}, T0 {t0:.0f}, T1 {t1:.0f}')
for v in 'PQ':
    q = [S[k] for k in S if k.startswith(v + '_T')]; print(f'2. {v} T: mean sigma {m([x[0] for x in q]):.4f}, weighted {m([x[1] for x in q]):.4f}')
for n, i in (('uncorrected (planned price)', 2), ('corrected', 0), ('weighted', 1)):
    a, b = m(g('T0', i)), m(g('F0', i)); print(f'3. {n}: T0 {a:.4f} F0 {b:.4f} change {100*(a/b - 1):+.0f}%')
for a in ('F0', 'T0'): print(f'4. {a} mean error by rank of |dp|^2 (0-1e-4, -1e-3, -0.01, -0.05, -0.15, -1), four shapes:', [round(m(g(a, i, B)), 4) for i in range(6)])
