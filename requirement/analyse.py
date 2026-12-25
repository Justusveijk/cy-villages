# Tables for RESULTS.md from results/masses.jsonl
import json, numpy as np
R = [json.loads(l) for l in open('results/masses.jsonl')]; fin = {1: 'results/rich_1_6_4.npz', 2: 'results/rich_2_6_4.npz'}; v = lambda d, m: np.array(list(d['m_'+m].values()))
get = lambda sh, me, se, Df: next((d for d in R if (d['shape'], d['metric'], d['seed'], d['Df']) == (sh, me, se, Df)), None)
print('shape sample formdeg metric                  sigma  weighted | worst and typical mass change vs finest, volume from metric | same, volume from Omega')
for d in sorted(R, key=lambda d: (d['shape'], d['seed'], d['Df'], -d['plain'])):
    f = get(d['shape'], fin[d['shape']], d['seed'], d['Df'])
    if f is None or f is d: continue
    e = [abs(v(d, m)/v(f, m)-1)*100 for m in ('det', 'om')]; print(d['shape'], d['seed'], d['Df'], d['metric'].ljust(26), '%.4f %.4f | %.2f%% %.2f%% | %.2f%% %.2f%%' % (d['plain'], d['weighted'], *[g(x) for x in e for g in (np.max, np.median)]))
for sh in (1, 2):
    a, b, c = get(sh, fin[sh], 0, 2), get(sh, fin[sh], 1, 2), get(sh, fin[sh], 0, 3)
    for n, o in (('other sample', b), ('form degree 3', c)):
        if o: print(sh, n, 'worst/median change %', *['%.2f %.2f' % (np.max(x), np.median(x)) for m in ('det', 'om') for x in [abs(v(o, m)/v(a, m)-1)*100]])
    print(sh, 'det vs om volume, finest: worst %.2f%%' % (abs(v(a, 'det')/v(a, 'om')-1).max()*100), 'spread of the 12 masses', v(a, 'om').min(), v(a, 'om').max())
    p = v(a, 'om').reshape(3, 4); print(sh, 'lowest ratio of two masses with the same Higgs: %.3f' % (p.min(1)/p.max(1)).min())
