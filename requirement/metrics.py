# Fit metrics of increasing quality: python metrics.py <shape 1|2> <points> <degrees...>; saves coefficients to results/
import sys, time, numpy as np, tq, solve as s
sh, N, Ds = int(sys.argv[1]), int(sys.argv[2]), list(map(int, sys.argv[3:])); C = tq.poly_generic() if sh == 1 else tq.poly_sym()
P, V = tq.Points(C, N, 10), tq.Points(C, 16000, 99); q = None; old = 0
for D in Ds:
    t = time.time(); S = s.Scalars(D, sh == 2); f = f'results/metric_{sh}_{D}.npz'
    try: q = np.load(f)['q']
    except FileNotFoundError: q = s.fit_metric(S, P, start=q, log=lambda m: print(m, round(time.time()-t), flush=True)); np.savez(f, q=q)
    print(f'shape {sh} D {D} params {S.n} fresh points:', {k: round(float(v), 4) for k, v in s.sigma(V, s.hess(S, q, V)).items()}, round(time.time()-t), 's', flush=True)
