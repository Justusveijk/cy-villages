# Centres in the Z3 x Z3 family with an orthonormal real basis (22) of moves that stay in it. Shapes: c + e*d, renormalised.
import os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{H}/../yukawa'); import geo
def _inv():                                                                        # the family of yukawa/forms.py, without importing it (it switches on double precision)
    import itertools; IX = {tuple(e): k for k, e in enumerate(geo.E3)}; seen, cols = set(), []
    for a, b in sorted(itertools.product(map(tuple, geo.E3), repeat=2), key=lambda m: (max(m[0]) + max(m[1]), m)):
        if (a[1] + 2*a[2] + b[1] + 2*b[2]) % 3 or (a, b) in seen: continue
        orb = {(tuple(np.roll(a, k)), tuple(np.roll(b, k))) for k in range(3)}; seen |= orb; v = np.zeros(100)
        for s, t in orb: v[10*IX[tuple(map(int, s))] + IX[tuple(map(int, t))]] = 1/len(orb)**.5
        cols.append(v)
    return np.array(cols).T
def centre(b):                                                                     # (c, 100 x 11 orthonormal complex moves)
    if b[0] == 'n': z = np.load(f'{H}/data/night_base{b[1]}.npz'); return z['c0'], z['Cinv']
    S = _inv(); r = np.random.default_rng(1000 + int(b[1])); c = geo.unit(S@(r.normal(size=12) + 1j*r.normal(size=12)))
    U, s, _ = np.linalg.svd(S - np.outer(c, c.conj()@S), full_matrices=False); return c, U[:, :11]
def move(M, v): return M@(v[:11] + 1j*v[11:])                                      # real 22-vector -> direction
def step(c, d, e): return geo.unit(c + e*d)
def night_axis(b, k):  v = np.load(f'{H}/data/night_axes{b[1]}.npy')[:, k]; return v/np.linalg.norm(v)
