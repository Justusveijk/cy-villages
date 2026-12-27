# Part 1 of PLAN.md for one village: the ellipsoid G, its checks, and fresh shapes along chosen directions. Prints every number.
import numpy as np, geo, gn, gram, zlib
from concurrent.futures import ThreadPoolExecutor
def seed(*a): return zlib.crc32(repr(a).encode())
def shape(c, tag, n, nk):                                                          # n points and kappa of the shape c, reproducible from its tag
    D = geo.points(c, n, np.random.default_rng(seed(tag, 'p'))); k, se = geo.kappa(c, nk, np.random.default_rng(seed(tag, 'k'))); D['kappa'] = np.float32(k); return D
def rnd(B, tag): v = np.random.default_rng(seed(tag)).normal(size=B.shape[1]); return B@(v/np.linalg.norm(v))
def measure(T, th, v, n=20000, nm=10000, nk=500000, workers=2):
    c = geo.recipe(geo.SEED[v]); B = gram.true_basis(c); L1, L2 = [gram.fields(th, T.sz, c, n, np.random.default_rng(seed(v, 'gram', s))) for s in (1, 2)]
    G1, G2 = L1.T@L1/n, L2.T@L2/n; w1, V = gram.spectrum(L1, B); w2, _ = gram.spectrum(L2, B); cost = lambda G, d: float(np.sqrt(d@G@d))
    avg = np.sqrt(np.trace(G1)/200); print(f'{v} null: scale {cost(G2, gram.real(c))/avg:.1e} phase {cost(G2, gram.real(1j*c))/avg:.1e} of an average direction', flush=True)
    R = np.random.default_rng(0).normal(size=(n, 166)); wr = np.linalg.eigvalsh(R.T@R/n)
    for q, w in (('set 1', w1), ('set 2', w2), ('random fields', wr[::-1])): print(f'{v} spectrum {q}: dimension {gram.dim(w):.1f} of 166, cost stiffest/softest {np.sqrt(w[0]/w[-1]):.2f}, 10th/90th percentile {np.sqrt(np.percentile(w, 90)/np.percentile(w, 10)):.2f}', flush=True)
    print(f'{v} softest and stiffest of set 1, cost in set 2:', cost(G2, V[:, -1]), cost(G2, V[:, 0])); print(f'{v} eigenvalues set 1:', ' '.join(f'{x:.4g}' for x in w1), flush=True)
    Q = np.linalg.svd(L1, full_matrices=False)[2]; Bg = np.linalg.svd(np.eye(200) - B@B.T)[0][:, :34]; S = B.T@(G1 - G1@Bg@np.linalg.pinv(Bg.T@G1@Bg, rcond=1e-6)@Bg.T@G1)@B; ws = np.linalg.eigvalsh(S)[::-1]
    print(f'{v} if the best coordinates are chosen for every neighbour: dimension {gram.dim(ws):.1f}, stiffest/softest {np.sqrt(ws[0]/ws[-1]):.2f}, mean cost ratio to fixed coordinates {np.sqrt(ws.sum()/w1.sum()):.3f}', flush=True)
    ref = np.sort([cost(G2, rnd(B, (v, 'ref', i))) for i in range(200)]); print(f'{v} 200 random directions: cost {ref[0]:.3f} to {ref[-1]:.3f}, median {np.median(ref):.3f}')
    for u in geo.SEED:
        if u != v: e = geo.recipe(geo.SEED[u]); d = B@(B.T@gram.real(geo.align(e, c) - c)); d /= np.linalg.norm(d); print(f'{v} towards {u}: cost {cost(G2, d):.3f}, percentile among random {100*np.mean(ref < cost(G2, d)):.0f}', flush=True)
    D = {'stiffest': V[:, 0], 'softest': V[:, -1], **{f'random{i}': rnd(B, (v, 'dir', i)) for i in range(4)}}
    r0 = T.sigma(th, shape(c, (v, 'centre'), 2*nm, nk)); print(f'{v} centre, fresh points: sigma {r0[0]:.4f} rms {r0[1]:.4f}', flush=True)
    J = [(q, e, s) for q in D for e in (.05, .2) for s in (1, -1)]
    with ThreadPoolExecutor(workers) as ex: P = dict(zip(J, ex.map(lambda j: shape(geo.unit(c + j[1]*j[2]*gram.cplx(D[j[0]])), (v,)+j, nm, nk), J)))
    for q in D:
        for e in (.05, .2):
            m = [T.sigma(th, P[(q, e, s)]) for s in (1, -1)]; x = np.sqrt(max(np.mean([y[1]**2 for y in m]) - r0[1]**2, 0))
            print(f'{v} {q} eps {e}: sigma {m[0][0]:.4f} {m[1][0]:.4f} cost {x:.4f} linear {e*cost(G2, D[q]):.4f} ratio {x/(e*cost(G2, D[q])):.3f}', flush=True)
    return D
