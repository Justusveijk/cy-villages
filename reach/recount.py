# Follow-up of PLAN.md: the count at T = 0.08 with a wider mixture of directions.   python recount.py BASE   (a few minutes on a GPU; use kaggle_recount.py)
import sys, os, gzip, numpy as np, scan, shapes, verdicts
from concurrent.futures import ThreadPoolExecutor
POW = (1, .75, .5, .25, 0); A = np.array([.06, .1, .15, .21, .3, .42, .6, .9, 1.4]); T = .08
def mix(u, Gs): return np.mean([np.exp(verdicts.logq(u, G)) for G in Gs], 0)
def draw(Gs, n, rng): return np.concatenate([scan.acg(G, n, rng)[0] for G in Gs])
if __name__ == '__main__':
    b = sys.argv[1]; R, own, G0, G1, S = verdicts.parts('S', b); lam, U = np.linalg.eigh(G1); lam = lam/np.exp(np.log(lam).mean()); Gs = [(U*lam**p)@U.T for p in POW]; rng = np.random.default_rng(2027); u = draw(Gs, 300, rng); q = mix(u, Gs)
    c, M = shapes.centre(b); t = np.frombuffer(gzip.open(f'{verdicts.H}/results/S_{b}_0.f4.gz').read(), 'f4'); o = own[0]
    def one(i):
        y = []
        for k, a in enumerate(A):
            y.append(scan.score(t, scan.prep(shapes.step(c, shapes.move(M, u[i]), np.tan(a)), 4000, 7000000 + 100*i + k))[0])
            if y[-1] >= T: break
        return y + [9.]*(len(A) - len(y))
    with ThreadPoolExecutor(4) as ex: s = np.array(list(ex.map(one, range(len(u)))))
    r = np.array([scan.cross(A, y, T, o) for y in s]); np.savez(f'{verdicts.H}/results/recount_{b}.npz', u=u, q=q, sigma=s, r=r)
