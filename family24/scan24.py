# python scan24.py DATA.npz NET.npz MILLIONS OUT.npz SEED: applies a network to many new points and counts where the metric is not positive.
# The points are not weighted, so the mean error here is not the sigma of score24.py.
import sys; H=__import__('os').path.dirname(__import__('os').path.abspath(__file__)); sys.path.insert(0,H); D,NT,MM,OUT=sys.argv[1:5]; seed=int(sys.argv[5]) if len(sys.argv)>5 else 77; NAME=NT.split('/')[-1][:-4]
import importlib.util, jax, jax.numpy as jnp; from geometry24 import *
sys.argv=['x','--data='+D,'--sing=coef','--amb=1,3','--deg=2,4']; sp=importlib.util.spec_from_file_location('m',H+'/../optimizer/small_gn.py'); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
Z=np.load(NT); P=m.unflat(Z['th'],list(Z['sizes'])); d=np.load(D); c=d['coef']; kap=float(d['kappa']); rng=np.random.default_rng(seed)
f=jax.jit(jax.vmap(lambda x,pb,g0: g0+m.ddphi(lambda z:m.phi(P,z),x,pb)))
R=[]; bad=[]; n=0
while n<float(MM)*1e6:
    X=lines(c,16384,rng)[:49152]; J,g,el=pullback(X,c); F=fs(X,J); om=1/abs(g[np.arange(len(X)),el])**2
    G=np.concatenate([np.array(f(jnp.asarray(X[k:k+8192],'f4'),jnp.asarray(J[k:k+8192],'c8'),jnp.asarray(F[k:k+8192],'c8'))) for k in range(0,49152,8192)])
    e=np.linalg.eigvalsh(G)[:,0]; r=np.linalg.det(G).real/(kap*om); s=S.grad2(X,c); q=np.stack([e,r,s,np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(F),np.swapaxes(np.linalg.solve(np.linalg.cholesky(F),G).conj(),1,2)))[:,0]],1)
    R.append(q.astype('f4')); k=(e<=0)|(abs(1-r)>.3); bad.append(np.concatenate([X[k],q[k]],1)); n+=len(X)
R=np.concatenate(R); B=np.concatenate(bad); med=np.median(R[:,2]); np.savez(OUT,R=R,B=B,med=med)
rk=lambda v: np.searchsorted(np.sort(R[:,2]),v)/len(R)
print(f'scan {NAME}: {len(R)} points, non-positive {(R[:,0]<=0).sum()}, error above 0.3 {(abs(1-R[:,1])>.3).sum()}, above 1 {(abs(1-R[:,1])>1).sum()}, largest {abs(1-R[:,1]).max():.2f}, mean {abs(1-R[:,1]).mean():.5f}')
b=B[B[:,12]<=0]
if len(b): print(f'scan {NAME}: ranks of non-positive points in |dp|^2, quantiles 0 10 50 90 100%:',np.round(np.quantile(rk(b[:,14]),[0,.1,.5,.9,1]),5))
print(f'scan {NAME}: mean error by rank',*[f'{lo:g}-{hi:g}: {abs(1-R[w,1]).mean():.4f}' for lo,hi in ((0,1e-4),(1e-4,1e-3),(1e-3,.01),(.01,.05),(.05,.15),(.15,1)) for w in [(rk(R[:,2])>=lo)&(rk(R[:,2])<hi)]])
