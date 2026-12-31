# Check of recount.py on 40 made-up villages with known size.   python planted.py
import shapes
import numpy as np, recount as rc, scan
o=[]
for sd in range(40):
    rng=np.random.default_rng(sd); r=np.geomspace(.09,.75,22); Q=np.linalg.qr(rng.normal(size=(22,22)))[0]; A=(Q/r**2)@Q.T; G=A+.3*np.diag(np.diag(A)); f=lambda u: np.einsum('ni,ij,nj->n',u,A,u)**-.5; p=scan.acg(G,300,rng)[0]; G=scan.refine(G,p,f(p)); lam,U=np.linalg.eigh(G); lam/=np.exp(np.log(lam).mean()); Gs=[(U*lam**q)@U.T for q in rc.POW]
    u=rc.draw(Gs,300,rng); x=f(u)**22/rc.mix(u,Gs); o.append((x.mean()/np.prod(r), x.sum()**2/(x**2).sum()))
o=np.array(o); print('40 planted villages with refined axes, p/exact quantiles 10/50/90%',np.quantile(o[:,0],[.1,.5,.9]).round(2),'median effective sample',np.median(o[:,1]).round(0))
