# python diagnose24.py DATA.npz SCAN.npz: what sets the non-positive points of a scan apart from ordinary points with the same |dp|^2?
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from geometry24 import *
def feats(X,c):
    r=[feats_(X[k:k+20000],c) for k in range(0,len(X),20000)]; return {k:np.concatenate([q[k] for q in r]) for k in r[0]}
def feats_(X,c):
    z=X[:,:6]+1j*X[:,6:]; z=z.copy()
    for s,n in ((0,2),(2,4)): z[:,s:s+n]/=np.linalg.norm(z[:,s:s+n],axis=1,keepdims=True)
    g=grads(z,c); N=len(z); C=c.reshape(3,35)
    def m2(q,E):                                  # values, grads, hessians of monomials
        d=E[0].sum(); n=q.shape[1]; p=[np.stack([ (np.prod([j-l for l in range(k)]) if k else 1)*(q**max(j-k,0))*(j>=k) for j in range(d+1)],2)[:,np.arange(n),E] for k in range(3)]
        f=lambda o: np.prod([p[o[l]][:,:,l] for l in range(n)],0); e=np.eye(n,dtype=int)
        return f([0]*n),np.stack([f(e[i]) for i in range(n)],1),np.stack([np.stack([f(e[i]+e[j]) for j in range(n)],1) for i in range(n)],1)
    a0,a1,a2=m2(z[:,:2],S.E1); b0,b1,b2=m2(z[:,2:],S.E3); H=np.zeros((N,6,6),complex)
    H[:,:2,:2]=np.einsum('nija,ab,nb->nij',a2,C,b0,optimize=True); H[:,2:,2:]=np.einsum('na,ab,nijb->nij',a0,C,b2,optimize=True); H[:,:2,2:]=np.einsum('nia,ab,njb->nij',a1,C,b1,optimize=True); H[:,2:,:2]=np.swapaxes(H[:,:2,2:],1,2)
    B=np.zeros((N,6,3),complex); B[:,:2,0]=z[:,:2]; B[:,2:,1]=z[:,2:]; B[:,:,2]=g.conj()   # normal space: v with <z_A,v>=0,<z_B,v>=0, g.v=0
    U,_,_=np.linalg.svd(B); T=U[:,:,3:]                                               # orthonormal complement
    h=np.einsum('nia,nij,njb->nab',T,H,T); sv=np.linalg.svd(h,compute_uv=False); sA=(abs(g[:,:2])**2).sum(1); sB=(abs(g[:,2:])**2).sum(1); s=sA+sB
    return dict(s=s,sA=sA,sB=sB,fracA=sA/s,Hmax=sv[:,0],Hmin=sv[:,2],Hmid=sv[:,1],curv=(sv**2).sum(1)/s,curvmin=sv[:,2]**2/s,HA=np.linalg.norm(H[:,:2,:2],axis=(1,2)),HB=np.linalg.norm(H[:,2:,2:],axis=(1,2)),HAB=np.linalg.norm(H[:,:2,2:],axis=(1,2)), tA=(abs(T[:,:2])**2).sum((1,2)))
D,SC=sys.argv[1:3]; c=np.load(D)['coef']; Q=np.load(SC); B=Q['B']; Rs=np.sort(Q['R'][:,2]); bad=B[B[:,12]<=0]; big=B[abs(1-B[:,13])>.3]
X=lines(c,70000,np.random.default_rng(5)); F=feats(X,c); print('check s',abs(F['s'][:1000]/S.grad2(X[:1000],c)-1).max(),len(X))
def auc(b,name):
    f=feats(b[:,:12],c); ls=np.log(F['s']); o=np.argsort(ls); idx=np.searchsorted(ls[o],np.log(f['s'])); print(name,len(b))
    for k in F:                                    # percentile of the bad point among the 200 points nearest in s
        u=[]
        for j,i in enumerate(idx): w=o[max(0,i-100):i+100]; u.append((F[k][w]<f[k][j]).mean())
        a=np.array([(F[k]<v).mean() for v in f[k][:500]]); print(f'  {k:8s} matched-in-s pct median {np.median(u):.2f} [{np.quantile(u,.1):.2f},{np.quantile(u,.9):.2f}]   overall pct {np.median(a):.4f} [{np.quantile(a,.1):.4f},{np.quantile(a,.9):.4f}]')
auc(bad,'non-positive'); r=np.random.default_rng(0); auc(big[r.permutation(len(big))[:600]],'large error')
z=bad[:,:6]+1j*bad[:,6:12]; 
for s,n in ((0,2),(2,4)): z[:,s:s+n]/=np.linalg.norm(z[:,s:s+n],axis=1,keepdims=True)
ov=np.minimum(abs(z[:,:2]@z[:,:2].conj().T),abs(z[:,2:]@z[:,2:].conj().T)); d=np.arccos(np.clip(ov,0,1)); lab=-np.ones(len(z),int); k=0
for i in range(len(z)):
    if lab[i]<0:
        st=[i]; lab[i]=k
        while st:
            j=st.pop(); w=np.where((d[j]<.12)&(lab<0))[0]; lab[w]=k; st+=list(w)
        k+=1
u,n=np.unique(lab,return_counts=True); print('clusters of non-positive points (0.12 rad):',k,'sizes',np.sort(n)[::-1][:25])
