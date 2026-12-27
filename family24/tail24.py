# python tail24.py SHAPE.npz N MILLIONS OUT.npz SEED : N points spread evenly in log(rank of |dp|^2) up to rank 0.15
# See PLAN2.md. No sampling weights, so --fitk must not be used with these points.
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from geometry24 import *
D,N,MM,OUT,seed=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4],int(sys.argv[5]); c=np.load(D)['coef']; rng=np.random.default_rng(seed)
X=lines(c,60000,rng); s=S.grad2(X,c); cut=np.quantile(s,.15); med=np.median(s); keep=[];n=0
cuts=np.quantile(s,[.15,.01])
while n<MM*1e6:
    X=lines(c,60000,rng); s=S.grad2(X,c); n+=len(X); k=(s<cuts[1])|((s<cuts[0])&(rng.random(len(s))<.05)); keep.append((X[k],s[k],np.where(s[k]<cuts[1],1.,20.)))
X,s,w=[np.concatenate(a) for a in zip(*keep)]; o=np.argsort(s); X,s,w=X[o],s[o],w[o]; rk=np.cumsum(w)/n
b=np.floor(np.log10(rk/rk.max())*4).astype(int); u=np.unique(b); left=N; pick=[]
for j,q in enumerate(sorted(u,key=lambda q:(b==q).sum())):
    i=np.where(b==q)[0]; t=min(len(i),left//(len(u)-j)); pick.append(rng.permutation(i)[:t]); left-=t
i=np.concatenate(pick); X=X[i]; J,g,el=pullback(X,c); F=fs(X,J); om=1/abs(g[np.arange(len(X)),el])**2
np.savez(OUT,X_train=X.astype('f4'),om_train=om.astype('f4'),w_train=np.full(len(X),np.nan,'f4'),pb_train=J.astype('c8'),fs_train=F.astype('c8'))
print('candidates',n,'chosen',len(X),'ranks',np.quantile(rk[i],[0,.1,.25,.5,.75,1]),'s/med min',s.min()/med)
