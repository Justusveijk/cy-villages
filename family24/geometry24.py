# Fast geometry for millions of (2,4) points, numpy only. Checked against cymetric on 2,000 to 5,000 points: pullbacks 1e-6, Fubini-Study eigenvalues 3e-7, |Omega|^2 7e-7.
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import shapes24 as S
def lines(c,n,rng):                             # all roots along n random lines; half the lines in P1, half in P3
    g=lambda m,k: rng.normal(size=(m,k))+1j*rng.normal(size=(m,k)); C=c.reshape(3,35); o=[]
    def mon(z,E):
        d=E[0].sum(); pw=np.stack([z**j for j in range(d+1)],2); return np.prod(pw[:,np.arange(z.shape[1]),E],2)
    for deg,m in ((2,n//2),(4,n-n//2)):
        a,b,a2,b2=g(m,2),g(m,4),g(m,2),g(m,4); t=np.exp(2j*np.pi*np.arange(deg+1)/(deg+1))
        at=lambda t:(a+t[:,None]*a2,b) if deg==2 else (a,b+t[:,None]*b2)
        q=[]
        for x in t: u,w=at(np.full(m,x)); q.append(((mon(u,S.E1)@C)*mon(w,S.E3)).sum(1))
        k=np.fft.fft(np.stack(q,1),axis=1)/(deg+1); M=np.zeros((m,deg,deg),complex); M[:,np.arange(1,deg),np.arange(deg-1)]=1; M[:,:,-1]=-k[:,:-1]/k[:,-1:]
        for r in np.linalg.eigvals(M).T: u,w=at(r); o.append(np.concatenate([u,w],1))      # all roots
    z=np.concatenate(o); p=np.argmax(abs(z[:,:2]),1); q=2+np.argmax(abs(z[:,2:]),1); i=np.arange(len(z)); z[:,:2]/=z[i,p][:,None]; z[:,2:]/=z[i,q][:,None]
    return np.concatenate([z.real,z.imag],1)
def grads(z,c):                                   # dp/dz_j, unnormalised
    C=c.reshape(3,35); r=[]
    for s,n,E in ((0,2,S.E1),(2,4,S.E3)):
        q=z[:,s:s+n]; d=E[0].sum(); pw=np.stack([q**j for j in range(d+1)],2); dp=np.stack([0*q]+[j*q**(j-1) for j in range(1,d+1)],2); a,e=pw[:,np.arange(n),E],dp[:,np.arange(n),E]
        r.append((a.prod(2),np.stack([np.prod([e[:,:,l] if l==j else a[:,:,l] for l in range(n)],0) for j in range(n)],1)))
    (ma,da),(mb,db)=r; return np.concatenate([np.einsum('nia,na->ni',da,mb@C.T),np.einsum('na,nia->ni',ma@C,db)],1)
def pullback(X,c):                                # 3x6 Jacobian in cymetric's convention
    z=X[:,:6]+1j*X[:,6:]; N=len(z); g=grads(z,c); i=np.arange(N); one=np.stack([np.argmax(abs(z[:,:2]),1),2+np.argmax(abs(z[:,2:]),1)],1)
    m=np.ones((N,6),bool); m[i,one[:,0]]=0; m[i,one[:,1]]=0; el=np.argmax(np.where(m,abs(g),-1),1); m[i,el]=0
    free=np.nonzero(m)[1].reshape(N,3); J=np.zeros((N,3,6),complex)
    for a in range(3): J[i,a,free[:,a]]=1; J[i,a,el]=-g[i,free[:,a]]/g[i,el]
    return J,g,el
def fs(X,J):
    z=X[:,:6]+1j*X[:,6:]; G=np.zeros((len(z),6,6),complex)
    for s,n in ((0,2),(2,4)):
        q=z[:,s:s+n]; k=(abs(q)**2).sum(1)[:,None,None]; G[:,s:s+n,s:s+n]=(k*np.eye(n)-np.einsum('ni,nj->nij',q.conj(),q))/k**2/np.pi
    return np.einsum('nai,nij,nbj->nab',J,G,J.conj())
