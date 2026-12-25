# Samples one shape and precomputes pullbacks for gn.py / small_gn.py. REPO=... [BASE=A] SHAPE=r0.2_0 OUT=r02_0.npz python prepare.py  (needs specialist_{BASE}.weights.h5 here)
import sys, os; sys.argv=['x','--base='+os.environ.get('BASE','A')]; sys.path.insert(0,os.environ['REPO']+'/scripts')
import numpy as np, tensorflow as tf, convergence as C, h5py
name,out=os.environ['SHAPE'],os.environ['OUT']
b=C.recipe(C.BASE_SEED); eps,i=map(float,name[1:].split('_')); s=C.make_shape(name,b if eps==0 else C.recipe(500+10*C.BASE_SEED+int(i),b,eps)); core=C.new_core(); core.load_weights(C.SPEC); m=C.wrap(core,s['B'],1e-3)
def patches(X):
    fixed=m._find_max_dQ_coords(X); op=tf.reshape(tf.gather(m.fixed_patches,fixed),(-1,m.nProjective))
    mask=tf.cast(m._indices_to_mask(op),tf.bool); cp=tf.complex(X[:,:6],X[:,6:])
    pp=m._get_patch_coordinates(tf.repeat(cp,m.nTransitions,axis=0),mask)
    return tf.reshape(tf.concat([tf.math.real(pp),tf.math.imag(pp)],-1),(-1,m.nTransitions,12)).numpy()
d={'kappa':m.kappa.numpy(),'coef':s['c'],'coef_wrong':C.recipe(987654)}
for k in ['train','val']:
    X=tf.constant(s['d'][f'X_{k}'],tf.float32); y=s['d'][f'y_{k}']
    L=[[],[],[]]
    for i in range(0,len(X),5000):
        x=X[i:i+5000]; pb=m.pullbacks(x); L[0].append(pb.numpy()); L[1].append(m.fubini_study_pb(x,pb=pb).numpy()); L[2].append(patches(x))
    d.update({f'X_{k}':X.numpy(),f'om_{k}':y[:,-1].astype('f4'),f'w_{k}':y[:,-2].astype('f4'),f'pb_{k}':np.concatenate(L[0]),f'fs_{k}':np.concatenate(L[1]),f'xp_{k}':np.concatenate(L[2])})
xv=s['d']['X_val'].astype('f4'); g=np.concatenate([m(tf.constant(xv[i:i+1000])).numpy() for i in range(0,5000,1000)])
d['g_val_check']=g; d['sigma_check']=C.sigma(m,s['d']); d['t_check']=float(tf.reduce_mean(m.compute_transition_loss(tf.constant(xv))))
for i,w in enumerate(core.get_weights()): d[f'w{i}']=w; print(w.shape)
print('sigma',d['sigma_check'],'trans',d['t_check'],'kappa',d['kappa'],m.nTransitions)
np.savez(out,**d)
