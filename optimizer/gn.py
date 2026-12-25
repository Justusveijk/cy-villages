# Gauss-Newton (SPRING form) for a cymetric PhiFS network. See PLAN.md. Needs the npz from prepare.py.
#   python gn.py --init=warm|scratch --seconds=500 --batch=1000 --lr=1 --damp=1e-3 --mu=0.9 --lam=1 --tag=x [--resume]
import sys, time, os, csv, numpy as np, jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
a = dict(init='warm', seconds='500', batch='1000', lr='1', damp='1e-3', mu='0.9', lam='1', tag='t', data='r02_0.npz', half='1e9', seed='0')
a.update(dict(s[2:].split('=') for s in sys.argv[1:] if '=' in s))
D = np.load(a['data']); kap = float(D['kappa']); N = int(a['batch']); LAM = float(a['lam']); MU = float(a['mu'])
get = lambda k: [jnp.asarray(D[f'{n}_{k}']) for n in ('X', 'pb', 'fs', 'om', 'xp')]
TR, VA = get('train'), get('val')
W = [D[f'w{i}'] for i in range(9)]
if a['init'] == 'scratch':                       # Glorot uniform, as Keras
    r = np.random.default_rng(int(a['seed']))
    W = [r.uniform(-1, 1, w.shape).astype('f4')*np.sqrt(6/sum(w.shape)) if w.ndim == 2 else np.zeros_like(w) for w in W]
def phi(p, x):
    for i in range(0, 8, 2): x = jax.nn.gelu(x@p[i] + p[i+1], approximate=False)
    return (x@p[8])[0]
def ratio(p, x, pb, fs, om):                     # det g / (kappa Omega)
    re, im = pb.real, pb.imag
    V = jnp.concatenate([jnp.concatenate([re, im], 1), jnp.concatenate([-im, re], 1)])   # 6 real directions
    H = V @ jax.vmap(lambda v: jax.jvp(jax.grad(lambda z: phi(p, z)), (x,), (v,))[1])(V).T
    A, B = H[:3, :3] + H[3:, 3:], H[:3, 3:] - H[3:, :3]
    g = fs + 0.25*(A + SIGN*1j*B)
    d = (g[0,0]*(g[1,1]*g[2,2]-g[1,2]*g[2,1]) - g[0,1]*(g[1,0]*g[2,2]-g[1,2]*g[2,0]) + g[0,2]*(g[1,0]*g[2,1]-g[1,1]*g[2,0])).real
    return d/(kap*om)
SIGN = 1.
p0, unravel = ravel_pytree([jnp.asarray(w) for w in W])
def evalu(th):
    p = unravel(th)
    r = jax.lax.map(lambda b: ratio(p, *b), tuple(VA[:4]), batch_size=1000)
    t = jnp.abs(jax.vmap(jax.vmap(lambda z: phi(p, z)))(VA[4]) - jax.vmap(lambda z: phi(p, z))(VA[0])[:, None])
    return jnp.abs(1-r).mean(), t.sum(1).mean()/54
evalj = jax.jit(evalu)
def res(th, x, pb, fs, om, xq):
    p = unravel(th); return jnp.stack([ratio(p, x, pb, fs, om) - 1, LAM*(phi(p, xq) - phi(p, x))])
@jax.jit
def step(th, prev, key, lr, damp):
    k1, k2 = jax.random.split(key); i = jax.random.randint(k1, (N,), 0, len(TR[0])); j = jax.random.randint(k2, (N,), 0, 6)
    b = (*[t[i] for t in TR[:4]], TR[4][i, j])
    f = lambda *z: jax.vjp(lambda t: res(t, *z), th)
    def one(z):
        r, vj = jax.vjp(lambda t: res(t, *z), th); return r, jax.vmap(lambda e: vj(e)[0])(jnp.eye(2))
    r, J = jax.lax.map(one, b, batch_size=250)
    r = r.reshape(-1)/jnp.sqrt(N); J = J.reshape(2*N, -1)/jnp.sqrt(N)
    K = J@J.T; K = K + damp*jnp.eye(2*N)
    d = J.T@jax.scipy.linalg.solve(K, r - MU*(J@prev), assume_a='pos') + MU*prev
    return th - lr*d, d, (r@r), jnp.linalg.norm(d), jnp.trace(K)/(2*N)
if __name__ == '__main__':
    os.makedirs('runs', exist_ok=True); ck = f"runs/{a['tag']}.npz"; log = f"runs/{a['tag']}.csv"
    th, prev, n, T = p0, jnp.zeros_like(p0), 0, 0.
    if '--resume' in sys.argv: c = np.load(ck); th, prev, n, T = jnp.asarray(c['th']), jnp.asarray(c['prev']), int(c['n']), float(c['T'])
    else:
        s, t = evalj(th); print(f'start sigma {s:.5f} trans {t:.6f}', flush=True)
        if a['init'] == 'warm': print('cymetric    ', D['sigma_check'], D['t_check'])
        open(log, 'w').write(f'step,seconds,sigma,transition,batch_loss,stepnorm # {a}\n0,0,{s},{t},,\n')
    step(th, prev, jax.random.key(0), 0., 1.)[0].block_until_ready(); evalj(th)    # compile outside the clock
    T0 = T; t0 = time.time()
    while T - T0 < float(a['seconds']):
        n += 1; lr = float(a['lr'])*0.5**(n/float(a['half']))
        th, prev, L, dn, trk = step(th, prev, jax.random.key(1000003*int(a['seed'])+n), lr, float(a['damp']))
        if n in (1, 2, 5) or n % 10 == 0:
            L.block_until_ready(); T = T0 + time.time() - t0; s, t = evalj(th); s, t = float(s), float(t); t0 += time.time() - t0 - (T - T0)
            print(f'{n:4d} {T:5.0f}s sigma {s:.4f} trans {t:.6f} L {float(L):.5f} |d| {float(dn):.3f} trK {float(trk):.3g}', flush=True)
            open(log, 'a').write(f'{n},{T:.1f},{s},{t},{float(L)},{float(dn)}\n')
            if not np.isfinite(s): break
    np.savez(ck, th=th, prev=prev, n=n, T=T)
