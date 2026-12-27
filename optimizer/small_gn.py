# Small patch-invariant network trained by Levenberg-Marquardt. See PLAN.md (amendment).
#   python small_gn.py --data=r02_0.npz --base=fs|warm --init=FILE|none --width=32 --depth=2 --batch=10000 --steps=100 --tag=x
import sys, time, os, numpy as np, jax, jax.numpy as jnp
from jax.flatten_util import ravel_pytree
a = dict(data='r02_0.npz', base='fs', init='none', width='32', depth='2', batch='10000', steps='100', seconds='1e9', tag='s', seed='0', damp='1e-3', floor='1e-9', opt='lm', lr='1e-3', mb='256', extra='', frozen='', fitk='0', sing='', amb='2,2', deg='3,3')
# --sing=coef (or coef_wrong, a control) adds inputs log(s/s0 + c) with s = |dp|^2 of the shape's own (or an unrelated) polynomial, stored by prepare.py; see singular/PLAN.md
# --amb=1,3 --deg=2,4: another two-factor family, here (2,4) in P1 x P3 (family24/); the default is the bicubic
# --extra=a.npz,b.npz adds training points; --frozen=a.npz,.. adds frozen trained networks to the base metric; --fitk=1 corrects the constant kappa from the starting network (the volume is topological, so the weighted mean of det g/(kappa Omega) must be 1)
a.update(dict(s[2:].split('=') for s in sys.argv[1:] if '=' in s))
D = np.load(a['data']); kap = float(D['kappa']); w, dep, N = int(a['width']), int(a['depth']), int(a['batch'])
rng = np.random.default_rng(int(a['seed']))
AMB, DEG = [[int(v) for v in a[k].split(',')] for k in ('amb', 'deg')]; NC = sum(AMB) + 2; FAC = [(0, AMB[0]+1), (AMB[0]+1, AMB[1]+1)]   # (offset, size) of each projective factor
sizes = [sum(n*n for _, n in FAC) + (3 if a['sing'] else 0)] + [w]*dep + [1]
P = [(rng.normal(size=(m, n)).astype('f4')/np.sqrt(m)*(1 if n > 1 else 0.1), rng.normal(size=n).astype('f4')*(n > 1)) for m, n in zip(sizes, sizes[1:])]
def expo(n, d): return np.array([m for m in __import__('itertools').product(range(d+1), repeat=n) if sum(m) == d])   # monomial order of scripts/convergence.py
EXP = [expo(n, d) for (_, n), d in zip(FAC, DEG)]
def mono(z, E):                                   # the monomials of z with exponents E, and their gradient (len(z), len(E))
    n, d = len(z), E.sum(1)[0]; pw = [jnp.ones_like(z)]
    for _ in range(d): pw.append(pw[-1]*z)
    dp = jnp.stack([0*z] + [k*pw[k-1] for k in range(1, d+1)], 1); pw = jnp.stack(pw, 1); i = np.arange(n); q, e = pw[i, E], dp[i, E]
    return q.prod(1), jnp.stack([jnp.stack([e[:, k] if k == j else q[:, k] for k in range(n)]).prod(0) for j in range(n)])
def grad2(x, C):                                  # |dp|^2 in the Fubini-Study metric of the ambient space where p = 0; same in every patch and scaling
    a, b = [x[s:s+n] + 1j*x[NC+s:NC+s+n] for s, n in FAC]; na, nb = jnp.sum(jnp.abs(a)**2), jnp.sum(jnp.abs(b)**2); a, b = a/jnp.sqrt(na), b/jnp.sqrt(nb)
    ma, da = mono(a, EXP[0]); mb, db = mono(b, EXP[1]); u, v = da@(C@mb), db@(ma@C); return jnp.sum(u.real**2 + u.imag**2) + jnp.sum(v.real**2 + v.imag**2)
if a['sing']:
    CP = jnp.asarray(D[a['sing']].reshape(len(EXP[0]), len(EXP[1])).astype('c8')); S0 = float(np.median(jax.jit(jax.vmap(lambda x: grad2(x, CP)))(jnp.asarray(D['X_train']))))
def feat(x):
    o = []
    for s, n in FAC:
        z = x[s:s+n] + 1j*x[NC+s:NC+s+n]; iu = np.triu_indices(n, 1); h = jnp.outer(z, z.conj())/jnp.sum(jnp.abs(z)**2)
        o += [jnp.diag(h).real - 1/n, h[iu].real, h[iu].imag]
    o = 2*jnp.concatenate(o)
    return jnp.concatenate([o, jnp.log(grad2(x, CP)/S0 + jnp.array([.02, .2, 1.], 'f4'))]) if a['sing'] else o
def phi(p, x):
    h = feat(x)
    for W, b in p[:-1]: h = jnp.tanh(h@W + b)
    return (h@p[-1][0])[0]*0.1
def ddphi(f, x, pb):                              # pulled-back d dbar of f
    re, im = pb.real, pb.imag
    V = jnp.concatenate([jnp.concatenate([re, im], 1), jnp.concatenate([-im, re], 1)])
    H = V @ jax.vmap(lambda v: jax.jvp(jax.grad(f), (x,), (v,))[1])(V).T
    return 0.25*(H[:3, :3] + H[3:, 3:] + 1j*(H[:3, 3:] - H[3:, :3]))
def ratio(p, x, pb, g0, om):
    g = g0 + ddphi(lambda z: phi(p, z), x, pb)
    d = (g[0,0]*(g[1,1]*g[2,2]-g[1,2]*g[2,1]) - g[0,1]*(g[1,0]*g[2,2]-g[1,2]*g[2,0]) + g[0,2]*(g[1,0]*g[2,1]-g[1,1]*g[2,0])).real
    return d/(kap*om)
def unflat(th, sizes):                            # same order as ravel_pytree
    o, k = [], 0
    for m, n in zip(sizes, sizes[1:]): o.append((jnp.asarray(th[k:k+m*n]).reshape(m, n), jnp.asarray(th[k+m*n:k+m*n+n]))); k += m*n + n
    return o
def load(k):                                      # --batch=0 means all training points
    src = [D] + ([np.load(e) for e in a['extra'].split(',') if e] if k == 'train' else [])
    x, pb, fs, om = [jnp.asarray(np.concatenate([d[f'{n}_{k}'] for d in src])) for n in ('X', 'pb', 'fs', 'om')]
    for q in a['frozen'].split(','):
        if q:
            Z = np.load(q); pz = unflat(Z['th'], list(Z['sizes']))
            fs = fs + jax.jit(lambda: jax.lax.map(lambda b: ddphi(lambda z: phi(pz, z), *b), (x, pb), batch_size=1000))()
    if a['base'] == 'warm':
        W = [D[f'w{i}'] for i in range(9)]
        def big(z):
            for i in range(0, 8, 2): z = jax.nn.gelu(z@W[i] + W[i+1], approximate=False)
            return (z@W[8])[0]
        fs = fs + jax.jit(lambda: jax.lax.map(lambda b: ddphi(big, *b), (x, pb), batch_size=1000))()
    return x, pb, fs, om
if __name__ == '__main__':
    TR, VA = load('train'), load('val'); N = N or len(TR[0]); th, un = ravel_pytree(jax.tree.map(jnp.asarray, P)); nw = len(th); FK = a['fitk'] == '1'; lk0 = 0.
    if a['init'] != 'none': Z = np.load(a['init']); th = jnp.asarray(Z['th']); lk0 = float(Z['logk']) if 'logk' in Z else 0.
    for q in a['frozen'].split(','):
        if q and a['init'] == 'none': Z = np.load(q); lk0 = float(Z['logk']) if 'logk' in Z else lk0
    if FK:                                        # held-out points are not used here
        w_ = jnp.asarray(np.concatenate([d['w_train'] for d in [D] + [np.load(e) for e in a['extra'].split(',') if e]]))
        q_ = jax.jit(lambda t: jax.lax.map(lambda z: ratio(un(t), *z), TR, batch_size=1000))(th); lk0 = -float(jnp.log((w_*q_).sum()/w_.sum()))
        print(f'kappa correction {lk0:.5f}', flush=True)
    n = nw; print(f'training points {len(TR[0])}, batch {N}', flush=True)
    r_ = lambda t, z: ratio(un(t), *z)*np.exp(lk0).astype('f4') - 1
    sig = jax.jit(lambda t: jnp.abs(jax.lax.map(lambda z: r_(t, z), VA, batch_size=1000)).mean())
    loss = jax.jit(lambda t, B: (jax.lax.map(lambda z: r_(t, z), B, batch_size=1000)**2).mean())
    @jax.jit
    def normal(t, B):
        f = lambda z: jax.value_and_grad(r_)(t, z)
        def acc(c, z):
            r, J = jax.vmap(f)(z); return (c[0] + J.T@J, c[1] + J.T@r, c[2] + r@r), None
        (A, g, L), _ = jax.lax.scan(acc, (jnp.zeros((n, n)), jnp.zeros(n), 0.), jax.tree.map(lambda q: q.reshape(N//1000, 1000, *q.shape[1:]), B))
        return A/N, g/N, L/N
    solve = jax.jit(lambda A, g, m: jax.scipy.linalg.solve(A + m*jnp.eye(n), g, assume_a='pos'))
    take = lambda s: tuple(q[jax.random.choice(jax.random.key(s), len(TR[0]), (N,), replace=False)] for q in TR)
    m = float(a['damp']); B = take(0); A, g, L = normal(th, B); solve(A, g, m); loss(th, B); s = float(sig(th))   # compile
    print(f"params {n}  start sigma {s:.4f}", flush=True); os.makedirs('runs', exist_ok=True)
    f = open(f"runs/{a['tag']}.csv", 'w'); f.write(f'step,seconds,sigma,train_loss,damping # {a} params {n}\n0,0,{s},,\n')
    T = 0.
    if a['opt'] == 'adam':                        # control: same network and loss, Adam with cosine decay over --seconds
        MB, S, lr0 = int(a['mb']), float(a['seconds']), float(a['lr'])
        @jax.jit
        def epoch(c, key, lr):
            def one(c, i):
                t, u, v, q = c; g = jax.grad(lambda t: (jax.vmap(lambda z: r_(t, z))(tuple(x[i] for x in TR))**2).mean())(t)
                q += 1; u = .9*u + .1*g; v = .999*v + .001*g*g
                return (t - lr*(u/(1-.9**q))/(jnp.sqrt(v/(1-.999**q)) + 1e-8), u, v, q), None
            idx = jax.random.permutation(key, len(TR[0]))[:len(TR[0])//MB*MB].reshape(-1, MB)
            return jax.lax.scan(one, c, idx)[0]
        c = (th, 0*th, 0*th, 0.); epoch(c, jax.random.key(0), 0.)[0].block_until_ready(); k = 0
        while T < S:
            k += 1; t0 = time.time(); c = epoch(c, jax.random.key(k), lr0*0.5*(1 + np.cos(np.pi*min(T/S, 1)))); c[0].block_until_ready(); T += time.time() - t0
            if k in (1, 2, 5) or k % 20 == 0: s = float(sig(c[0])); f.write(f'{k},{T:.2f},{s},,\n'); f.flush(); print(f'{k:4d} {T:6.1f}s sigma {s:.4f}', flush=True)
        th = c[0]; s = float(sig(th)); a['steps'] = '0'
    for k in range(1, int(a['steps'])+1):
        t0 = time.time(); B = take(k); A, g, L = normal(th, B); L = float(L)
        for _ in range(8):
            new = th - solve(A, g, m); Ln = float(loss(new, B))
            if np.isfinite(Ln) and Ln < L: th = new; m = max(m/3, float(a['floor'])); break
            m *= 4
        T += time.time() - t0; s = float(sig(th)); f.write(f'{k},{T:.2f},{s},{L},{m}\n'); f.flush()
        if k in (1, 2, 5) or k % 10 == 0: print(f'{k:4d} {T:6.1f}s sigma {s:.4f} batchL {L:.6f}->{Ln:.6f} damp {m:.1e}', flush=True)
        if T > float(a['seconds']): break
    np.savez(f"runs/{a['tag']}.npz", th=th, logk=lk0, seconds=T, sigma=s, sizes=sizes, **(dict(coef=np.array(CP), s0=S0) if a['sing'] else {})); print('final', T, s)
