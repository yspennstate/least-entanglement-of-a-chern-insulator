"""(1) disorder, (2) lowest Landau level, (3) the pump that reaches equality."""
import numpy as np
c_h = (np.log(4)-1)/4
ent = lambda l: -(l*np.log(l)+(1-l)*np.log(1-l)).sum()
# (3) pump a0 -> b0 -> a1, k in [0,2pi], speed 1/2; cut between cell 0 and cell 1
k = (np.arange(200000)+.5)/200000*2*np.pi; nu = np.where(k < np.pi, 1e-300, np.sin((k-np.pi)/2)**2); nu = np.clip(nu, 1e-15, 1-1e-15)
print("pump: S/L * M / c = %.6f" % (np.mean(-(nu*np.log(nu)+(1-nu)*np.log(1-nu)))*0.5/c_h))
# (2) Landau level, magnetic length 1: nu(k) = erfc(k)/2, |d_k P| = 1/sqrt 2
from math import erfc
x = np.linspace(-7, 7, 40001); nu = np.clip([0.5*erfc(t) for t in x], 1e-300, 1-1e-16); dx = x[1]-x[0]; q = np.array([0.5*erfc(-t) for t in x]); q = np.clip(q, 1e-300, 1)
S = -(nu*np.log(nu)+q*np.log(q)).sum()*dx/(2*np.pi); V = (nu*q).sum()*dx/(2*np.pi); M = 1/np.sqrt(2)
print("Landau level: S/L %.4f bound %.4f ratio %.3f; Var/L %.4f bound %.4f ratio %.3f" % (S, c_h/M, S*M/c_h, V, 1/(32*M), 32*M*V))
# (1) disorder
sx = np.array([[0,1],[1,0]], complex); sy = np.array([[0,-1j],[1j,0]]); sz = np.diag([1.,-1.]).astype(complex)
def ham(Lx, Ly, m, W, rng, th):
    n = Lx*Ly; H = np.zeros((2*n, 2*n), complex); ix = lambda x, y: 2*((x%Lx)*Ly+(y%Ly))
    for a in range(Lx):
        for b in range(Ly):
            i = ix(a,b); H[i:i+2,i:i+2] += m*sz + W*(rng.random()-.5)*np.eye(2) + W*(rng.random()-.5)*sz
            for (j, hop) in ((ix(a+1,b), (sz-1j*sx)/2), (ix(a,b+1), (sz-1j*sy)/2*(np.exp(1j*th) if b == Ly-1 else 1))):
                H[j:j+2,i:i+2] += hop; H[i:i+2,j:j+2] += hop.conj().T
    return H
Lx, Ly = 20, 16
for W in (0., 1., 2.):
    rng = np.random.default_rng(20261225); out = []
    seed = rng.integers(1 << 30)
    for th in (0.4, 2.0, 3.6, 5.2):
        e, U = np.linalg.eigh(ham(Lx, Ly, -1., W, np.random.default_rng(seed), th)); N = Lx*Ly; F = U[:,:N]; P = F@F.conj().T
        # twist spread evenly: multiply by exp(i th y/L)
        y = np.repeat(np.tile(np.arange(Ly), Lx), 2); xx = np.repeat(np.repeat(np.arange(Lx), Ly), 2)
        u = np.exp(2j*np.pi*y/Ly); K = P*(u[:,None]-u[None,:]); M = np.linalg.norm(K, 2)/(2*np.sin(np.pi/Ly))
        A = P[np.ix_(xx < Lx//2, xx < Lx//2)]; l = np.clip(np.linalg.eigvalsh(A), 1e-15, 1-1e-15); out.append((ent(l)/(2*Ly), (l*(1-l)).sum()/(2*Ly), M, e[N]-e[N-1]))
    S, V, M, g = np.array(out).T
    print("disorder %.1f gap %.3f M %.3f S/L %.4f bound %.4f ratio %.2f Var/L %.4f bound %.4f" % (W, g.min(), M.max(), S.mean(), c_h/M.max(), S.mean()*M.max()/c_h, V.mean(), 1/(32*M.max())), flush=True)
