"""Half-plane entanglement of the Qi-Wu-Zhang model per unit length against the bounds by the Chern number.
entropy >= (ln4-1)|C|/(4M), number variance >= |C|/(32M), M = max |d_ky P|; second form with M replaced by v/Delta."""
import numpy as np
c_h = (np.log(4)-1)/4
def dvec(kx, ky, m): return np.array([np.sin(kx), np.sin(ky), m+np.cos(kx)+np.cos(ky)])
def run(m, Lx=96, Ly=240):
    kx = 2*np.pi*np.arange(Lx)/Lx; S = V = 0.; M = 0.; gap = 9.; dens = []
    s = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]], complex); h = 1e-5; l = Lx//2; D = (np.arange(l)[:,None]-np.arange(l)[None])%Lx
    for ky in 2*np.pi*(np.arange(Ly)+.5)/Ly:
        d = dvec(kx, ky+0*kx, m); e = np.sqrt((d**2).sum(0)); n = d/e; gap = min(gap, 2*e.min())
        n2 = dvec(kx, ky+h+0*kx, m); n2 = n2/np.sqrt((n2**2).sum(0)); n1 = dvec(kx, ky-h+0*kx, m); n1 = n1/np.sqrt((n1**2).sum(0))
        M = max(M, 0.5*np.sqrt((((n2-n1)/(2*h))**2).sum(0)).max())
        G = np.fft.ifft(0.5*(np.eye(2)[:,:,None]-np.einsum("aij,ax->ijx", s, n)), axis=2)
        A = G[:,:,D].transpose(2,0,3,1).reshape(2*l,2*l); lam = np.clip(np.linalg.eigvalsh(A),1e-15,1-1e-15); dens.append(lam)
        S += -(lam*np.log(lam)+(1-lam)*np.log(1-lam)).sum(); V += (lam*(1-lam)).sum()
    return S/(2*Ly), V/(2*Ly), M, gap, np.concatenate(dens)          # two cuts on the torus
if __name__ == "__main__":
    for m in (-0.3, -1.0, -1.5, -1.8, -1.95, -3.0):
        S, V, M, gap, dens = run(m); C = int(0 < abs(m) < 2); v = 1.0 if False else None
        # speed: norm of dH/dky = |d_ky d| = 1 for this model
        print("m %.2f C %d gap %.3f M %.3f  S/L %.4f bound %.4f ratio %.2f | Var/L %.4f bound %.4f ratio %.2f | gap form %.4f" % (m, C, gap, M, S, c_h*C/M, S*M/c_h, V, C/(32*M), 32*M*V, c_h*C*gap/1.0))
        if C:
            q = np.linspace(.05,.95,10); H = np.histogram(dens, q)[0]/(2*240); a = np.arcsin(np.sqrt(q)); lo = C/(4*np.pi*M)*2*np.diff(a); print("   level counts / arcsine bound", np.round(H/lo, 2))
