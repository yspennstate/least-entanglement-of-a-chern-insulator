"""Data for the figures. Writes fig_data.json after every stage. Seed 20261225."""
import json, os, sys
from math import erfc
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lattice import ham, ent, dvec, SIG

cH = (np.log(4) - 1) / 4
out = json.load(open("fig_data.json")) if os.path.exists("fig_data.json") else {}


def save(k, v):
    out[k] = v
    json.dump(out, open("fig_data.json", "w"))
    print(k, "done", flush=True)


def levels(dfun, ky, Lx=64):
    """Eigenvalues of the correlation matrix of half of a ring of Lx cells at momentum ky; second output: state sits at the cut x = 0."""
    kx = 2 * np.pi * np.arange(Lx) / Lx
    d = dfun(kx, ky)
    n = d / np.sqrt((d ** 2).sum(0))
    l = Lx // 2
    D = (np.arange(l)[:, None] - np.arange(l)[None]) % Lx
    G = np.fft.ifft(0.5 * (np.eye(2)[:, :, None] - np.einsum("aij,ax->ijx", SIG, n)), axis=2)
    w, U = np.linalg.eigh(G[:, :, D].transpose(2, 0, 3, 1).reshape(2 * l, 2 * l))
    x = np.repeat(np.arange(l), 2)
    return np.clip(w, 1e-15, 1 - 1e-15), ((abs(U) ** 2) * x[:, None]).sum(0) < (l - 1) / 2


def speed(dfun, ky, h=1e-5):
    kx = 2 * np.pi * np.arange(256) / 256
    a, b = dfun(kx, ky + h), dfun(kx, ky - h)
    a, b = a / np.sqrt((a ** 2).sum(0)), b / np.sqrt((b ** 2).sum(0))
    return 0.5 * np.sqrt((((a - b) / (2 * h)) ** 2).sum(0)).max()


def gapof(dfun, kys):
    kx = 2 * np.pi * np.arange(256) / 256
    return min(2 * np.sqrt((dfun(kx, q) ** 2).sum(0)).min() for q in kys)


def qwz(m):
    return lambda kx, ky: dvec(kx, ky + 0 * kx, m)


def beb(mu):
    """The family of Budich, Eisert and Bergholtz, with a smooth step of width mu in k_y."""
    def d(kx, ky):
        t = min(abs(ky) / mu, 1.0)
        a = np.pi * t ** 3 * (10 - 15 * t + 6 * t * t)
        c, sn = np.cos(a), np.sin(a) * np.sign(ky)
        return np.stack([sn + 0 * kx, 0.5 * (1 + c) * np.sin(kx), 1 - c - 0.5 * (1 + c) * np.cos(kx)])
    return d


def flow():
    fl = {}
    for m in (-1.0, -1.5):
        pts = []
        for q in np.linspace(-np.pi, np.pi, 121):
            w, side = levels(qwz(m), q, 48)
            pts += [(round(float(q), 4), round(float(v), 5)) for v, t in zip(w, side) if t and 1e-3 < v < 1 - 1e-3]
        fl[str(m)] = pts
    save("flow", fl)


def scan():
    sc = []
    for m in np.r_[-0.1, -0.2, np.arange(-0.3, -1.95, -0.1), -1.95]:
        S = V = 0
        for q in 2 * np.pi * (np.arange(160) + .5) / 160:
            w, _ = levels(qwz(m), q)
            S += ent(w)
            V += (w * (1 - w)).sum()
        M = max(speed(qwz(m), q) for q in np.linspace(-np.pi, np.pi, 401))
        sc.append((float(m), S / 320, V / 320, float(M), float(gapof(qwz(m), np.linspace(-np.pi, np.pi, 201)))))
    save("scan", sc)


def family():
    bb = []
    for mu in (3.0, 2.0, 1.4, 1.0, 0.7, 0.5, 0.35, 0.25):
        S = V = 0
        for q in mu * (np.arange(160) - 79.5) / 80:
            w, _ = levels(beb(mu), q)
            S += ent(w)
            V += (w * (1 - w)).sum()
        f = mu / 80 / (2 * np.pi) / 2
        M = max(speed(beb(mu), q) for q in np.linspace(-mu, mu, 601))
        bb.append((mu, S * f, V * f, float(M), float(gapof(beb(mu), np.linspace(-mu, mu, 301)))))
    save("beb", bb)


def dens():
    """Levels per unit length and per unit angle a, where lambda = sin(a)^2. The bound is the constant |C|/(2 pi M)."""
    q = np.linspace(0, np.pi / 2, 19)
    dn = {}
    for m in (-1.0, -1.5):
        c, K = np.zeros(18), 720
        for k in 2 * np.pi * (np.arange(K) + .5) / K:
            c += np.histogram(np.arcsin(np.sqrt(levels(qwz(m), k, 48)[0])), q)[0]
        dn[str(m)] = (c / (2 * K) / (q[1] - q[0])).tolist()
    x = np.linspace(-6, 6, 100001)
    a = np.arcsin(np.sqrt([0.5 * erfc(t) for t in x]))
    dn["LL"] = (np.histogram(a, q)[0] * (x[1] - x[0]) / (2 * np.pi) / (q[1] - q[0])).tolist()
    save("dens", dn)


def fcs():
    th, K = np.linspace(0, np.pi, 25), 160
    acc = np.zeros(25)
    for k in 2 * np.pi * (np.arange(K) + .5) / K:
        w, _ = levels(qwz(-1.0), k)
        acc += -0.5 * np.log(1 - 4 * np.outer(np.sin(th / 2) ** 2, w * (1 - w))).sum(1)
    save("fcs", (acc / (2 * K)).tolist())


def squares():
    L = 40
    k = 2 * np.pi * np.arange(L) / L
    KX, KY = np.meshgrid(k, k, indexing="ij")
    d = dvec(KX.ravel(), KY.ravel(), -1.0).reshape(3, L, L)
    n = d / np.sqrt((d ** 2).sum(0))
    G = np.fft.ifft2(0.5 * (np.eye(2)[:, :, None, None] - np.einsum("aij,axy->ijxy", SIG, n)), axes=(2, 3))
    sq = []
    for l in range(2, 17, 2):
        X = np.array([(a, b) for a in range(l) for b in range(l)])
        D = X[:, None] - X[None]
        w = np.linalg.eigvalsh(G[:, :, D[..., 0] % L, D[..., 1] % L].transpose(2, 0, 3, 1).reshape(2 * l * l, 2 * l * l))
        w = np.clip(w, 1e-15, 1 - 1e-15)
        sq.append((l, float(ent(w)), float((w * (1 - w)).sum())))
    save("squares", sq)


def disorder():
    ds = []
    Lx, Ly = 16, 14
    y = np.repeat(np.tile(np.arange(Ly), Lx), 2)
    xx = np.repeat(np.repeat(np.arange(Lx), Ly), 2)
    u = np.exp(2j * np.pi * y / Ly)
    half = np.ix_(xx < Lx // 2, xx < Lx // 2)
    for W in (0., .5, 1., 1.5, 2., 2.5, 3.):
        r = []
        for sd in range(3 if W else 1):
            for t in (0.8, 2.4, 4.0, 5.6):
                e, U = np.linalg.eigh(ham(Lx, Ly, -1., W, np.random.default_rng(20261225 + sd), t))
                N = Lx * Ly
                P = U[:, :N] @ U[:, :N].conj().T
                M = np.linalg.norm(P * (u[:, None] - u[None, :]), 2) / (2 * np.sin(np.pi / Ly))
                w = np.clip(np.linalg.eigvalsh(P[half]), 1e-15, 1 - 1e-15)
                r.append((ent(w) / (2 * Ly), M, e[N] - e[N - 1]))
        r = np.array(r)
        ds.append((W, float(r[:, 0].mean()), float(r[:, 1].max()), float(r[:, 2].min())))
        print(ds[-1], flush=True)
    save("disorder", ds)


if __name__ == "__main__":
    for name, job in (("flow", flow), ("scan", scan), ("beb", family), ("dens", dens), ("fcs", fcs), ("squares", squares), ("disorder", disorder)):
        if name not in out:
            job()
