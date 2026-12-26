"""Hofstadter model, flux p/q per plaquette, hopping 1, r lowest bands filled: entropy and number variance per unit length of a cut,
M = sup over k of the norm of dP/dk, the gap, and the constants of the closed forms. Writes hofstadter.json."""
import json
import numpy as np


def run(p, q, r, cells, K=240):
    L = q * cells
    x = np.arange(L)
    half = x < L // 2
    S = V = M = 0
    gap = 9
    hop = np.zeros((L, L))
    hop[x, (x + 1) % L] = hop[(x + 1) % L, x] = -1
    n = r * cells
    for k in 2 * np.pi * (np.arange(K) + .5) / K:
        w, U = np.linalg.eigh(hop - 2 * np.diag(np.cos(k + 2 * np.pi * p * x / q)))
        gap = min(gap, w[n] - w[n - 1])
        occ, emp = U[:, :n], U[:, n:]
        D = emp.T @ (2 * np.sin(k + 2 * np.pi * p * x / q)[:, None] * occ) / (w[:n][None] - w[n:][:, None])
        M = max(M, np.linalg.norm(D, 2))
        l = np.clip(np.linalg.eigvalsh(occ[half] @ occ[half].T), 1e-15, 1 - 1e-15)
        S += -(l * np.log(l) + (1 - l) * np.log(1 - l)).sum()
        V += (l * (1 - l)).sum()
    return dict(p=p, q=q, r=r, S=S / (2 * K), V=V / (2 * K), M=float(M), gap=float(gap))


res = []
for q in (3, 4, 5, 6, 7, 8):
    d = run(1, q, 1, 2 * (60 // (2 * q)) if q % 2 else 60 // q // 2 * 2)
    c = (np.log(4) - 1) / 4
    res.append(d)
    print("1/%d gap %.4f M %.4f 2/gap %.4f S/L %.4f bound %.4f ratio %.3f Var/L %.4f bound %.4f gap bound on S %.4f" % (
        q, d["gap"], d["M"], 2 / d["gap"], d["S"], c / d["M"], d["S"] * d["M"] / c, d["V"], 1 / (32 * d["M"]), c * d["gap"] / 2), flush=True)
json.dump(res, open("hofstadter.json", "w"))
a = (np.arange(400000) + .5) / 400000 * np.pi / 2
s2 = np.sin(a) ** 2
I = lambda f: f.mean() * np.pi / 2
print("Renyi 2: %.6f closed %.6f" % (I(-np.log(s2 ** 2 + (1 - s2) ** 2)) / (2 * np.pi), 0.5 * np.log(2 / (1 + 2 ** -.5))))
print("Renyi inf: %.6f closed %.6f" % (I(-np.log(np.maximum(s2, 1 - s2))) / (2 * np.pi), (np.pi * np.log(2) - 2 * 0.915965594177219) / (2 * np.pi)))
for th in (0.7, 2.0, np.pi):
    print("counting theta %.2f: %.6f closed %.6f" % (th, I(-.5 * np.log(1 - 4 * np.sin(th / 2) ** 2 * s2 * (1 - s2))) / (2 * np.pi), -.5 * np.log(np.cos(th / 4))))
