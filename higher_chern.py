"""Models with |C| = 1, 2, 3: d = (Re z^p, Im z^p, m + cos kx + cos ky) with z = sin kx + i sin ky, for 0 < m < 2.
The Chern number, the entropy and the number variance per unit length of the cut, the largest speed M, the flow of the levels and the density of levels.
Uses the functions of fig_data.py. Writes higher_chern.json. Run: python higher_chern.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_data import levels, speed, gapof
from lattice import ent, SIG

PS = (1, 2, 3)
MS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
K = 160


def model(p, m):
    def d(kx, ky):
        z = (np.sin(kx) + 1j * np.sin(ky)) ** p
        return np.stack([z.real, z.imag, m + np.cos(kx) + np.cos(ky) + 0 * kx])
    return d


def chern(p, m, N=90):
    """Chern number of the lower band by the lattice formula of Fukui, Hatsugai and Suzuki (an integer on a fine enough grid)."""
    k = 2 * np.pi * np.arange(N) / N
    KX, KY = np.meshgrid(k, k, indexing="ij")
    H = np.einsum("a...,aij->...ij", model(p, m)(KX, KY), SIG)
    u = np.linalg.eigh(H)[1][..., :, 0]

    def link(a, b):
        z = (a.conj() * b).sum(-1)
        return z / abs(z)
    Ux, Uy = link(u, np.roll(u, -1, 0)), link(u, np.roll(u, -1, 1))
    return float(np.angle(Ux * np.roll(Uy, -1, 0) / (np.roll(Ux, -1, 1) * Uy)).sum() / (2 * np.pi))


def main():
    out = {"ps": list(PS), "m": MS, "models": {}}
    for p in PS:
        r = {"C": [], "S": [], "V": [], "M": [], "gap": []}
        for m in MS:
            S = V = 0.0
            for q in 2 * np.pi * (np.arange(K) + .5) / K:
                w, _ = levels(model(p, m), q)
                S += ent(w)
                V += (w * (1 - w)).sum()
            r["C"].append(chern(p, m))
            r["S"].append(S / (2 * K))
            r["V"].append(V / (2 * K))
            r["M"].append(float(max(speed(model(p, m), q) for q in np.linspace(-np.pi, np.pi, 401))))
            r["gap"].append(float(gapof(model(p, m), np.linspace(-np.pi, np.pi, 201))))
            print("p %d m %.1f  C %.3f  S/L %.5f  V/L %.5f  M %.4f  gap %.4f  S M/(c|C|) %.3f" % (
                p, m, r["C"][-1], r["S"][-1], r["V"][-1], r["M"][-1], r["gap"][-1],
                r["S"][-1] * r["M"][-1] / (((np.log(4) - 1) / 4) * abs(round(r["C"][-1])))), flush=True)
        out["models"][str(p)] = r
    out["flow"] = {}
    for p in (2, 3):
        pts = []
        for q in np.linspace(-np.pi, np.pi, 121):
            w, side = levels(model(p, 1.0), q, 48)
            pts += [(round(float(q), 4), round(float(v), 5)) for v, t in zip(w, side) if t and 1e-3 < v < 1 - 1e-3]
        out["flow"][str(p)] = pts
    qa = np.linspace(0, np.pi / 2, 19)
    out["dens"] = {}
    for p in PS:
        c, KD = np.zeros(18), 720
        for k in 2 * np.pi * (np.arange(KD) + .5) / KD:
            c += np.histogram(np.arcsin(np.sqrt(levels(model(p, 1.0), k, 48)[0])), qa)[0]
        out["dens"][str(p)] = (c / (2 * KD) / (qa[1] - qa[0])).tolist()
    json.dump(out, open("higher_chern.json", "w"))
    print("exit 0")


if __name__ == "__main__":
    main()
