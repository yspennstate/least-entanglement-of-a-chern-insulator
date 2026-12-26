"""Table 1: the five quantities per unit length, times M, for the lattice model at mass -1 (M = 1/2) and for the lowest Landau level (M = 1/sqrt 2).
For the parity the integrand has a logarithm at the momentum where the level is 1/2; the midpoint rule with K points is short by ln(2)/K there, which is added.
Also writes the counting statistics of the Landau level, landau_fcs.json."""
import json
from math import erfc, log, pi, sqrt
import numpy as np
from fig_data import levels, qwz

G = 0.915965594177219
F = {"S": lambda l: -(l * np.log(l) + (1 - l) * np.log(1 - l)), "S2": lambda l: -np.log(l ** 2 + (1 - l) ** 2), "Sinf": lambda l: -np.log(np.maximum(l, 1 - l)),
     "Var": lambda l: l * (1 - l), "parity": lambda l: -np.log(np.maximum(abs(1 - 2 * l), 1e-300))}
BOUND = {"S": (log(4) - 1) / 4, "S2": .5 * log(2 / (1 + 2 ** -.5)), "Sinf": log(2) / 2 - G / pi, "Var": 1 / 32, "parity": log(2) / 4}
NAME = {"S": "entropy $S$", "S2": "R\\'enyi entropy $S_2$", "Sinf": "R\\'enyi entropy $S_\\infty$", "Var": "number variance", "parity": "$-\\ln|\\langle(-1)^Q\\rangle|$"}
CONST = {"S": "$\\frac14(\\ln4-1)$", "S2": "$\\frac12\\ln\\frac{2}{1+1/\\sqrt2}$", "Sinf": "$\\frac12\\ln2-G/\\pi$", "Var": "$\\frac1{32}$", "parity": "$\\frac14\\ln2$"}
K = 480
tot = dict.fromkeys(F, 0.0)
for k in 2 * pi * (np.arange(K) + .5) / K:
    w, _ = levels(qwz(-1.0), k, 48)
    for n in F:
        tot[n] += F[n](w).sum() / (2 * K)
tot["parity"] += log(2) / K
x = np.linspace(-7, 7, 140000) + 5e-5 / 2
lam = np.clip(np.array([0.5 * erfc(-t) for t in x]), 1e-16, 1 - 1e-16)
dx = x[1] - x[0]
rows = []
for n in ("S", "S2", "Sinf", "Var", "parity"):
    ll = F[n](lam).sum() * dx / (2 * pi)
    print("%-7s bound %.4f lattice %.4f times M %.4f ratio %.3f landau %.4f times M %.4f ratio %.3f" % (
        n, BOUND[n], tot[n], tot[n] / 2, tot[n] / 2 / BOUND[n], ll, ll / sqrt(2), ll / sqrt(2) / BOUND[n]))
    rows.append("%s & %s & $%.4f$ & $%.4f$ & $%.4f$\\\\" % (NAME[n], CONST[n], BOUND[n], tot[n] / 2, ll / sqrt(2)))
open("table.tex", "w", newline="").write("\n".join(rows) + "\n")
th = np.linspace(0, pi, 25)
json.dump([float((-.5 * np.log(np.maximum(1 - 4 * np.sin(t / 2) ** 2 * lam * (1 - lam), 1e-300))).sum() * dx / (2 * pi)) for t in th], open("landau_fcs.json", "w"))
