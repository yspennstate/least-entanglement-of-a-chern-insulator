"""TikZ files for the figures, from fig_data.json, hofstadter.json and landau_fcs.json. Writes figs/fig_*.tex."""
import json
import math
import os

os.makedirs("figs", exist_ok=True)
D = json.load(open("fig_data.json"))
HOF = json.load(open("hofstadter.json"))
LLF = json.load(open("landau_fcs.json"))
HC = json.load(open("higher_chern.json"))
CS = (math.log(4) - 1) / 4


class Plot:
    def __init__(s, x0, x1, y0, y1, w=9.0, h=5.0):
        s.b = (x0, x1, y0, y1, w, h)
        s.o = []

    def p(s, x, y):
        x0, x1, y0, y1, w, h = s.b
        return "(%.3f,%.3f)" % ((x - x0) / (x1 - x0) * w, (y - y0) / (y1 - y0) * h)

    def ticks(s, xs, ys, xl, yl, off=1.05):
        w, h = s.b[4:]
        for x, t in xs:
            s.o.append(r"\draw %s -- +(0,0.1); \node[below] at %s {%s};" % (s.p(x, s.b[2]), s.p(x, s.b[2]), t))
        for y, t in ys:
            s.o.append(r"\draw %s -- +(0.1,0); \node[left] at %s {%s};" % (s.p(s.b[0], y), s.p(s.b[0], y), t))
        s.o.append(r"\node[below] at (%.2f,-0.5) {%s};" % (w / 2, xl))
        s.o.append(r"\node[rotate=90] at (-%.2f,%.2f) {%s};" % (off, h / 2, yl))

    def line(s, pts, st="thick"):
        s.o.append(r"\begin{scope}\clip (0,0) rectangle (%.2f,%.2f);" % s.b[4:])
        s.o.append(r"\draw[%s] %s;" % (st, " -- ".join(s.p(*q) for q in pts)))
        s.o.append(r"\end{scope}")

    def marks(s, pts, m, fill="white"):
        for q in pts:
            if not (s.b[0] <= q[0] <= s.b[1] and s.b[2] <= q[1] <= s.b[3]):
                print("outside", m, q)
                continue
            s.o.append({"o": r"\draw[fill=%s] %s circle (0.075);", "s": r"\draw[fill=%s] %s ++(-0.07,-0.07) rectangle +(0.14,0.14);",
                        "t": r"\draw[fill=%s] %s ++(0,0.095) -- +(-0.09,-0.16) -- +(0.09,-0.16) -- cycle;"}[m] % (fill, s.p(*q)))

    def text(s, x, y, t, a="right"):
        s.o.append(r"\node[%s] at %s {%s};" % (a, s.p(x, y), t))

    def save(s, name):
        put(name, [r"\draw (0,0) rectangle (%.2f,%.2f);" % s.b[4:]] + s.o)


def put(name, lines):
    open("figs/fig_" + name + ".tex", "w", newline="").write("\n".join([r"\begin{tikzpicture}[font=\small]"] + lines + [r"\end{tikzpicture}"]) + "\n")


def num(xs, f="%g"):
    return [(x, "$" + f % x + "$") for x in xs]


PI4 = [(0, "$0$"), (math.pi / 4, "$\\pi/4$"), (math.pi / 2, "$\\pi/2$")]


def angle():
    o = [r"\fill[black!10] (0,0) rectangle (2.2,3.4);", r"\draw (-2.2,0) rectangle (2.2,3.4);", r"\draw[very thick] (0,0) -- (0,3.4);",
         r"\draw[->] (0.25,1.2) -- (0.25,2.2) node[midway,right] {$y$};", r"\draw[->] (0.6,0.45) -- (1.6,0.45) node[midway,above] {$x$};", r"\node at (1.2,2.85) {$E$};", r"\node at (-1.1,2.85) {$1-E$};",
         r"\node[below] at (0,0) {cut};"]
    o += [r"\begin{scope}[shift={(4.6,0)}]", r"\draw[->] (0,0) -- (3.7,0) node[below] {$\sqrt{1-\lambda}$};", r"\draw[->] (0,0) -- (0,3.6) node[left] {$\sqrt\lambda$};", r"\draw[thick] (3.1,0) arc (0:90:3.1);"]
    for d in (3, 7, 84, 87.5):
        o.append(r"\draw[fill=white] (%.1f:3.1) circle (0.075);" % d)
    o += [r"\draw[fill=black] (38:3.1) circle (0.09);", r"\draw (0,0) -- (38:3.1);", r"\draw (0.9,0) arc (0:38:0.9); \node at (19:1.15) {$a$};", r"\draw[->,thick] (43:3.35) arc (43:62:3.35);",
          r"\node[right] at (53:3.45) {speed at most $M$};", r"\end{scope}"]
    put("angle", o)


def flow():
    P = Plot(-math.pi, math.pi, 0, math.pi / 2, 10.0, 5.6)
    for m, mk in (("-1.0", "o"), ("-1.5", "t")):
        pts = [(k, math.asin(math.sqrt(v))) for i, (k, v) in enumerate(D["flow"][m]) if 0.01 < v < 0.99]
        up = [q for q in pts if abs(q[0]) < 0.12]
        ks = sorted({q[0] for q in pts})[::2]
        sg = 1 if sum(q[0] * (q[1] - math.pi / 4) for q in up) > 0 else -1
        P.marks([q for q in pts if q[0] in ks], mk)
        sl = {"-1.0": 0.5, "-1.5": 1.0}[m]
        P.line([(x, math.pi / 4 + sg * sl * x) for x in (-math.pi, math.pi)], "thick" if mk == "o" else "thick,dashed")
    P.ticks([(-math.pi, "$-\\pi$"), (0, "$0$"), (math.pi, "$\\pi$")], PI4, "momentum $k$ along the cut", "angle $a_j(k)$")
    P.save("flow")


def ramp():
    P = Plot(-0.4, 1.4, 0, 2.0, 9.0, 4.0)
    N = 200
    chi2 = lambda t: math.exp(-1 / (t * (1 - t)) / 4) if 0 < t < 1 else 0.0
    xs = [-0.4 + 1.8 * i / N for i in range(N + 1)]
    z = sum(chi2(x) for x in xs) * 1.8 / N
    c, cum = 0, []
    for x in xs:
        c += chi2(x) / z * 1.8 / N
        cum.append((x, c))
    P.line(cum)
    P.line([(x, chi2(x) / z) for x in xs], "thick,dashed")
    P.text(1.08, 1.12, "$\\varphi$", "right")
    P.text(0.72, 1.32, "$\\chi^2$", "right")
    P.ticks([(0, "$y_0$"), (1, "$y_0+L$")], num((0, 1)), "position $y$ along the cut", "", 0.6)
    P.save("ramp")


def squares():
    P = Plot(0, 17, 0, 25)
    P.line([(0, 0), (17, 17 * 8 * CS)])
    P.line([(0, 0), (17, 17 / 4)], "thick,dashed")
    P.marks([(l, S) for l, S, V in D["squares"]], "o")
    P.marks([(l, V) for l, S, V in D["squares"]], "t")
    P.ticks(num(range(0, 17, 4)), num((0, 5, 10, 15, 20, 25)), "side $L$ of the square", "entropy, variance")
    P.save("squares")


def pump():
    P = Plot(0, 2 * math.pi, 0, math.pi / 2, 9.0, 4.0)
    P.line([(0, 0), (math.pi, 0)], "very thick")
    P.line([(math.pi, 0), (2 * math.pi, math.pi / 2)])
    N = 400
    spd = lambda k: 1 / (1 + math.exp(-14 * (k - math.pi - 0.28))) * 1 / (1 + math.exp(14 * (k - 2 * math.pi + 0.28)))
    ks = [math.pi + math.pi * i / N for i in range(N + 1)]
    z = sum(spd(k) for k in ks) * math.pi / N / (math.pi / 2)
    c, pts = 0, []
    for k in ks:
        c += spd(k) / z * math.pi / N
        pts.append((k, min(c, math.pi / 2)))
    print("smooth pump speed", 1 / z)
    P.line(pts, "thick,dashed")
    P.text(0.35, 0.22, "rotation inside the cells", "right")
    P.text(1.7, 1.2, "rotation across the cut", "right")
    P.ticks([(0, "$0$"), (math.pi, "$\\pi$"), (2 * math.pi, "$2\\pi$")], PI4, "momentum $k$ along the cut", "angle $a$")
    P.save("pump")


def allm():
    P = Plot(0, 2.4, 0, 0.5, 10.0, 6.0)
    P.line([(0, 0), (2.4, 2.4 * CS)])
    P.marks([(1 / M, S) for m, S, V, M, g in D["scan"]], "o")
    P.marks([(1 / M, S) for m, S, V, M, g in D["beb"]], "t")
    P.marks([(1 / d["M"], d["S"]) for d in HOF], "s")
    P.marks([(1 / M, S) for W, S, M, g in D["disorder"] if W], "o", "black")
    P.marks([(math.sqrt(2), 0.2033)], "s", "black")
    P.ticks(num((0, 0.5, 1, 1.5, 2)), num((0, 0.1, 0.2, 0.3, 0.4, 0.5)), "$1/M$", "entropy per unit length")
    P.save("all")


def scan():
    P = Plot(-2, 0, 0, 0.55)
    s = sorted((m, S, M) for m, S, V, M, g in D["scan"])
    P.line([(-2, 0)] + [(m, CS / M) for m, S, M in s] + [(0, 0)])
    P.marks([(m, S) for m, S, M in s], "o")
    P.ticks(num((-2, -1.5, -1, -0.5, 0)), num((0, 0.1, 0.2, 0.3, 0.4, 0.5)), "mass $m$", "entropy per unit length")
    P.save("scan")


def dens():
    P = Plot(0, math.pi / 2, 0, 8.4, 9.0, 5.4)
    P.line([(0, 1), (math.pi / 2, 1)])
    for key, M, mk in (("-1.0", 0.5, "o"), ("-1.5", 1.0, "t"), ("LL", 2 ** -.5, "s")):
        v = D["dens"][key]
        P.marks([((i + .5) * math.pi / 36, x * 2 * math.pi * M) for i, x in enumerate(v) if 1 < i < 16], mk)
        print("dens", key, min(x * 2 * math.pi * M for x in v))
    P.ticks(PI4, num((0, 1, 2, 4, 6, 8)), "angle $a$", "density / bound", 0.8)
    P.save("dens")


def beb():
    P = Plot(0, 3.2, 0, 0.3)
    s = sorted((mu, S, M) for mu, S, V, M, g in D["beb"])
    P.line([(0, 0)] + [(mu, CS / M) for mu, S, M in s] + [(3.2, CS / (s[-1][2] * s[-1][0]) * 3.2)])
    P.marks([(mu, S) for mu, S, M in s], "t")
    P.ticks(num((0, 1, 2, 3)), num((0, 0.1, 0.2, 0.3)), "width $\\mu$", "entropy per unit length")
    P.save("beb")


def hof(key, name, c, top, yt, lab):
    P = Plot(2.5, 8.5, 0, top)
    P.line([(d["q"], c / d["M"]) for d in HOF])
    P.line([(d["q"], c * d["gap"] / 2) for d in HOF], "thick,dashed")
    P.marks([(d["q"], d[key]) for d in HOF], "s")
    P.ticks(num(range(3, 9)), num(yt), "$q$", lab, 1.15)
    P.save(name)


def disorder():
    P = Plot(-0.1, 3.1, 0, 0.45)
    P.line([(W, CS / M) for W, S, M, g in D["disorder"]])
    P.marks([(W, S) for W, S, M, g in D["disorder"]], "o", "black")
    P.ticks(num((0, 1, 2, 3)), num((0, 0.1, 0.2, 0.3, 0.4)), "strength $W$ of the disorder", "entropy per unit length")
    P.save("disorder")


def fcs():
    P = Plot(0, math.pi, 0, 0.3)
    P.line([(math.pi * i / 100, -.5 * math.log(math.cos(math.pi * i / 400))) for i in range(101)])
    P.marks([(math.pi * i / 24, v / 2) for i, v in enumerate(D["fcs"])], "o")
    P.marks([(math.pi * i / 24, v / math.sqrt(2)) for i, v in enumerate(LLF)], "s")
    P.ticks([(0, "$0$"), (math.pi / 2, "$\\pi/2$"), (math.pi, "$\\pi$")], num((0, 0.1, 0.2, 0.3)), "$\\theta$", "decay rate $\\times\\,M$")
    P.save("fcs")


def integrands():
    """The two functions of the angle a that the theorem integrates: the entropy s(sin^2 a) and the variance sin^2 a cos^2 a."""
    P = Plot(0, math.pi / 2, 0, 0.7, 9.0, 4.5)
    n = 200
    ent = lambda a: -(math.sin(a) ** 2 * math.log(math.sin(a) ** 2) + math.cos(a) ** 2 * math.log(math.cos(a) ** 2)) if 0 < a < math.pi / 2 else 0.0
    P.line([(math.pi / 2 * i / n, ent(math.pi / 2 * i / n)) for i in range(n + 1)], "thick")
    P.line([(math.pi / 2 * i / n, (math.sin(math.pi / 2 * i / n) * math.cos(math.pi / 2 * i / n)) ** 2) for i in range(n + 1)], "thick,dashed")
    P.ticks(PI4, num((0, 0.2, 0.4, 0.6)), "angle $a$", "integrand", 0.9)
    P.save("integrands")
    area = sum(ent(math.pi / 2 * (i + .5) / n) for i in range(n)) * math.pi / 2 / n
    print("integrands: area of s(sin^2 a) %.4f, exact %.4f" % (area, math.pi / 2 * (math.log(4) - 1)))


def occupation():
    """Occupation of the level that moves across the cut, against the momentum k, and its entropy: the extremal pump and the lowest Landau level."""
    s = lambda x: -(x * math.log(x) + (1 - x) * math.log(1 - x)) if 0 < x < 1 else 0.0
    P = Plot(0, 2 * math.pi, 0, 1.0, 9.0, 3.2)
    n = 400
    nu = lambda k: 0.0 if k < math.pi else math.sin((k - math.pi) / 2) ** 2
    P.line([(2 * math.pi * i / n, nu(2 * math.pi * i / n)) for i in range(n + 1)], "thick")
    P.line([(2 * math.pi * i / n, s(nu(2 * math.pi * i / n))) for i in range(n + 1)], "thick,dashed")
    P.ticks([(0, "$0$"), (math.pi, "$\\pi$"), (2 * math.pi, "$2\\pi$")], num((0, 0.5, 1)), "momentum $k$", "pump", 0.9)
    P.save("occ_pump")
    P = Plot(-3, 3, 0, 1.0, 9.0, 3.2)
    nl = lambda k: 0.5 * math.erfc(-k)
    P.line([(-3 + 6 * i / n, nl(-3 + 6 * i / n)) for i in range(n + 1)], "thick")
    P.line([(-3 + 6 * i / n, s(min(max(nl(-3 + 6 * i / n), 1e-300), 1 - 1e-16))) for i in range(n + 1)], "thick,dashed")
    P.ticks(num(range(-3, 4)), num((0, 0.5, 1)), "momentum $k$ (magnetic length $1$)", "Landau level", 0.9)
    P.save("occ_landau")


def higher_flow(p):
    P = Plot(-math.pi, math.pi, 0, math.pi / 2, 10.0, 5.6)
    pts = [(k, math.asin(math.sqrt(v))) for k, v in HC["flow"][str(p)] if 0.01 < v < 0.99]
    ks = sorted({q[0] for q in pts})[::2]
    P.marks([q for q in pts if q[0] in ks], "o")
    P.ticks([(-math.pi, "$-\\pi$"), (0, "$0$"), (math.pi, "$\\pi$")], PI4, "momentum $k$ along the cut", "angle $a_j(k)$")
    P.save("flow%d" % p)
    print("flow", p, len(pts), "points")


def higher_ratio(key, norm, top, name, ylab):
    """Entropy (or variance) per unit length times M, divided by the bound for |C| = 1, 2, 3, against the mass m."""
    P = Plot(0, 2, 0, top, 9.0, 5.0)
    P.line([(0, 1), (2, 1)], "thin")
    lo = {}
    for p, mk, st in ((1, "o", "thick"), (2, "t", "thick,dashed"), (3, "s", "thick,dotted")):
        r = HC["models"][str(p)]
        pts = [(m, r[key][i] * r["M"][i] / norm(abs(round(r["C"][i])))) for i, m in enumerate(HC["m"])]
        P.line(pts, st)
        P.marks(pts, mk)
        lo[p] = min(y for _, y in pts)
    P.ticks(num((0, 0.5, 1, 1.5, 2)), num(range(0, int(top) + 1, 2 if top > 8 else 1)), "mass $m$", ylab, 0.8)
    P.save(name)
    print(name, "smallest ratio", {p: round(v, 3) for p, v in lo.items()})


def higher_dens():
    P = Plot(0, math.pi / 2, 0, 10.0, 9.0, 5.4)
    P.line([(0, 1), (math.pi / 2, 1)])
    i0 = HC["m"].index(1.0)
    for p, mk in ((1, "o"), (2, "t"), (3, "s")):
        M = HC["models"][str(p)]["M"][i0]
        v = HC["dens"][str(p)]
        pts = [((i + .5) * math.pi / 36, x * 2 * math.pi * M / p) for i, x in enumerate(v) if 1 < i < 16]
        P.marks(pts, mk)
        print("higher dens", p, "smallest", round(min(y for _, y in pts), 3))
    P.ticks(PI4, num(range(0, 11, 2)), "angle $a$", "density / bound", 0.8)
    P.save("dens2")


if __name__ == "__main__":
    angle(); flow(); ramp(); squares(); pump(); allm(); scan(); dens(); beb(); disorder(); fcs()
    integrands(); occupation(); higher_flow(2); higher_flow(3)
    higher_ratio("S", lambda c: CS * c, 13, "ratio_s", "$M\\,S\\,/\\,(0.0966\\,|C|)$")
    higher_ratio("V", lambda c: c / 32, 12, "ratio_v", "$32\\,M\\,V\\,/\\,|C|$"); higher_dens()
    hof("S", "hof", CS, 0.3, (0, 0.1, 0.2, 0.3), "entropy per unit length")
    hof("V", "var", 1 / 32, 0.09, (0, 0.02, 0.04, 0.06, 0.08), "variance per unit length")
