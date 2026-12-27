"""Data for the figures of the paper on the localizer gap of a disordered chiral chain.

Cells n = -rho..rho, ln a_n = U_n - m/2, ln b_n = U'_n + m/2 with U, U' uniform on [-1, 1].
The localizer has diagonal kappa (n - x0) on A_n and -kappa (n - x0) on B_n.

usage: numerics.py [part ...]   parts: sample scatter law match grif
Writes figs/<name>.dat and prints a summary of every part.
"""
import math
import os
import random
import sys

from gap import extrema, survival  # also lowers the process priority

S2 = 2.0 / 3.0  # variance of ln a - ln b
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs")


def chain(seed, rho, m=0.0):
    rng = random.Random(seed)
    a2, b2, V, v = [], [], [], 0.0
    for _ in range(2 * rho + 1):
        la = rng.uniform(-1, 1) - m / 2
        lb = rng.uniform(-1, 1) + m / 2
        a2.append(math.exp(2 * la))
        b2.append(math.exp(2 * lb))
        V.append(v)
        v += la - lb
    v0 = V[rho]
    return a2, b2, [w - v0 for w in V]


def below(a2, b2, kappa, rho, lam, x0=0):
    """number of eigenvalues below lam, position measured from cell x0"""
    neg, back = 0, 0.0
    n = -rho - x0
    for aa, bb in zip(a2, b2):
        x = kappa * n
        d = x - lam - back
        if d == 0.0:
            d = -1e-300
        if d < 0.0:
            neg += 1
        e = -x - lam - aa / d
        if e == 0.0:
            e = -1e-300
        if e < 0.0:
            neg += 1
        back = bb / e
        n += 1
    return neg


def gap(a2, b2, kappa, rho, x0=0, its=30, top=1.0):
    lo, hi = math.log(kappa * 1e-3), math.log(top)
    for _ in range(its):
        mid = 0.5 * (lo + hi)
        g = math.exp(mid)
        if below(a2, b2, kappa, rho, g, x0) > below(a2, b2, kappa, rho, -g, x0):
            hi = mid
        else:
            lo = mid
    return math.exp(0.5 * (lo + hi))


def eigenvalues(a2, b2, kappa, rho, E, its=45):
    """the eigenvalues of the localizer in [-E, E), increasing"""
    first, last = below(a2, b2, kappa, rho, -E), below(a2, b2, kappa, rho, E)
    out = []
    for k in range(first, last):
        lo, hi = -E, E
        for _ in range(its):
            mid = 0.5 * (lo + hi)
            if below(a2, b2, kappa, rho, mid) > k:
                hi = mid
            else:
                lo = mid
        out.append(0.5 * (lo + hi))
    return out


def eigenvector(a2, b2, kappa, rho, lam):
    """twisted factorisation of the tridiagonal matrix L - lam"""
    diag, off = [], []
    for i, (aa, bb) in enumerate(zip(a2, b2)):
        x = kappa * (i - rho)
        diag += [x - lam, -x - lam]
        off += [math.sqrt(aa), math.sqrt(bb)]
    off.pop()
    N = len(diag)
    fwd, bwd = [0.0] * N, [0.0] * N
    fwd[0] = diag[0] or 1e-300
    for i in range(1, N):
        fwd[i] = (diag[i] - off[i - 1] ** 2 / fwd[i - 1]) or 1e-300
    bwd[-1] = diag[-1] or 1e-300
    for i in range(N - 2, -1, -1):
        bwd[i] = (diag[i] - off[i] ** 2 / bwd[i + 1]) or 1e-300
    k = min(range(N), key=lambda i: abs(fwd[i] + bwd[i] - diag[i]))
    logz = [0.0] * N
    for i in range(k - 1, -1, -1):
        logz[i] = logz[i + 1] + math.log(abs(off[i] / fwd[i]))
    for i in range(k + 1, N):
        logz[i] = logz[i - 1] + math.log(abs(off[i - 1] / bwd[i]))
    return logz


def write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".dat"), "w", newline="\n") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join(f"{v:.8g}" for v in r) + "\n")


def part_sample():
    """one chain: V, its h-extrema, the local half-signature and gap along the chain,
    and the eigenvector of the smallest eigenvalue"""
    kappa, seed = 1e-10, 12
    h0 = math.log(1 / kappa)
    g = kappa * h0 ** 2 / S2
    h = math.log(1 / g)
    unit = h ** 2 / S2
    rho = int(9 * unit)
    a2, b2, V = chain(seed, rho)
    step = max(1, (2 * rho + 1) // 900)
    span = 3.0
    write("path", ["u", "v"], [((i - rho) / unit, V[i] / h) for i in range(0, 2 * rho + 1, step)
                                if abs(i - rho) <= span * unit])
    ext = extrema(V, rho, h)
    for kind, name in ((1, "maxima"), (-1, "minima")):
        write(name, ["u", "v"], [(p / unit, V[p + rho] / h) for p, k in ext if k == kind and abs(p) <= span * unit])
    rows = []
    for j in range(241):
        u = -span + 2 * span * j / 240
        x0 = int(round(u * unit))
        half = (2 * rho + 1) - below(a2, b2, kappa, rho, 0.0, x0)
        gx = gap(a2, b2, kappa, rho, x0, its=24, top=0.5)
        near = min(abs(x0 - p) for p, _k in ext)
        rows.append((u, half, gx * S2 / (kappa * math.log(1 / gx) ** 2), near / unit))
    write("marker", ["u", "half", "gap", "near"], rows)
    lam = min(eigenvalues(a2, b2, kappa, rho, 4 * g), key=abs)
    logz = eigenvector(a2, b2, kappa, rho, lam)
    top = max(logz)
    cell = [max(logz[2 * i], logz[2 * i + 1]) - top for i in range(2 * rho + 1)]
    write("mode", ["u", "w"], [((i - rho) / unit, max(2 * cell[i] / math.log(10), -40.0))
                                for i in range(0, 2 * rho + 1, step) if abs(i - rho) <= span * unit])
    print(f"sample: kappa={kappa:g} h={h:.2f} unit={unit:.0f} rho={rho} lambda={lam:.4e} "
          f"lambda/kappa={lam / kappa:.1f} extrema in |u|<3: {sum(abs(p) <= span * unit for p, _ in ext)}")


def part_scatter():
    """eigenvalues against the positions of the extrema"""
    kappa = 1e-16
    h0 = math.log(1 / kappa)
    E = 2.0 * kappa * h0 ** 2 / S2
    h = math.log(1 / E)
    unit = h ** 2 / S2
    rho = int(9 * unit) + int(2 * E / kappa)
    rows, same, total = [], 0, 0
    for s in range(40):
        a2, b2, V = chain(1000 + s, rho)
        eig = eigenvalues(a2, b2, kappa, rho, E)
        pred = sorted((p if k > 0 else -p) for p, k in extrema(V, rho, h) if abs(p) <= E / kappa)
        total += 1
        if len(pred) == len(eig):
            same += 1
            rows += [(x / unit, e / kappa / unit) for x, e in zip(pred, eig)]
    write("scatter", ["x", "e"], rows)
    worst = max(abs(x - e) for x, e in rows)
    typical = sorted(abs(x - e) for x, e in rows)[len(rows) // 2]
    print(f"scatter: kappa={kappa:g} E/kappa={E / kappa:.0f} samples {total}, counts agree in {same}, "
          f"points {len(rows)}, median |x-e| {typical:.2e}, largest {worst:.2e} (units h^2/sigma^2)")


def part_law():
    """distribution of the rescaled gap at three values of kappa"""
    grid = [0.02 * i for i in range(0, 76)]
    cols, info = [], []
    for kappa, samples in ((1e-6, 1200), (1e-12, 800), (1e-24, 400)):
        h0 = math.log(1 / kappa)
        rho = int(10 * h0 ** 2 / S2)
        X, Y = [], []
        for s in range(samples):
            a2, b2, V = chain(5000 + s, rho)
            gk = gap(a2, b2, kappa, rho, its=26, top=0.5)
            X.append(gk * S2 / (kappa * math.log(1 / gk) ** 2))
            Y.append(gk)
        X.sort()
        cols.append([sum(x > t for x in X) / samples for t in grid])
        info.append((math.log10(kappa), X[samples // 2], sum(X) / samples, samples))
        print(f"law: kappa={kappa:g} rho={rho} samples {samples} mean {sum(X) / samples:.4f} "
              f"median {X[samples // 2]:.4f}", flush=True)
    write("law", ["x", "S", "k6", "k12", "k24"],
          [(t, survival(t) if t > 0 else 1.0, cols[0][i], cols[1][i], cols[2][i]) for i, t in enumerate(grid)])
    write("medians", ["lk", "median", "mean", "samples"], info)


def part_match():
    """how often the number of eigenvalues in [-g, g) equals the number of extrema"""
    rows = []
    for kappa, samples in ((1e-6, 400), (1e-10, 400), (1e-16, 300), (1e-24, 200), (1e-32, 150)):
        h0 = math.log(1 / kappa)
        level = kappa * (0.75 * h0) ** 2 / S2
        h = math.log(1 / level)
        window = level / kappa
        rho = int(window + 8 * h * h / S2)
        exact = near = 0
        for s in range(samples):
            a2, b2, V = chain(9000 + s, rho)
            eig = below(a2, b2, kappa, rho, level) - below(a2, b2, kappa, rho, -level)
            ext = sum(1 for p, _k in extrema(V, rho, h) if abs(p) <= window)
            exact += eig == ext
            near += abs(eig - ext) <= 1
        rows.append((math.log10(kappa), h, exact / samples, near / samples, samples))
        print(f"match: kappa={kappa:g} h={h:.2f} exact {exact}/{samples} within one {near}/{samples}", flush=True)
    write("match", ["lk", "h", "exact", "near", "samples"], rows)


def part_grif():
    """median gap away from the transition"""
    for m, name, samples in ((0.3, "grif3", 80), (0.6, "grif6", 80)):
        lo, hi = 1e-6, 50.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if math.log(math.sinh(2 * mid) / (2 * mid)) - mid * m < 0:
                lo = mid
            else:
                hi = mid
        alpha = 1 / (1 + 2 * lo)
        rows = []
        for e in (3, 3.5, 4, 4.5, 5, 5.5, 6):
            kappa = 10.0 ** -e
            rho = int(5 * kappa ** (alpha - 1)) + 200
            if rho > 60000:
                break
            gs = []
            for s in range(samples):
                a2, b2, _V = chain(20000 + s, rho, m)
                gs.append(gap(a2, b2, kappa, rho, its=18, top=2.7))
            gs.sort()
            rows.append((-e, math.log10(gs[samples // 2]), math.log10(gs[samples // 4]),
                         math.log10(gs[3 * samples // 4])))
            print(f"grif: m={m} mu={lo:.4f} alpha={alpha:.4f} kappa={kappa:.1e} rho={rho} "
                  f"median {gs[samples // 2]:.4e}", flush=True)
            write(name, ["lk", "med", "q1", "q3"], rows)
        xs = [r[0] for r in rows]
        ys = [r[1] for r in rows]
        xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
        print(f"grif: m={m} fitted slope {slope:.4f} predicted {alpha:.4f} intercept {ym - slope * xm:.4f} "
              f"reference intercept {ym - alpha * xm:.4f}", flush=True)


if __name__ == "__main__":
    for part in sys.argv[1:] or ["sample", "scatter", "match", "grif", "law"]:
        globals()["part_" + part]()
        sys.stdout.flush()
