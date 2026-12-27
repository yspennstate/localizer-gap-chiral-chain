"""Further data for the figures: pivots along one chain, the limit law, the Griffiths exponent.

usage: numerics2.py [part ...]   parts: pivot limit exponent check
"""
import math
import random
import sys

from gap import survival
from numerics import S2, below, chain, write


def mu_of(m):
    lo, hi = 1e-9, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.log(math.sinh(2 * mid) / (2 * mid)) - mid * m < 0:
            lo = mid
        else:
            hi = mid
    return lo


def part_exponent():
    write("exponent", ["m", "alpha"], [(0.0, 1.0)] + [(m, 1 / (1 + 2 * mu_of(m)))
                                                      for m in [0.02 * k for k in range(1, 90)]])


def part_limit():
    rows = []
    for i in range(1, 121):
        x = 0.0125 * i
        d = 1e-5
        rows.append((x, survival(x), (survival(x - d) - survival(x + d)) / (2 * d)))
    write("limit", ["x", "S", "f"], [(0.0, 1.0, (survival(0.00001) - survival(0.00002)) / 0.00001)] + rows)


def pivots(a2, b2, kappa, rho, lam):
    """y_n, the pivot on A_n"""
    out, back = [], 0.0
    n = -rho
    for aa, bb in zip(a2, b2):
        y = kappa * n - lam - back
        y = y or -1e-300
        out.append(y)
        e = -kappa * n - lam - aa / y
        e = e or -1e-300
        back = bb / e
        n += 1
    return out


def part_pivot():
    """|y_n| against exp(-2V) along a chain whose potential falls across the window"""
    kappa = 1e-10
    h = math.log(1 / kappa)
    g = kappa * h * h / S2 * 0.15
    R = g / kappa
    rho = int(12 * h * h / S2)
    for seed in range(200):
        a2, b2, V = chain(seed, rho)
        y = pivots(a2, b2, kappa, rho, 0.0)
        half = (2 * rho + 1) - below(a2, b2, kappa, rho, 0.0)
        counts = below(a2, b2, kappa, rho, g) - below(a2, b2, kappa, rho, -g)
        if half == -1 and counts == 0:
            break
    else:
        raise SystemExit("no such chain")
    lo, hi = rho - 700, rho + 700
    rows = [((i - rho), math.log10(abs(y[i])), -2 * V[i] / math.log(10),
             math.log10(a2[i] / (kappa * max(abs(i - rho), 0.5))), 1 if y[i] > 0 else 0) for i in range(lo, hi, 2)]
    off = sorted(r[1] - r[2] for r in rows if r[4] == 0)[sum(r[4] == 0 for r in rows) // 2]
    write("pivot", ["n", "y", "v", "thr", "pos"], [(r[0], r[1], r[2] + off, r[3], r[4]) for r in rows])
    write("pivotpos", ["n", "y"], [(r[0], r[1]) for r in rows if r[4] == 1])
    write("pivotneg", ["n", "y"], [(r[0], r[1]) for r in rows if r[4] == 0])
    cells = [(i - rho) for i in range(2 * rho + 1) if a2[i] + kappa * (i - rho) * y[i] < 0]
    print(f"pivot: seed {seed} R={R:.0f} passages at cells {cells[:12]} (count {len(cells)}), offset {off:.3f}")


def part_check():
    """the two lemmas on random chains: whenever the hypotheses hold, the conclusion must hold"""
    rng = random.Random(7)
    tried = used_up = used_down = bad = 0
    for trial in range(20000):
        kappa = 10.0 ** -rng.uniform(8, 20)
        drift = rng.choice((-1, 1)) * rng.uniform(0.15, 0.6)
        h = math.log(1 / kappa)
        g = kappa * rng.uniform(20, 200)
        R = g / kappa
        eps = rng.uniform(0.2, 0.9)
        r = int((1 + eps) * R) + 1 + rng.randrange(0, 200)
        p = -r
        rho = r + 5
        theta = min(0.5, rng.uniform(0.5, 3) / h)
        a2, b2, V = chain(rng.randrange(10 ** 9), rho, drift)
        M2 = math.exp(2 * (1 + abs(drift) / 2))  # e^{2M}
        beta = kappa * (r + 1) + g
        iu = lambda n: n + rho
        ok = True
        if drift < 0:  # ln a - ln b has mean -drift > 0: V rises
            tried += 1
            U = beta + M2 / (eps * g)
            for n in range(p, r + 1):
                if n > p:
                    U = math.exp(theta - 2 * (V[iu(n)] - V[iu(n - 1)])) * U + (beta if n < R else 0.0)
                if n >= -R - 1 and beta * U > theta / (2 * M2):
                    ok = False
                    break
            if ok and U <= eps * g / (4 * M2 * M2):
                used_up += 1
                half = (2 * rho + 1) - below(a2, b2, kappa, rho, 0.0)
                inside = below(a2, b2, kappa, rho, g * 0.999999) - below(a2, b2, kappa, rho, -g * 0.999999)
                bad += not (half == 0 and inside == 0)
        else:
            tried += 1
            W = 1 / (eps * g)
            Wp = 0.0
            for n in range(p, r + 1):
                if n > p:
                    f = math.exp(theta + 2 * (V[iu(n)] - V[iu(n - 1)]))
                    W = f * W + (beta * M2 * math.exp(theta) if n < R + 1 else 0.0)
                    Wp = f * Wp + 2 * beta * M2 * math.exp(theta)
                if n >= -R - 1 and (beta * W > theta / 2 or beta * Wp > theta / 2):
                    ok = False
                    break
            if ok and W < eps * g / M2 and beta ** 2 <= 1 / (2 * M2):
                used_down += 1
                half = (2 * rho + 1) - below(a2, b2, kappa, rho, 0.0)
                inside = below(a2, b2, kappa, rho, g * 0.999999) - below(a2, b2, kappa, rho, -g * 0.999999)
                bad += not (half == -1 and inside == 0)
        if used_up + used_down >= 600:
            break
    print(f"check: {tried} chains tried, hypotheses of the rising lemma held in {used_up}, of the falling lemma "
          f"in {used_down}; conclusions violated in {bad}")


if __name__ == "__main__":
    for part in sys.argv[1:] or ["exponent", "limit", "pivot", "check"]:
        globals()["part_" + part]()
        sys.stdout.flush()
