"""Distribution of the rescaled localizer gap at the transition, many chains at once.

usage: numerics3.py
ln a and ln b are uniform on [-1, 1] and independent, so sigma^2 = 2/3 and M = 1.
Writes figs/law.dat (empirical tails against the limit) and figs/medians.dat.
The chains are regenerated block by block from a fixed seed, so nothing large is kept in memory.
"""
import math

import numpy as np

from gap import survival  # also lowers the process priority
from numerics import S2, write

RUNS = ((1e-6, 4000, 61), (1e-12, 2000, 62), (1e-24, 800, 63))  # kappa, chains, seed


def negatives(seed, rho, chains, kappa, lam):
    """lam has shape (k, chains); number of eigenvalues of each localizer below each lam"""
    rng = np.random.default_rng(seed)
    neg = np.zeros(lam.shape, dtype=np.int64)
    back = np.zeros(lam.shape)
    n = -rho
    left = 2 * rho + 1
    while left:
        size = min(64, left)
        u = rng.uniform(-1.0, 1.0, (size, 2, chains))
        np.exp(2.0 * u, out=u)
        for aa, bb in u:
            x = kappa * n
            d = (x - lam) - back
            neg += d < 0.0
            e = (-x - lam) - aa / d
            neg += e < 0.0
            back = bb / e
            n += 1
        left -= size
    return neg


def run(kappa, chains, seed, its=13):
    h0 = math.log(1 / kappa)
    rho = int(10 * h0 ** 2 / S2)
    lo = np.full(chains, math.log(kappa * 1e-3))
    top = math.log(min(0.5, kappa * 1e6))
    hi = np.full(chains, top)
    for _ in range(its):
        mid = 0.5 * (lo + hi)
        g = np.exp(mid)
        neg = negatives(seed, rho, chains, kappa, np.stack([g, -g]))
        inside = neg[0] > neg[1]
        hi = np.where(inside, mid, hi)
        lo = np.where(inside, lo, mid)
    assert hi.max() < top, "a gap lies above the bracket"
    gap = np.exp(0.5 * (lo + hi))
    half = (2 * rho + 1) - negatives(seed, rho, chains, kappa, np.zeros((1, chains)))[0]
    X = gap * S2 / (kappa * np.log(1 / gap) ** 2)
    return rho, X, half


def main():
    grid = [0.02 * i for i in range(76)]
    cols, info = [], []
    for kappa, chains, seed in RUNS:
        rho, X, half = run(kappa, chains, seed)
        cols.append([float((X > t).mean()) for t in grid])
        odd = half == -1
        info.append((math.log10(kappa), float(np.median(X)), float(X.mean()), float(odd.mean()), chains))
        print(f"law: kappa={kappa:g} rho={rho} chains {chains} seed {seed} mean {X.mean():.4f} "
              f"median {np.median(X):.4f} s=-1 {odd.mean():.4f} s=0 {(half == 0).mean():.4f} "
              f"mean gap given s=-1 {X[odd].mean():.4f} given s=0 {X[half == 0].mean():.4f}", flush=True)
        write("law", ["x", "S"] + ["k%d" % i for i in range(len(cols))],
              [[t, survival(t) if t > 0 else 1.0] + [c[i] for c in cols] for i, t in enumerate(grid)])
        write("medians", ["lk", "median", "mean", "odd", "chains"], info)
    lo, hi = 0.0, 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if survival(mid) > 0.5 else (lo, mid)
    print(f"law: limit mean {5 / 12:.4f} median {lo:.4f}")


if __name__ == "__main__":
    main()
