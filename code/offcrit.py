"""Localizer gap away from criticality: does ln(gap) fall like ln(kappa)/(1+2 mu)?

ln a = U - m/2, ln b = U' + m/2, U and U' uniform on [-1, 1].  mu is the positive
root of E (a/b)^(2 mu) = 1, that is log(sinh(2 mu)/(2 mu)) = mu m.

usage: offcrit.py m seed
"""
import math
import random
import sys

from gap import count


def root_mu(m):
    lo, hi = 1e-6, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.log(math.sinh(2 * mid) / (2 * mid)) - mid * m < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    m, seed = float(sys.argv[1]), int(sys.argv[2])
    mu = root_mu(m)
    alpha = 1 / (1 + 2 * mu)
    print(f"m={m} mu={mu:.4f} predicted exponent {alpha:.4f}", flush=True)
    rng = random.Random(seed)
    prev = None
    for kappa, samples in ((1e-3, 60), (1e-4, 60), (1e-5, 60), (1e-6, 40)):
        R = int(6 * kappa ** (alpha - 1)) + 200
        gaps, minus = [], 0
        for _ in range(samples):
            a2, b2 = [], []
            for _i in range(2 * R + 1):
                a2.append(math.exp(2 * rng.uniform(-1, 1) - m))
                b2.append(math.exp(2 * rng.uniform(-1, 1) + m))
            lo, hi = math.log(kappa * 1e-3), 1.0
            for _it in range(18):
                mid = 0.5 * (lo + hi)
                g = math.exp(mid)
                if count(a2, b2, kappa, R, g) > count(a2, b2, kappa, R, -g):
                    hi = mid
                else:
                    lo = mid
            gaps.append(math.exp(0.5 * (lo + hi)))
            minus += (2 * R + 1) - count(a2, b2, kappa, R, 0.0) == -1
        gaps.sort()
        med = gaps[samples // 2]
        slope = ""
        if prev:
            slope = f" local exponent {math.log(med / prev[1]) / math.log(kappa / prev[0]):.3f}"
        prev = (kappa, med)
        print(f"kappa={kappa:.0e} R={R} samples={samples} median gap {med:.4e} "
              f"quartiles {gaps[samples // 4]:.3e} {gaps[3 * samples // 4]:.3e} "
              f"half-signature -1 in {minus / samples:.2f}{slope}", flush=True)


if __name__ == "__main__":
    main()
