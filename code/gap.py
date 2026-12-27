"""Localizer gap of a disordered chiral chain by pivot (Sturm) counting.

Cells n = -R..R, hopping a_n inside cell n and b_n from cell n to n+1; the odd
localizer has diagonal +kappa*n on A sites and -kappa*n on B sites.
ln a = U - m/2, ln b = U' + m/2 with U, U' uniform on [-W, W].

usage: gap.py W m kappa samples R seed
"""
import ctypes
import math
import random
import sys

if sys.platform == "win32":
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)  # below normal


def count(a2, b2, kappa, R, lam):
    """number of eigenvalues below lam"""
    neg = 0
    back = 0.0
    x = -kappa * R
    n = -R
    for aa, bb in zip(a2, b2):
        x = kappa * n
        d = x - lam - back
        if d < 0.0:
            neg += 1
        elif d == 0.0:
            d = -1e-300
            neg += 1
        e = -x - lam - aa / d
        if e < 0.0:
            neg += 1
        elif e == 0.0:
            e = -1e-300
            neg += 1
        back = bb / e
        n += 1
    return neg


def extrema(V, R, h):
    """positions (cell index) of the h-extrema of V with their kind, +1 max, -1 min"""
    out = []
    direction, imax, imin = 0, 0, 0
    for i in range(1, len(V)):
        v = V[i]
        if v > V[imax]:
            imax = i
        if v < V[imin]:
            imin = i
        if direction >= 0 and V[imax] - v >= h:
            if direction != 0 or imax != 0:
                out.append((imax - R, 1))
            direction, imin = -1, i
        elif direction <= 0 and v - V[imin] >= h:
            if direction != 0 or imin != 0:
                out.append((imin - R, -1))
            direction, imax = 1, i
    return out


def survival(x):
    s = 0.0
    for k in range(400):
        o = 2 * k + 1
        s += (-1) ** k * math.exp(-o * o * math.pi ** 2 * x / 4) / o ** 3
    return 32 / math.pi ** 3 * s


def main():
    W, m, kappa = (float(v) for v in sys.argv[1:4])
    samples, R, seed = (int(v) for v in sys.argv[4:7])
    rng = random.Random(seed)
    sigma2 = 2 * W * W / 3
    M = 2 * R + 1
    gaps, xs, minus, other = [], [], 0, 0
    same, near_count, total_eig, total_ext = 0, 0, 0, 0
    for _ in range(samples):
        a2, b2, V, v = [], [], [], 0.0
        for _i in range(M):
            la = rng.uniform(-W, W) - m / 2
            lb = rng.uniform(-W, W) + m / 2
            a2.append(math.exp(2 * la))
            b2.append(math.exp(2 * lb))
            V.append(v)
            v += la - lb
        lo, hi = math.log(kappa * 1e-3), 0.0
        for _it in range(22):
            mid = 0.5 * (lo + hi)
            g = math.exp(mid)
            if count(a2, b2, kappa, R, g) > count(a2, b2, kappa, R, -g):
                hi = mid
            else:
                lo = mid
        gap = math.exp(0.5 * (lo + hi))
        gaps.append(gap)
        xs.append(sigma2 * gap / (kappa * math.log(1 / gap) ** 2))
        half = M - count(a2, b2, kappa, R, 0.0)
        minus += half == -1
        other += half not in (0, -1)
        # counting statement at a level well above the typical gap
        level = kappa * math.log(1 / kappa) ** 2 / sigma2
        eig = count(a2, b2, kappa, R, level) - count(a2, b2, kappa, R, -level)
        ext = sum(1 for pos, _k in extrema(V, R, math.log(1 / level)) if abs(pos) <= level / kappa)
        same += eig == ext
        near_count += abs(eig - ext) <= 1
        total_eig += eig
        total_ext += ext
    gaps.sort()
    n = len(gaps)
    print(f"W={W} m={m} kappa={kappa:.1e} samples={samples} R={R}")
    print(f"gap quartiles {gaps[n // 4]:.4e} {gaps[n // 2]:.4e} {gaps[3 * n // 4]:.4e}")
    if m == 0:
        print(f"mean of sigma^2 gap/(kappa ln^2 gap) {sum(xs) / n:.4f}  (limit law 5/12 = 0.4167)")
        for p in (0.05, 0.15, 0.3, 0.6, 1.0):
            print(f"  P(X > {p}) = {sum(x > p for x in xs) / n:.3f}   limit {survival(p):.3f}")
    print(f"half-signature -1 in {minus / n:.3f}, neither 0 nor -1 in {other}")
    print(f"eigenvalues in [-g,g) equal h-extrema in window: {same}/{n} exactly, {near_count}/{n} within one; "
          f"totals {total_eig} and {total_ext}")


if __name__ == "__main__":
    main()
