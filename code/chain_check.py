"""One-pass test of the eigenvalue-count formula of lem:chain at several kappa."""
import math, random, sys, time

W = 0.5
S2 = (2 * W) ** 2 / 12 * 2


def run(seed, kappa, half_cells):
    h = math.log(1 / kappa)
    scale = h * h / S2
    rho = int(half_cells * scale)
    u0 = 0.3 + 2.0 * random.Random(seed * 7919).random()
    R = u0 * scale
    H = math.log(1 / (kappa * R))
    nus = (R + 0.3, -R - 0.3, 0.4)
    lams = [kappa * nu for nu in nus]
    ys = [-kappa * rho - lam for lam in lams]
    tot = [0, 0, 0]
    # online detectors of alternating extrema: [depth, mode, hi, hin, lo, lon, out]
    det = [[H * f, 0, 0.0, -rho, 0.0, -rho, []] for f in (1.0, 0.9, 1.1)]
    rand = random.Random(seed).random
    exp = math.exp
    v = 0.0
    for n in range(-rho, rho + 1):
        for d in det:
            depth, mode = d[0], d[1]
            if mode >= 0 and v > d[2]:
                d[2], d[3] = v, n
            if mode <= 0 and v < d[4]:
                d[4], d[5] = v, n
            if mode >= 0 and d[2] - v >= depth:
                d[6].append((d[3], 1)); d[1] = -1; d[4], d[5] = v, n
            elif mode <= 0 and v - d[4] >= depth:
                d[6].append((d[5], -1)); d[1] = 1; d[2], d[3] = v, n
        la = rand() - 0.5
        lb = rand() - 0.5
        v += la - lb
        a2 = exp(2 * la)
        b2 = exp(2 * lb)
        kn = kappa * n
        for i in range(3):
            y = ys[i]
            den = a2 + (kn + lams[i]) * y
            if den < 0:
                tot[i] += -1 if y > 0 else 1
            ys[i] = kn + kappa - lams[i] + b2 * y / den
    ex = det[0][6]
    pairs = [(ex[i][0], ex[i + 1][0]) for i in range(len(ex) - 1) if ex[i][1] == 1]
    pred = [sum((1 if w + nu > 0 else -1) - (1 if x - nu > 0 else -1) for x, w in pairs) / 2 for nu in nus]
    near = lambda lst: [p for p in lst if abs(p[0]) <= R + scale]
    robust = near(det[0][6]) == near(det[1][6]) == near(det[2][6]) and all(abs(abs(p) - R) > 0.02 * scale for p, _ in ex)
    window = (tot[0] - tot[1], pred[0] - pred[1])
    return tot == pred, window, robust


budget = float(sys.argv[1])
start = time.time()
for kappa in (1e-8, 1e-16, 1e-32, 1e-64):
    t0 = time.time()
    seed = exact = same = one = rob = robok = 0
    while seed < 200 and time.time() - t0 < budget:
        seed += 1
        ok, (got, pred), robust = run(seed, kappa, 9)
        exact += ok
        same += got == pred
        one += abs(got - pred) <= 1
        rob += robust
        robok += robust and ok
    print(f"kappa={kappa:g}: {seed} chains; formula exact at 3 lambdas {exact} ({exact/seed:.2f}); window count equal {same/seed:.2f}, within one {one/seed:.2f}; stable-depth chains {robok}/{rob}", flush=True)
print(f"{time.time()-start:.0f} s")
