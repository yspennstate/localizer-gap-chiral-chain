"""Turn the output of offcrit.py into the data files of the figure of median gaps.

usage: grif_dat.py offcrit.out
Writes figs/grif3.dat (m = 0.3) and figs/grif6.dat (m = 0.6): log10 of kappa, of the median gap and of the quartiles.
"""
import math
import re
import sys

from numerics import write

rows, name = {}, None
for line in open(sys.argv[1]):
    head = re.match(r"m=([\d.]+) ", line)
    if head:
        name = "grif%d" % round(10 * float(head.group(1)))
        rows[name] = []
        continue
    got = re.match(r"kappa=(\S+) .*median gap (\S+) quartiles (\S+) (\S+) ", line)
    if got:
        kappa, med, q1, q3 = (float(v) for v in got.groups())
        rows[name].append((math.log10(kappa), math.log10(med), math.log10(q1), math.log10(q3)))

for name, data in rows.items():
    write(name, ["lk", "med", "q1", "q3"], data)
    xs, ys = [r[0] for r in data], [r[1] for r in data]
    xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
    print(f"{name}: slope {slope:.4f}, mean point ({xm:.2f}, {ym:.4f})")
