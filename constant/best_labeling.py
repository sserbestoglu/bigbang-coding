"""Exhaustive search over binary labelings: distribution of lambda(0) (and lambda(L)) over all labelings."""
import itertools, math, numpy as np, sys
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # walks.py from the repo root
from walks import LabelledRow
from lam import lam_all
class Row(LabelledRow):
    def __init__(self, lab, m=2):
        self.lab = list(lab); self.L = len(lab); self.f = [self.lab.count(a) for a in range(m)]
        self.pos = [[c for c, x in enumerate(lab) if x == a] for a in range(m)]
        self.sequential = False
for f0, f1 in [(14, 2), (7, 3), (21, 3)]:
    L = f0 + f1; p = [f0 / L, f1 / L]; vals = []
    for ones in itertools.combinations(range(L), f1):
        lab = [0] * L
        for c in ones: lab[c] = 1
        G = lam_all(Row(lab), p, L << 12)
        vals.append((G["0"][0], G["0"][L] - math.log2(L), "".join(map(str, lab))))
    vals.sort()
    v = np.array([x[0] for x in vals])
    print(f"f=({f0},{f1}) L={L}: {len(vals)} labelings; lambda(0) min {v.min():.4f} median {np.median(v):.4f} max {v.max():.4f}")
    print("   best:", vals[0], " worst:", vals[-1])
    seq = [x for x in vals if x[2] == "0" * f0 + "1" * f1][0]; print("   sequential:", seq)
    w = np.array([x[1] for x in vals]); print(f"   lambda(L)-log2L: min {w.min():.4f} max {w.max():.4f}", flush=True)
