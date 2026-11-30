"""lambda(0) and lambda(L) as functions of L for p = (7/8, 1/8) and p=(0.7,0.3): random labelings (3 seeds) vs sequential."""
import math, numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # walks.py from the repo root
from walks import LabelledRow
from lam import lam_all
for (a, b) in [(7, 1), (7, 3)]:
    print(f"p = ({a},{b})/{a+b}")
    for e in range(0, 11, 2):
        base = a + b; mult = 2 ** e if base == 8 else max(1, round(2 ** e * 8 / 10))
        f = [a * mult, b * mult]; L = sum(f); p = [a / base, b / base]
        res = []
        for kind, seed in [("random", 1), ("random", 2), ("random", 3), ("sequential", 1)]:
            G = lam_all(LabelledRow(f, kind, seed), p, L << 10)
            res.append(f"{kind[:3]}{seed}: l(0)={G['0'][0]:.4f} [{G['+'][0]-G['-'][0]:.0e}] l(L)-log2L={G['0'][L]-math.log2(L):+.4f}")
        print(f" L={L:6d} " + " | ".join(res), flush=True)
