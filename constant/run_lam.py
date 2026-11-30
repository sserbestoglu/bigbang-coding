import sys, math, numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # walks.py from the repo root
from walks import LabelledRow
from lam import lam_all
cfgs = [("bin 512/4096", [3584, 512]), ("bin 300/1000", [700, 300]), ("4ary", [2048, 1024, 614, 410])]
for name, f in cfgs:
    L = sum(f); p = [x / L for x in f]
    for kind in ("random", "sequential"):
        row = LabelledRow(f, kind, 1)
        for e in (12, 14, 16):
            M = L << e
            if M > 2**26: continue
            G = lam_all(row, p, M)
            out = []
            for s0 in (0, 1, L, 2 * L):
                out.append(f"s0={s0}: [{G['-'][s0]:.5f},{G['0'][s0]:.5f},{G['+'][s0]:.5f}]")
            print(name, kind, f"M=L*2^{e}", " ".join(out), flush=True)
