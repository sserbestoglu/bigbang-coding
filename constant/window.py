"""Non-asymptotic window (Proposition 6): for every n,
  n h + G-(s0) - 1 - log2(M/qmin) P(tau_M>n) <= E l(s_n) <= n h + G+(s0) + Ymax E(tau_M-n)^+ .
Forward DP for the law of s_k on {s < M} gives P(tau_M > k) exactly."""
import numpy as np, math
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # walks.py from the repo root
from walks import LabelledRow
from lam import lam_all
def survival(row, p, s0, M, kmax):
    L = row.L; f = row.f; m = len(f); pos = [np.array(row.pos[a]) for a in range(m)]
    s = np.arange(M); succ = [L * (s // f[a]) + pos[a][s % f[a]] for a in range(m)]
    w = np.zeros(M); w[s0] = 1.0; out = [1.0]
    for k in range(kmax):
        nw = np.zeros(M)
        for a in range(m):
            c = succ[a]; ok = c < M
            np.add.at(nw, c[ok], p[a] * w[ok])
        w = nw; out.append(w.sum())
    return np.array(out)
for name, f, kind, s0 in [("bin 1/8", [3584, 512], "random", 0), ("bin 1/8", [3584, 512], "sequential", 4096),
                          ("bin 0.3", [700, 300], "random", 0), ("4ary", [2048, 1024, 614, 410], "random", 0)]:
    L = sum(f); p = np.array(f) / L; row = LabelledRow(f, kind, 1); M = 64 * L
    G = lam_all(row, p, M); Y = -np.log2(p)
    S = survival(row, p, s0, M, 600)
    tail = np.cumsum(S[::-1])[::-1]  # sum_{k>=n} P(tau>k)
    print(f"{name} {kind} s0={s0} M=64L: G-={G['-'][s0]:.4f} G+={G['+'][s0]:.4f}")
    for n in [16, 32, 64, 128, 256]:
        lo = G['-'][s0] - 1 - math.log2(M / p.min()) * S[n]; hi = G['+'][s0] + Y.max() * tail[n]
        print(f"   n={n}: P(tau>n)={S[n]:.2e}  window for E l - nh: [{lo:.3f}, {hi:.3f}]")
