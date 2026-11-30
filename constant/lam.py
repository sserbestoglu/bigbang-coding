"""Effective log-state lambda(s0) = E log2 Z_inf, Z_inf = lim s_n Q(x_n), for a static labelled row
with i.i.d. expansion symbols of law p (model q = f/L).  Rigorous bracket:
  G-(s0) <= lambda(s0) <= G+(s0),  G±(s) = E_s[log2(s_tau ± L) - I_tau],  tau = first time s_k >= M,
plus the midpoint estimate G0 (log2 s_tau).  All G are computed exactly (float64) for every s0 < M
by one backward sweep, since C(s,a) > s except for at most one self-loop symbol at s < L."""
import numpy as np, math

def tables(row):
    L = row.L; m = len(row.f)
    pos = [np.array(row.pos[a] if not row.sequential else
                    [row.start[a] + j for j in range(row.f[a])], dtype=np.int64) for a in range(m)]
    return L, pos

def C_vec(s, a, row, pos):
    f = row.f[a]
    return row.L * (s // f) + pos[a][s % f]

def lam_all(row, p, M):
    L, pos = tables(row); m = len(row.f)
    q = np.array(row.f) / L; Y = -np.log2(q); p = np.asarray(p, float)
    G = {k: np.zeros(M) for k in ("-", "0", "+")}
    off = {"-": -L, "0": 0, "+": L + 1}
    def outside(c, k):
        return np.log2(c + off[k])
    qmax = q.max()
    hi = M
    # vectorised blocks while successors of the whole block lie above it
    while True:
        lo = int(math.ceil(qmax * (hi + L))) + 1
        if lo >= hi or lo < 2 * L: break
        s = np.arange(lo, hi, dtype=np.int64)
        for k in G:
            acc = np.zeros(hi - lo)
            for a in range(m):
                c = C_vec(s, a, row, pos)
                inside = c < M
                v = np.empty(hi - lo)
                v[~inside] = outside(c[~inside], k)
                v[inside] = G[k][c[inside]]
                acc += p[a] * (v - Y[a])
            G[k][lo:hi] = acc
        hi = lo
    # scalar sweep for the remaining small states (self-loops possible only for s < L)
    for s in range(hi - 1, -1, -1):
        for k in G:
            num = 0.0; self_p = 0.0
            for a in range(m):
                c = int(C_vec(np.int64(s), a, row, pos))
                if c == s:
                    self_p += p[a]; num -= p[a] * Y[a]
                else:
                    v = G[k][c] if c < M else math.log2(c + off[k])
                    num += p[a] * (v - Y[a])
            G[k][s] = num / (1 - self_p)
    return G

def tau_moments(row, p, Mhit):
    """E tau for tau = first time s >= Mhit (exact, backward sweep)."""
    L, pos = tables(row); m = len(row.f); p = np.asarray(p, float)
    T = np.zeros(Mhit)
    for s in range(Mhit - 1, -1, -1):
        num = 1.0; sp = 0.0
        for a in range(m):
            c = int(C_vec(np.int64(s), a, row, pos))
            if c == s: sp += p[a]
            elif c < Mhit: num += p[a] * T[c]
        T[s] = num / (1 - sp)
    return T
