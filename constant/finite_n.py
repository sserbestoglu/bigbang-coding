"""Finite-n check of  E l(s_n) = nH + lambda(s0) - 1/2 + r_n  (matched static model, i.i.d. source).
Monte Carlo only over the early phase (until s >= M = L*2^20); the late phase is averaged exactly through
the Fourier series of the sawtooth:  R_m(b) := E{b + I_m} = 1/2 - sum_{k!=0} phi(2 pi k)^m e^{2 pi i k b}/(2 pi i k).
Control variate log2 s_tau - tau H (mean lambda by Wald) removes the O(1) variance, so the estimate of
r_n has tiny error.  Also prints E l - L*_n with exact L*_n."""
import numpy as np, math, sys
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # walks.py from the repo root
from walks import LabelledRow
from lam import lam_all
from lstar import lstar_binary, lstar_types, entropy_var, lstar_const

def simulate(row, p, s0, M, N, rng, ns):
    nmax = max(ns)
    L = row.L; m = len(row.f); f = np.array(row.f)
    pos = [np.array(row.pos[a], dtype=np.int64) for a in range(m)]
    Y = -np.log2(f / L)
    s = np.full(N, s0, dtype=np.int64); I = np.zeros(N); tau = np.full(N, -1)
    hist = {}  # s_k for k <= nmax, only needed where tau > k
    k = 0; alive = np.ones(N, bool)
    snap = {}
    while alive.any():
        k += 1
        a = rng.choice(m, size=N, p=p)
        for b in range(m):
            sel = alive & (a == b)
            sb = s[sel]
            s[sel] = L * (sb // f[b]) + pos[b][sb % f[b]]
            I[sel] += Y[b]
        if k in ns: snap[k] = s.copy()
        hit = alive & (s >= M); tau[hit] = k; alive &= ~hit
    for n in ns:
        if n not in snap: snap[n] = s.copy()
    return s, I, tau, snap

def R_minus_half(m, b, phis, ks):
    # returns E{b+I_m} - 1/2 for arrays m (int), b (float)
    out = np.zeros(len(b))
    for k, ph in zip(ks, phis):
        out -= 2 * np.real(ph ** m * np.exp(2j * np.pi * k * b) / (2j * np.pi * k))
    return out

def run(name, f, kind, s0, ns, N=100000, seed=7, K=2000):
    L = sum(f); p = np.array(f) / L; H, V = entropy_var(list(p))
    row = LabelledRow(f, kind, 1)
    M = L << 20
    G = lam_all(row, p, L << 14); lam = G["0"][s0]; lam_lo, lam_hi = G["-"][s0], G["+"][s0]
    Y = -np.log2(p); ks = np.arange(1, K + 1)
    phis = [np.sum(p * np.exp(2j * np.pi * k * Y)) for k in ks]
    rng = np.random.default_rng(seed)
    s, I, tau, snap = simulate(row, p, s0, M, N, rng, ns)
    X = np.log2(s.astype(float)) - tau * H          # control variate, mean = lambda (up to M-bracket)
    print(f"\n{name} {kind} s0={s0}: lambda in [{lam_lo:.5f},{lam_hi:.5f}], E tau(M=L2^20)={tau.mean():.1f}")
    print(" n | E l - nH (est) | lambda-1/2 | r_n (+-2se) | L*-nH+.5log2n | E l - L* - .5log2 n | asymptote K")
    d = None if len(f) > 2 else math.log2(max(f) / min(f))
    Kconst = 0.5 * math.log2(2 * math.pi * math.e * V) - (lstar_const(list(p), d) + 0.5 * math.log2(2*math.pi*math.e*V) + 0.5) + lam
    for n in ns:
        D = np.empty(N); early = tau <= n
        m = n - tau[early]; b = np.log2(s[early].astype(float))
        D[early] = -0.5 - R_minus_half(m, b, phis, ks)
        late = ~early
        sn = snap[n][late]
        ln = np.array([int(x + 1).bit_length() - 1 for x in sn], float)
        D[late] = ln - n * H - X[late]
        r = D.mean() + 0.5; se = D.std() / math.sqrt(N)
        El = n * H + lam + D.mean()
        Ls = lstar_binary(f[0], f[1], n) if len(f) == 2 else (lstar_types(f, n) if n <= 128 else float('nan'))
        print(f" {n} | {El - n*H:.4f} | {lam - .5:.4f} | {r:+.4f} +- {2*se:.4f} | {Ls - n*H + .5*math.log2(n):.4f} | "
              f"{El - Ls - .5*math.log2(n):.4f} | {Kconst:.4f}", flush=True)

if __name__ == "__main__":
    ns = [16, 32, 64, 128, 256, 1024, 4096]
    run("bin 512/4096", [3584, 512], "random", 0, ns)
    run("bin 512/4096", [3584, 512], "sequential", 4096, ns)
    run("bin 300/1000", [700, 300], "random", 0, ns)
    run("4ary", [2048, 1024, 614, 410], "random", 0, [8, 16, 32, 64, 128, 1024])
