"""Markov sources (Section "Markov sources", Markov table and figure): exact L_n^* and Monte Carlo walk lengths.

For each chain: exact H(X^n), D(P||Q), L_n^* (sorting probabilities by type classes),
varentropy rate sigma^2, and Monte Carlo E ell(s_n) of the labeled multiplicative walk
with an order-1 context model (row chosen by the previous symbol).
Output: markov_exp_output.txt, excess.png
"""
import math, random, sys, os, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from walks import LabelledRow, ell

LOG2 = math.log2

# ---------------------------------------------------------------- chain utilities
def stationary(P):
    P = np.asarray(P, float); m = len(P)
    A = np.vstack([P.T - np.eye(m), np.ones(m)])
    b = np.zeros(m + 1); b[-1] = 1
    return np.linalg.lstsq(A, b, rcond=None)[0]

def Hrow(r):  return -sum(x * LOG2(x) for x in r if x > 0)
def Drow(p, q): return sum(x * LOG2(x / y) for x, y in zip(p, q) if x > 0)

def varentropy_rate(P):
    """sigma^2 = asymptotic variance of sum_i -log2 p(X_i|X_{i-1}) / n (pair chain, Poisson eq.)."""
    P = np.asarray(P, float); m = len(P); pi = stationary(P)
    pairs = [(a, b) for a in range(m) for b in range(m) if P[a, b] > 0]
    idx = {z: k for k, z in enumerate(pairs)}; K = len(pairs)
    PZ = np.zeros((K, K)); muZ = np.zeros(K); f = np.zeros(K)
    for (a, b), k in idx.items():
        muZ[k] = pi[a] * P[a, b]; f[k] = -LOG2(P[a, b])
        for c in range(m):
            if P[b, c] > 0: PZ[k, idx[(b, c)]] = P[b, c]
    fb = f - muZ @ f
    Z = np.linalg.inv(np.eye(K) - PZ + np.outer(np.ones(K), muZ))
    g = Z @ fb
    return float(2 * muZ @ (fb * g) - muZ @ (fb * fb))

def quantize(row, L):
    """Largest-remainder quantization, f_a>=1 iff p_a>0."""
    if all(abs(x * L - round(x * L)) < 1e-12 for x in row) and abs(sum(row) - 1) < 1e-12:
        return [int(round(x * L)) for x in row]          # exact model q = p
    sup = [a for a, x in enumerate(row) if x > 0]
    f = [0] * len(row)
    for a in sup: f[a] = 1
    rest = L - len(sup)
    raw = {a: row[a] * rest for a in sup}
    for a in sup: f[a] += int(raw[a])
    left = L - sum(f)
    for a in sorted(sup, key=lambda a: raw[a] - int(raw[a]), reverse=True)[:left]: f[a] += 1
    return f

# ---------------------------------------------------------------- sum_{j=A+1}^{A+N} floor(log2 j)
def F_int(m):
    if m <= 0: return 0
    k = m.bit_length() - 1
    return k * (m + 1) - (1 << (k + 1)) + 2

def sfl_int(A, N): return F_int(A + N) - F_int(A)

def sfl_float(A, N):
    lo, hi = A + 1.0, A + N
    k1, k2 = math.floor(LOG2(lo)), math.floor(LOG2(hi))
    if k1 == k2: return N * k1
    tot = 0.0
    for k in range(k1, k2 + 1):
        a = max(lo, 2.0 ** k); b = min(hi, 2.0 ** (k + 1) - 1)
        if b >= a: tot += k * (b - a + 1)
    return tot

def Lstar_from_groups(groups, exact):
    """groups: list of (log2 P, count). Returns L_n^* = sum_r P_(r) floor(log2 r)."""
    groups.sort(key=lambda g: -g[0])
    A = 0 if exact else 0.0; acc = []
    for lp, N in groups:
        s = sfl_int(A, N) if exact else sfl_float(A, N)
        if s > 0: acc.append(2.0 ** (lp + LOG2(s)))
        A += N
    return math.fsum(acc)

# ---------------------------------------------------------------- exact type classes
def groups_2state(P, mu, n):
    """Binary strings grouped by (first symbol f, runs r_f, r_o, n_f). Exact integer counts."""
    out = []
    for f in (0, 1):
        o = 1 - f
        if mu[f] == 0: continue
        for rf in range(1, n + 1):
            for ro in (rf - 1, rf):
                if rf + ro > n: continue
                tf_o, to_f = ro, rf - 1          # transitions f->o and o->f
                for nf in range(rf, n - ro + 1):
                    no = n - nf
                    if ro == 0 and no != 0: continue
                    cnt = math.comb(nf - 1, rf - 1) * (math.comb(no - 1, ro - 1) if ro else 1)
                    expo = [(P[f][f], nf - rf), (P[o][o], no - ro), (P[f][o], tf_o), (P[o][f], to_f)]
                    if any(p == 0 and e > 0 for p, e in expo): continue
                    lp = LOG2(mu[f]) + sum(e * LOG2(p) for p, e in expo if e > 0)
                    out.append((lp, cnt))
    return out

def groups_dp(P, mu, n):
    """General m-state chain whose positive transition probabilities take few distinct values.
    DP over (first, last, counts of each distinct value) with float counts (n <= ~600 for m=3)."""
    m = len(P)
    vals = sorted({P[a][b] for a in range(m) for b in range(m) if P[a][b] > 0})
    V = len(vals); vid = {v: k for k, v in enumerate(vals)}
    shape = (m, m) + (n,) * (V - 1)                    # last value count implied
    cur = np.zeros(shape)
    for a in range(m):
        if mu[a] > 0: cur[(a, a) + (0,) * (V - 1)] = 1.0
    for _ in range(n - 1):
        nxt = np.zeros(shape)
        for a in range(m):
            for b in range(m):
                if P[a][b] == 0: continue
                k = vid[P[a][b]]
                src = cur[:, a]
                if k == V - 1:
                    nxt[:, b] += src
                else:
                    sl_dst = [slice(None)] * (V - 1); sl_src = [slice(None)] * (V - 1)
                    sl_dst[k] = slice(1, None); sl_src[k] = slice(0, -1)
                    nxt[(slice(None), b) + tuple(sl_dst)] += src[(slice(None),) + tuple(sl_src)]
        cur = nxt
    out = []
    lv = [LOG2(v) for v in vals]
    for idx in zip(*np.nonzero(cur)):
        f, l, cs = idx[0], idx[1], idx[2:]
        cl = n - 1 - sum(cs)
        if cl < 0: continue
        lp = LOG2(mu[f]) + sum(c * lv[k] for k, c in enumerate(cs)) + cl * lv[-1]
        out.append((lp, float(cur[idx])))
    return out

def brute_Lstar(P, mu, n):
    m = len(P); probs = []
    for x in itertools.product(range(m), repeat=n):
        p = mu[x[0]]
        for a, b in zip(x, x[1:]): p *= P[a][b]
        if p > 0: probs.append(p)
    probs.sort(reverse=True)
    return math.fsum(p * math.floor(LOG2(r)) for r, p in enumerate(probs, 1))

# ---------------------------------------------------------------- walk
def make_model(P, pi, L, kind, seed):
    rows = [LabelledRow(quantize(P[a], L), kind, seed + a) for a in range(len(P))]
    first = LabelledRow(quantize(list(pi), L), kind, seed + 99)
    return first, rows

def logQ(x, first, rows):
    L = first.L
    v = LOG2(first.f[x[0]] / L)
    for a, b in zip(x, x[1:]): v += LOG2(rows[a].f[b] / L)
    return v

def walk_len(x, s0, first, rows):
    s = s0
    for i in range(len(x) - 1, 0, -1):
        s = rows[x[i - 1]].C(s, x[i])
    s = first.C(s, x[0])
    return ell(s)

def sample(P, pi, n, rng):
    m = len(P); x = [rng.choices(range(m), weights=pi)[0]]
    cum = [list(itertools.accumulate(r)) for r in P]
    for _ in range(n - 1):
        x.append(rng.choices(range(m), cum_weights=cum[x[-1]])[0])
    return x

# ---------------------------------------------------------------- experiment
phi = (math.sqrt(5) - 1) / 2
CHAINS = {
    "A: 2-state, q=p":          ([[13/16, 3/16], [5/16, 11/16]], 16, "2"),
    "B: 2-state, q!=p":         ([[0.7, 0.3], [0.2, 0.8]], 16, "2"),
    "C: 2-state Parry (s2=0)":  ([[phi, 1 - phi], [1.0, 0.0]], 16, "2"),
    "D: 3-state, q=p":          ([[8/16, 5/16, 3/16], [8/16, 3/16, 5/16], [5/16, 8/16, 3/16]], 16, "dp"),
    "E: 3-state no-repeat (s2=0)": ([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]], 16, "dp"),
}
NS = [16, 32, 64, 128, 256, 512]
M = int(os.environ.get("MC", 2000))

def main():
    rng = random.Random(2026)
    out = open(os.path.join(HERE, "markov_exp_output.txt"), "w")
    def pr(*a):
        s = " ".join(str(t) for t in a); print(s); out.write(s + "\n"); out.flush()
    # sanity: exact grouping vs brute force
    for name, (P, L, how) in CHAINS.items():
        pi = stationary(P)
        for n in (6, 9):
            g = groups_2state(P, pi, n) if how == "2" else groups_dp(P, pi, n)
            pr(f"check {name} n={n}: grouped L*={Lstar_from_groups(g, how=='2'):.10f}  brute={brute_Lstar(P, pi, n):.10f}")
    results = {}
    for name, (P, L, how) in CHAINS.items():
        pi = stationary(P); m = len(P)
        Hr = sum(pi[a] * Hrow(P[a]) for a in range(m)); s2 = varentropy_rate(P)
        configs = [("sequential", 0), ("sequential", L), ("random", 0)]
        models = {c: make_model(P, pi, L, c[0], 7) for c in configs}
        first, rows = models[configs[0]]
        Dbar = sum(pi[a] * Drow(P[a], [f / L for f in rows[a].f]) for a in range(m))
        D1 = Drow(pi, [f / L for f in first.f])
        pr(f"\n=== {name}  H_rate={Hr:.5f}  sigma^2={s2:.5f}  Dbar={Dbar:.5f}  L={L}")
        pr(f"{'n':>5} {'H(X^n)':>10} {'L*':>10} {'L*-H+.5lg n':>12} | " +
           " | ".join(f"{c[0][:3]},s0={c[1]}: E l-L*-D-.5lg n (+-95%)" for c in configs))
        res = []
        for n in (NS + [1024] if how == '2' else NS):
            H = Hrow(pi) + (n - 1) * Hr; D = D1 + (n - 1) * Dbar
            g = groups_2state(P, pi, n) if how == "2" else groups_dp(P, pi, n)
            Ls = Lstar_from_groups(g, how == "2")
            xs = [sample(P, pi, n, rng) for _ in range(M)]
            row = [n, H, Ls]
            cells = []
            for c in configs:
                fr, rw = models[c]
                zs = [walk_len(x, c[1], fr, rw) + logQ(x, fr, rw) for x in xs]
                mu_ = np.mean(zs) + H + D; sd = np.std(zs, ddof=1)   # unbiased for E ell
                ex = mu_ - Ls - D - 0.5 * LOG2(n)
                cells.append(f"{ex:8.3f} +-{1.96 * sd / math.sqrt(M):.3f}")
                row.append(mu_ - Ls - D)
            res.append(row)
            pr(f"{n:5d} {H:10.3f} {Ls:10.3f} {Ls - H + 0.5 * LOG2(n):12.4f} | " + " | ".join(cells))
        results[name] = (res, configs, s2)
    np.save(os.path.join(HERE, "results.npy"), np.array([results], dtype=object), allow_pickle=True)
    plot(results)

def plot(results):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, (res, configs, s2) in results.items():
        r = np.array(res, float); n = r[:, 0]
        axs[0].plot(np.log2(n), r[:, 2] - r[:, 1], "o-", label=name)
        axs[1].plot(np.log2(n), r[:, 3], "o-", label=f"{name} [seq, $s_0=0$]")
    ln = np.log2(NS + [1024])
    axs[0].plot(ln, -0.5 * ln - 1.0, "k--", lw=1, label=r"slope $-\frac{1}{2}$")
    axs[0].set_xlabel(r"$\log_2 n$"); axs[0].set_ylabel(r"$L_n^*-H(X^n)$ (bits)")
    axs[0].set_title("Optimal one-to-one length vs entropy")
    axs[1].plot(ln, 0.5 * ln + 1.0, "k--", lw=1, label=r"slope $\frac{1}{2}$")
    axs[1].set_xlabel(r"$\log_2 n$"); axs[1].set_ylabel(r"$E\,\ell(s_n)-L_n^*-D(P\|Q)$ (bits)")
    axs[1].set_title("Walk excess over the one-to-one optimum")
    for a in axs: a.grid(alpha=.3); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "excess.png"), dpi=150)

if __name__ == "__main__":
    main()
