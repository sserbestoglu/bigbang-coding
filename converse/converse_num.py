"""Numerical checks for the converse (length-free codes), binary memoryless sources.

For a window S = {N0, ..., N0+K} of block lengths and N uniform on S we compute EXACTLY
  * Lmix   = L*(Y), Y = (N, X^N): the minimum of avg_{n in S} E l(phi(X^n)) over ALL
             codes phi that are injective on A^* (decoder not told n);
  * Lavg   = avg_{n in S} L*_n: the minimum when each n has its own one-to-one code;
  * Havg   = avg_{n in S} n h(p);
  * the explicit lower bound of the window bound (Section "The value of knowing the block length"): H(Y) - H(floor iota(Y)) - 2 - log2 e.
It also checks (exhaustively, small n) that the labeled-row coder is injective on A^*
for s0 >= L, that it is not for s0 = 0, and that (s_n, K) is injective (MIC coders).
Finally a Monte-Carlo estimate (control variate I_Q) of the window-averaged length of rANS (p = 1/4, L = 4).
Pure Python, exact integer ranks.  Run:  python3 -I converse_num.py
"""
import math, random, itertools, sys

LOG2E = 1 / math.log(2)

def F(R):
    """sum_{j=1}^{R} floor(log2 j), exact."""
    if R <= 0:
        return 0
    k = R.bit_length() - 1
    return (k - 2) * (1 << k) + 2 + k * (R - (1 << k) + 1)

def log2_big(z):
    if z <= 0:
        return -math.inf
    b = z.bit_length()
    if b <= 1000:
        return math.log2(z)
    return math.log2(z >> (b - 60)) + (b - 60)

def lstar_classes(classes):
    """classes: list of (log2 prob per sequence, count). Returns E floor(log2 rank)."""
    classes = sorted(classes, key=lambda t: -t[0])
    R, tot = 0, 0.0
    for lw, c in classes:
        d = F(R + c) - F(R)
        if d > 0:
            tot += 2.0 ** (log2_big(d) + lw)
        R += c
    return tot

def binom_row(n):
    row = [1] * (n + 1)
    for k in range(1, n + 1):
        row[k] = row[k - 1] * (n - k + 1) // k
    return row

def window_stats(p, N0, K):
    q = 1 - p
    lp, lq = math.log2(p), math.log2(q)
    h = -(p * lp + q * lq)
    S = range(N0, N0 + K + 1)
    m = len(S)
    lm = math.log2(m)
    mix, Lsum, Hk = [], 0.0, {}
    for n in S:
        br = binom_row(n)
        cls = [(k * lp + (n - k) * lq, br[k]) for k in range(n + 1)]
        Lsum += lstar_classes(cls)
        for lw, c in cls:
            mix.append((lw - lm, c))
            # mass of this class in Y, binned by floor(iota_Y)
            iota = -(lw - lm)
            mass = 2.0 ** (log2_big(c) + lw - lm)
            b = math.floor(iota)
            Hk[b] = Hk.get(b, 0.0) + mass
    Lmix = lstar_classes(mix)
    Havg = h * sum(S) / m
    HY = lm + Havg
    HK = -sum(v * math.log2(v) for v in Hk.values() if v > 0)
    bound = HY - HK - 2 - LOG2E
    return dict(N0=N0, m=m, Havg=Havg, Lavg=Lsum / m, Lmix=Lmix, bound=bound, HK=HK)

# ------------------------------------------------------------- labeled-row coder (static)
class Row:
    def __init__(self, lab):
        self.lab, self.L = lab, len(lab)
        A = sorted(set(lab))
        self.f = {a: lab.count(a) for a in A}
        self.pos = {a: [c for c, b in enumerate(lab) if b == a] for a in A}
    def C(self, s, a):
        u, j = divmod(s, self.f[a])
        return u * self.L + self.pos[a][j]

def encode(row, x, s0):
    s = s0
    for a in reversed(x):
        s = row.C(s, a)
    return s

def K_of(row, x, s0):
    k = 0
    for a in reversed(x):
        if row.C(s0, a) == s0:
            k += 1
        else:
            break
    return k

def injectivity_check(row, s0, nmax):
    seen, seenK = {}, {}
    coll = 0
    for n in range(nmax + 1):
        for x in itertools.product(sorted(row.f), repeat=n):
            s = encode(row, x, s0)
            if s in seen:
                coll += 1
            seen[s] = x
            key = (s, K_of(row, x, s0))
            assert key not in seenK, ("(s,K) collision", x, seenK.get(key))
            seenK[key] = x
    return coll

def rans_window_mc(p_row, N0, K, trials, seed=7):
    row = Row(p_row)
    rng = random.Random(seed)
    L = row.L
    probs = {a: row.f[a] / L for a in row.f}
    syms = list(probs)
    w = [probs[a] for a in syms]
    tot = 0
    for _ in range(trials):
        n = rng.randint(N0, N0 + K)
        x = rng.choices(syms, w, k=n)
        s = encode(row, x, 0)
        # control variate: l(s_n) - I_Q(x) is bounded (sandwich); E I_Q = E[n] h exactly
        iq = -sum(math.log2(probs[a]) for a in x)
        tot += ((s + 1).bit_length() - 1) - iq
    return tot / trials  # estimate of avg E l - Havg (matched model)

if __name__ == "__main__":
    out = []
    def pr(*a):
        s = " ".join(str(t) for t in a); print(s); out.append(s); sys.stdout.flush()

    pr("== Injectivity on A^* of the static labeled-row coder (exhaustive, n <= 10) ==")
    for lab in (["a", "b", "b", "b"], ["b", "a", "b", "b"], ["a", "b", "c", "a", "c"]):
        r = Row(lab)
        for s0 in (0, 1, r.L, 2 * r.L):
            c = injectivity_check(r, s0, 10 if len(r.f) == 2 else 6)
            pr(f"labels={''.join(lab)} s0={s0}: collisions of x->s_n on A^*: {c};"
               f" (s_n,K) injective: yes")

    pr("")
    pr("== Window averages, binary memoryless, S = {N0,...,N0+floor(sqrt N0)} ==")
    pr("cols: p N0 |S| | Lavg-Havg (own code per n) | Lmix-Havg (length-free optimum) |"
       " bound-Havg | gap=Lmix-Lavg | 0.5log2N0")
    for p in (0.25, 0.11):
        for N0 in (64, 256, 1024, 4096):
            K = math.isqrt(N0)
            d = window_stats(p, N0, K)
            pr(f"p={p} N0={N0} m={d['m']} | {d['Lavg']-d['Havg']:+.3f} | "
               f"{d['Lmix']-d['Havg']:+.3f} | {d['bound']-d['Havg']:+.3f} | "
               f"{d['Lmix']-d['Lavg']:.3f} | {0.5*math.log2(N0):.3f}")

    pr("")
    pr("== Wider windows, p=0.25: S = {N0,...,2N0} (theorem: gap >= 0.5 log2 N0 - C) ==")
    for N0 in (32, 128, 512):
        d = window_stats(0.25, N0, N0)
        pr(f"N0={N0} m={d['m']} | Lavg-Havg={d['Lavg']-d['Havg']:+.3f} "
           f"Lmix-Havg={d['Lmix']-d['Havg']:+.3f} gap={d['Lmix']-d['Lavg']:.3f}"
           f" 0.5log2N0={0.5*math.log2(N0):.3f}")

    pr("")
    pr("== rANS (row a b b b, p_a=1/4 matched, s0=0) window average vs. length-free optimum ==")
    for N0 in (256, 1024):
        K = math.isqrt(N0)
        d = window_stats(0.25, N0, K)
        e = rans_window_mc(["a", "b", "b", "b"], N0, K, trials=4000)
        pr(f"N0={N0}: rANS avg E l - Havg = {e:+.3f} (MC, 4000 draws);"
           f" Lmix - Havg = {d['Lmix']-d['Havg']:+.3f}; Lavg - Havg = {d['Lavg']-d['Havg']:+.3f}")

    with open(__file__.replace(".py", "_output.txt"), "w") as fh:
        fh.write("\n".join(out) + "\n")
