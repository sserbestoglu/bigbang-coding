"""Matrix-walk codes: labelled-matrix (ANS-type) walks and the Pascal walk.

Reproduces the sandwich table and the sandwich stress test of the paper. Pure Python 3 (unbounded integers), no dependencies.
Usage:  python3 walk_codes.py > walk_codes_output.txt
"""
import math, random

# ---------------------------------------------------------------- helpers
def ell(s):
    """Length of the s-th binary string in shortlex order (0 -> empty string).
    This is the one-to-one code used to transmit an endpoint when n is known."""
    return (s + 1).bit_length() - 1

def spread(f0, L, kind, seed=1):
    """Label the L cells of one matrix row: f0 cells get symbol 0, L-f0 get symbol 1.
    kind='sequential' -> 0...01...1 (this is rANS); kind='random' -> a fixed random spread."""
    lab = [0] * f0 + [1] * (L - f0)
    if kind == "random":
        random.Random(seed).shuffle(lab)
    pos = {a: [i for i in range(L) if lab[i] == a] for a in (0, 1)}
    return lab, pos

# ---------------------------------------------------------------- labelled-matrix walk
def lm_encode(bits, s0, L, f, pos):
    """Forward (expansion) phase. Encodes last bit first so the decoder outputs bits in order."""
    s = s0
    for b in reversed(bits):
        q, r = divmod(s, f[b])
        s = q * L + pos[b][r]
    return s

def lm_decode(s, n, L, f, lab, rank_in_symbol):
    """Backward (contraction) phase: read the label of the current cell, step back."""
    out = []
    for _ in range(n):
        q, c = divmod(s, L)
        b = lab[c]
        s = q * f[b] + rank_in_symbol[c]
        out.append(b)
    return out, s

# ---------------------------------------------------------------- Pascal walk
def pascal_encode(bits):
    """Walk on the Pascal matrix B[r][m] = C(r, m). Cell = (remaining length, remaining ones).
    A 1-bit adds the entry of the current cell to the accumulator (step size = matrix value).
    Returns the endpoint rank = (block offset of weight w) + (index inside the block)."""
    n, w = len(bits), sum(bits)
    block = sum(math.comb(n, j) for j in range(w))
    acc, m = 0, w
    for i, b in enumerate(bits, start=1):
        if b:
            acc += math.comb(n - i, m)  # strings with same prefix and a 0 here
            m -= 1
    return block + acc

def pascal_decode(rank, n):
    w = 0
    while rank >= math.comb(n, w):
        rank -= math.comb(n, w); w += 1
    out, m = [], w
    for i in range(1, n + 1):
        c = math.comb(n - i, m) if m <= n - i else 0
        if m > 0 and rank >= c:
            out.append(1); rank -= c; m -= 1
        else:
            out.append(0)
    return out

# ---------------------------------------------------------------- one-to-one optimum
def sum_floor_log2(a, b):
    """sum_{r=a}^{b} floor(log2 r), r >= 1, exact."""
    tot, r, k = 0, a, a.bit_length() - 1
    while r <= b:
        hi = min(b, (1 << (k + 1)) - 1)
        tot += k * (hi - r + 1); r = hi + 1; k += 1
    return tot

def one_to_one_optimum(n, p):
    """Exact minimum expected length of a one-to-one code for n i.i.d. Bernoulli(p) bits, p<1/2:
    sort by weight (= by probability), give the r-th sequence (r>=1) floor(log2 r) bits."""
    E, R = 0.0, 0
    for w in range(n + 1):
        c = math.comb(n, w)
        logP = (math.lgamma(n + 1) - math.lgamma(w + 1) - math.lgamma(n - w + 1)
                + w * math.log(p) + (n - w) * math.log(1 - p))
        E += math.exp(logP) * (sum_floor_log2(R + 1, R + c) / c)
        R += c
    return E

def H2(p): return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
def D2(p, q): return p * math.log2(p / q) + (1 - p) * math.log2((1 - p) / (1 - q))

# ---------------------------------------------------------------- experiments
def check_lossless_and_pascal_optimal():
    print("== Exhaustive checks ==")
    L = 8; f0 = 6; f = {0: f0, 1: L - f0}
    for kind in ("sequential", "random"):
        lab, pos = spread(f0, L, kind)
        rk = [pos[lab[c]].index(c) for c in range(L)]
        for s0 in (0, 1, L, 2 * L):
            n = 14; seen = set(); ok = True
            for x in range(2 ** n):
                bits = [(x >> (n - 1 - i)) & 1 for i in range(n)]
                s = lm_encode(bits, s0, L, f, pos)
                d, back = lm_decode(s, n, L, f, lab, rk)
                ok &= (d == bits and back == s0); seen.add(s)
            print(f"labelled walk, {kind:10s} spread, s0={s0:2d}, n={n}: lossless={ok and len(seen)==2**n}")
    n = 14; ranks = []
    for x in range(2 ** n):
        bits = [(x >> (n - 1 - i)) & 1 for i in range(n)]
        r = pascal_encode(bits); ranks.append((sum(bits), r))
        assert pascal_decode(r, n) == bits
    ok_bij = sorted(r for _, r in ranks) == list(range(2 ** n))
    by_w = sorted(ranks, key=lambda t: t[1])
    ok_order = all(by_w[i][0] <= by_w[i + 1][0] for i in range(len(by_w) - 1))
    print(f"Pascal walk, n={n}: lossless, bijection onto [0,2^n)={ok_bij}, ranks sorted by weight={ok_order}")

def sandwich_table(rng):
    print("\n== Sandwich table: labelled-matrix walk, n = 10000, L = 4096, s0 = L ==")
    print("p1 | spread | n(H+D) | I_q(x) | endpoint bits | bits - I_q | bound (s0-L)/Q < s < (s0+L)/Q holds | lossless")
    n, L = 10000, 4096
    for p1 in (0.5, 0.25, 0.1, 0.01):
        f1 = max(1, round(p1 * L)); f0 = L - f1; f = {0: f0, 1: f1}; q1 = f1 / L
        bits = [1 if rng.random() < p1 else 0 for _ in range(n)]
        Iq = -sum(math.log2(q1 if b else 1 - q1) for b in bits)
        for kind in ("sequential", "random"):
            lab, pos = spread(f0, L, kind)
            rk = [pos[lab[c]].index(c) for c in range(L)]
            s0 = L
            s = lm_encode(bits, s0, L, f, pos)
            d, back = lm_decode(s, n, L, f, lab, rk)
            # bound check in log domain: log2 s - Iq  in (log2(s0-L), log2(s0+L)); s0-L=0 -> lower vacuous
            g = math.log2(s) - Iq
            holds = g < math.log2(s0 + L) + 1e-9
            print(f"{p1} | {kind} | {n*(H2(p1)+D2(p1,q1)):.0f} | {Iq:.1f} | {s.bit_length()} | "
                  f"{s.bit_length()-Iq:.1f} | {holds} | {d == bits and back == s0}")
    print("\n== Sandwich stress test: 2000 random messages per row, log2(s_n*Q(x)) range vs [log2(s0-L), log2(s0+L)] ==")
    for p1, L in ((0.3, 64), (0.05, 256), (0.01, 4096)):
        f1 = max(1, round(p1 * L)); f0 = L - f1; f = {0: f0, 1: f1}; q1 = f1 / L
        for kind in ("sequential", "random"):
            lab, pos = spread(f0, L, kind, seed=3)
            for s0 in (2 * L, 16 * L):
                lo, hi = 1e9, -1e9
                for _ in range(2000):
                    bits = [1 if rng.random() < p1 else 0 for _ in range(300)]
                    s = lm_encode(bits, s0, L, f, pos)
                    v = math.log2(s) + sum(math.log2(q1 if b else 1 - q1) for b in bits)
                    lo, hi = min(lo, v), max(hi, v)
                print(f"p1={p1} L={L} {kind:10s} s0={s0:6d}: observed [{lo:.3f}, {hi:.3f}]  "
                      f"bound ({math.log2(s0-L):.3f}, {math.log2(s0+L):.3f})  ok={math.log2(s0-L) < lo and hi < math.log2(s0+L)}")

def one_to_one_table(rng):
    p = 0.125; L = 4096; f1 = 512; f0 = L - f1; f = {0: f0, 1: f1}
    print("\n== Check: one-to-one expected length, p1 = 1/8 (model exact, D = 0) ==")
    print("n | nH | nH - 0.5log2 n | L*_1:1 (exact) = Pascal walk | labelled walk s0=0 random | s0=0 sequential | s0=L sequential | gap(s0=0 random) - 0.5log2 n")
    labR, posR = spread(f0, L, "random")
    labS, posS = spread(f0, L, "sequential")
    for n in (16, 32, 64, 128, 256, 512, 1024, 2048):
        Ls = one_to_one_optimum(n, p)
        T = 4000
        accR = accS = accL = accP = 0
        for _ in range(T):
            bits = [1 if rng.random() < p else 0 for _ in range(n)]
            accR += ell(lm_encode(bits, 0, L, f, posR))
            accS += ell(lm_encode(bits, 0, L, f, posS))
            accL += ell(lm_encode(bits, L, L, f, posS))
            accP += ell(pascal_encode(bits))
        H = n * H2(p)
        print(f"{n} | {H:.2f} | {H-0.5*math.log2(n):.2f} | {Ls:.2f} (MC {accP/T:.2f}) | {accR/T:.2f} | {accS/T:.2f} | {accL/T:.2f} | {accR/T-Ls-0.5*math.log2(n):.2f}")

if __name__ == "__main__":
    rng = random.Random(2026)
    check_lossless_and_pascal_optimal()
    sandwich_table(rng)

