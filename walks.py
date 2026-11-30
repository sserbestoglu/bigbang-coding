"""Core matrix-walk codes used in the paper (pure Python, exact integer arithmetic).

Contents
  ell(s)                      length of the s-th binary string in shortlex order (one-to-one code)
  LabelledRow                 a labelled matrix row: symbol counts f_a and an arbitrary cell labelling
  lw_encode / lw_decode       labelled multiplicative walk (rANS = sequential labelling), with an
                              optional context function so the row may change from step to step
  pascal_encode / _decode     binary walk on the Pascal matrix (enumerative code, weight-ordered)
  MultinomialWalk             m-ary walk on the multinomial table, types ordered by probability
  arith_one_to_one_len        exact arithmetic coding, shortest dyadic point in the final interval
  rans32_encode / _decode     practical 32-bit rANS with byte renormalisation (Giesen-style)
"""
import math, random

def ell(s):
    return (s + 1).bit_length() - 1

# ------------------------------------------------------------------ labelled matrix rows
class LabelledRow:
    def __init__(self, freqs, kind="sequential", seed=1):
        self.f = list(freqs); self.L = sum(self.f); m = len(self.f)
        lab = [a for a in range(m) for _ in range(self.f[a])]
        if kind == "random":
            random.Random(seed).shuffle(lab)
        self.lab = lab
        self.pos = [[] for _ in range(m)]
        for c, a in enumerate(lab):
            self.pos[a].append(c)
        self.rank = [0] * self.L
        for a in range(m):
            for j, c in enumerate(self.pos[a]):
                self.rank[c] = j
        self.sequential = (kind == "sequential")
        self.start = [sum(self.f[:a]) for a in range(m)]

    def C(self, s, a):
        q, r = divmod(s, self.f[a])
        return q * self.L + (self.start[a] + r if self.sequential else self.pos[a][r])

    def D(self, s):
        u, c = divmod(s, self.L)
        a = self.lab[c]
        return a, u * self.f[a] + self.rank[c]

def lw_encode(x, s0, row_for):
    """row_for(i, x) -> LabelledRow used for symbol x[i] (may depend on x[:i] only)."""
    s = s0
    for i in range(len(x) - 1, -1, -1):
        s = row_for(i, x).C(s, x[i])
    return s

def lw_decode(s, n, row_for):
    out = []
    for i in range(n):
        a, s = row_for(i, out).D(s)
        out.append(a)
    return out, s

def static(row):
    return lambda i, x: row

# ------------------------------------------------------------------ Pascal walk (binary)
def pascal_encode(bits):
    """Endpoint rho(x) = (sum_{j<w} C(n,j)) + lexicographic index of x among weight-w strings.
    The accumulator adds the Pascal-matrix entry C(r-1, m) whenever a 1 is read at cell (r, m).
    Binomials are updated incrementally, so the cost is O(n) big-integer operations."""
    n, w = len(bits), sum(bits)
    block, c = 0, 1
    for j in range(w):                       # sum_{j<w} C(n, j)
        block += c; c = c * (n - j) // (j + 1)
    cur = c                                  # C(n, w) = entry of the start cell (r, m) = (n, w)
    acc, r, m = 0, n, w
    for b in bits:
        down = cur * (r - m) // r if r else 0     # C(r-1, m)
        if b:
            acc += down
            cur = cur * m // r                    # C(r-1, m-1)
            m -= 1
        else:
            cur = down
        r -= 1
    return block + acc

def pascal_decode(rho, n):
    w, c = 0, 1
    while rho >= c:
        rho -= c; c = c * (n - w) // (w + 1); w += 1
    out, cur, r, m = [], c, n, w
    for _ in range(n):
        down = cur * (r - m) // r if r else 0
        if m > 0 and rho >= down:
            out.append(1); rho -= down; cur = cur * m // r; m -= 1
        else:
            out.append(0); cur = down
        r -= 1
    return out

# ------------------------------------------------------------------ m-ary multinomial walk
def multinomial(counts):
    n = sum(counts); r = math.factorial(n)
    for k in counts: r //= math.factorial(k)
    return r

class MultinomialWalk:
    """Optimal one-to-one code for an i.i.d. source with integer weights f_a (P(a) = f_a / L).
    Types are listed in order of decreasing exact probability prod f_a^{k_a}; inside a type,
    sequences are indexed lexicographically by a walk on the multinomial table."""
    def __init__(self, n, freqs):
        self.n, self.f, self.m = n, list(freqs), len(freqs)
        types = []
        def rec(a, left, cur):
            if a == self.m - 1:
                types.append(tuple(cur + [left])); return
            for k in range(left, -1, -1):
                rec(a + 1, left - k, cur + [k])
        rec(0, n, [])
        weight = lambda t: math.prod(self.f[a] ** t[a] for a in range(self.m))
        types.sort(key=lambda t: (-weight(t), t))
        self.types = types
        self.offset, self.size, tot = {}, {}, 0
        for t in types:
            sz = multinomial(t); self.offset[t] = tot; self.size[t] = sz; tot += sz
        self.weight = weight

    def encode(self, x):
        counts = [0] * self.m
        for a in x: counts[a] += 1
        t = tuple(counts); idx = 0; left = list(counts); rem = self.n; cur = self.size[t]
        for a in x:                                   # walk: cell = remaining counts
            for b in range(a):                        # add sizes of sub-cells with smaller symbol
                if left[b]: idx += cur * left[b] // rem
            cur = cur * left[a] // rem; left[a] -= 1; rem -= 1
        return self.offset[t] + idx

    def decode(self, rho):
        lo, hi = 0, len(self.types)                   # binary search over cumulative offsets
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.offset[self.types[mid]] <= rho: lo = mid
            else: hi = mid
        t = self.types[lo]; idx = rho - self.offset[t]
        left = list(t); rem = self.n; cur = self.size[t]; out = []
        for _ in range(self.n):
            for b in range(self.m):
                if not left[b]: continue
                sub = cur * left[b] // rem
                if idx < sub:
                    out.append(b); cur = sub; left[b] -= 1; rem -= 1; break
                idx -= sub
        return out

    def expected_len(self):
        """Exact E[ell] under P(a) = f_a / L: sum over types of P(type-member) * sum floor(log2 r)."""
        L = sum(self.f); E = 0.0; logL = self.n * math.log(L)
        for t in self.types:
            off, sz = self.offset[t], self.size[t]
            lp = math.log(self.weight(t)) - logL if self.weight(t) else -math.inf
            E += math.exp(lp + math.log(sz)) * (sum_floor_log2(off + 1, off + sz) / sz)
        return E

def sum_floor_log2(a, b):
    tot, r, k = 0, a, a.bit_length() - 1
    while r <= b:
        hi = min(b, (1 << (k + 1)) - 1); tot += k * (hi - r + 1); r = hi + 1; k += 1
    return tot

# ------------------------------------------------------------------ exact arithmetic coding
def arith_one_to_one_len(x, row_for):
    """Interval [low, low + W) with denominator L^n built from the same causal model as the walk;
    returns the length k of the shortest dyadic point m / 2^k in the interval (an injective code
    when n is known). Requires a common L for all rows."""
    L = row_for(0, x).L
    low, W, den = 0, 1, 1
    for i, a in enumerate(x):
        row = row_for(i, x)
        low = low * L + W * row.start[a]
        W = W * row.f[a]
        den *= L
    # smallest k such that some m / 2^k lies in [low/den, (low+W)/den). The predicate is monotone
    # in k (m/2^k = 2m/2^(k+1)), and it holds for k = bitlen(den) - bitlen(W) + 2, so binary search.
    def ok(k):
        m = -(-(low << k) // den)
        return m * den < ((low + W) << k)
    lo, hi = 0, den.bit_length() - W.bit_length() + 2
    assert ok(hi)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid): hi = mid
        else: lo = mid + 1
    return lo

# ------------------------------------------------------------------ practical 32-bit rANS
RANS_L = 1 << 23

def rans32_encode(x, row_for, scale_bits):
    """Giesen-style byte-oriented rANS with a 32-bit state. Returns the output bytes, which
    include the 4-byte final state flush. Model rows must have L = 2^scale_bits."""
    st, out = RANS_L, bytearray()
    for i in range(len(x) - 1, -1, -1):
        row = row_for(i, x); a = x[i]; f = row.f[a]
        x_max = ((RANS_L >> scale_bits) << 8) * f
        while st >= x_max:
            out.append(st & 0xFF); st >>= 8
        st = ((st // f) << scale_bits) + (st % f) + row.start[a]
    out += st.to_bytes(4, "little")
    return bytes(out[::-1])

def rans32_decode(data, n, row_for, scale_bits):
    st = int.from_bytes(data[:4][::-1], "little"); p = 4; out = []
    mask = (1 << scale_bits) - 1
    for i in range(n):
        row = row_for(i, out); c = st & mask
        a = row.lab[c]                      # sequential rows: label lookup
        st = row.f[a] * (st >> scale_bits) + c - row.start[a]
        while st < RANS_L:
            st = (st << 8) | data[p]; p += 1
        out.append(a)
    return out

# ------------------------------------------------------------------ 32-bit rANS, minimal flush
def rans32_encode_min(x, row_for, scale_bits):
    """Same coder as rans32_encode, but the final state st (2^23 <= st < 2^31) is flushed in
    st.bit_length()-1 bits (its leading one dropped), i.e. 23..30 bits. These eight lengths are
    distinct mod 8, so a decoder that knows the total bit length T (one-to-one framing, as for the
    walks) recovers the flush length as 23 + ((T - 23) mod 8). Returns a '0'/'1' string."""
    st, out = RANS_L, bytearray()
    for i in range(len(x) - 1, -1, -1):
        row = row_for(i, x); a = x[i]; f = row.f[a]
        x_max = ((RANS_L >> scale_bits) << 8) * f
        while st >= x_max:
            out.append(st & 0xFF); st >>= 8
        st = ((st // f) << scale_bits) + (st % f) + row.start[a]
    b = st.bit_length() - 1
    head = format(st - (1 << b), "0%db" % b) if b else ""
    return head + "".join(format(v, "08b") for v in out[::-1])

def rans32_decode_min(bits, n, row_for, scale_bits):
    T = len(bits); b = 23 + ((T - 23) % 8)
    st = (1 << b) | (int(bits[:b], 2) if b else 0)
    data = [int(bits[j:j + 8], 2) for j in range(b, T, 8)]; p = 0; out = []
    mask = (1 << scale_bits) - 1
    for i in range(n):
        row = row_for(i, out); c = st & mask
        a = row.lab[c]
        st = row.f[a] * (st >> scale_bits) + c - row.start[a]
        while st < RANS_L:
            st = (st << 8) | data[p]; p += 1
        out.append(a)
    assert p == len(data) and st == RANS_L
    return out

# ------------------------------------------------------------------ static Huffman code lengths
def huffman_lengths(freqs):
    """Code lengths of a Huffman code for the given positive weights."""
    import heapq
    if len(freqs) == 1: return [1]
    h = [(w, i, [i]) for i, w in enumerate(freqs)]; heapq.heapify(h)
    lens = [0] * len(freqs); k = len(freqs)
    while len(h) > 1:
        w1, _, s1 = heapq.heappop(h); w2, _, s2 = heapq.heappop(h)
        for i in s1 + s2: lens[i] += 1
        heapq.heappush(h, (w1 + w2, k, s1 + s2)); k += 1
    return lens

def log2_binom(n, k):
    from math import lgamma, log
    return (lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)) / log(2)
