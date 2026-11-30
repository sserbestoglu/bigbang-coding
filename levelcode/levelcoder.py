"""Level coder: a low-complexity optimal one-to-one code for memoryless sources.

The model assigns each symbol an integer weight e_a >= 0 (its information content in units of a
grid delta, shifted so that min e_a = 0).  Under the grid model p^(a) = 2^(-delta*e_a)/Z, the
probability of x depends only on its level E(x) = sum_i e_{x_i}, so ordering A^n by level is an
ordering by probability.  The code index is
    nu(x) = #{y : E(y) < E(x)} + rank of x inside its level,
where the in-level rank is computed by divide and conquer over the coefficients of the counting
polynomials G_m(z) = (sum_a z^{e_a})^m.  No table of types is needed.

nu is a bijection A^n -> {0, ..., |A|^n - 1}; the codeword is psi(nu), of length floor(log2(nu+1)).
"""
import math, bisect
from operator import mul
from itertools import accumulate

try:
    import flint
except ImportError:          # pure-Python fallback (Kronecker substitution)
    flint = None


def polymul(a, b):
    """Exact product of integer polynomials given as coefficient lists."""
    if flint is not None:
        return [int(c) for c in (flint.fmpz_poly(a) * flint.fmpz_poly(b)).coeffs()]
    B = (max(a).bit_length() + max(b).bit_length() + min(len(a), len(b)).bit_length() + 1)
    pack = lambda c: int("".join(format(v, "0%db" % B) for v in reversed(c)), 2)
    prod = pack(a) * pack(b); out = []; mask = (1 << B) - 1
    for _ in range(len(a) + len(b) - 1):
        out.append(prod & mask); prod >>= B
    return out


def grid_weights(p, delta):
    """Integer weights e_a = round((w_a - w_min)/delta), w_a = -log2 p_a (p_a > 0)."""
    w = [-math.log2(q) for q in p]; w0 = min(w)
    return [int(round((x - w0) / delta)) for x in w]


def grid_model(e, delta):
    """The grid distribution p^_a = 2^(-delta e_a) / Z that the level coder is optimal for."""
    t = [2.0 ** (-delta * v) for v in e]; Z = sum(t)
    return [v / Z for v in t]


class LevelCoder:
    def __init__(self, n, e):
        self.n, self.e, self.m = n, list(e), len(e)
        emax = max(e)
        g1 = [0] * (emax + 1)
        self.rank1 = []                              # rank of symbol among symbols of equal weight
        for a, v in enumerate(e):
            self.rank1.append(g1[v]); g1[v] += 1
        self.sym = [[] for _ in range(emax + 1)]     # level -> symbols with that weight
        for a, v in enumerate(e):
            self.sym[v].append(a)
        self.G = {1: g1}
        self._build(n)
        Gn = self.G[n]
        self.pref = [0] + list(accumulate(Gn))       # pref[v] = #{y : E(y) < v}
        assert self.pref[-1] == self.m ** n

    @staticmethod
    def split(m):
        return m // 2, m - m // 2

    def _build(self, m):
        if m in self.G:
            return
        m1, m2 = self.split(m)
        self._build(m1); self._build(m2)
        self.G[m] = polymul(self.G[m1], self.G[m2])

    # ---------------------------------------------------------------- encoding
    def _enc(self, x, lo, hi):
        if hi - lo == 1:
            a = x[lo]; return self.e[a], self.rank1[a]
        m1, m2 = self.split(hi - lo)
        u0, iL = self._enc(x, lo, lo + m1)
        w0, iR = self._enc(x, lo + m1, hi)
        GL, GR = self.G[m1], self.G[m2]
        v = u0 + w0
        a = max(0, v - (len(GR) - 1))                # u ranges over [a, u0)
        S = sum(map(mul, GL[a:u0], GR[v - u0 + 1:v - a + 1][::-1])) if u0 > a else 0
        return v, S + iL * GR[w0] + iR

    def encode(self, x):
        assert len(x) == self.n
        v, idx = self._enc(x, 0, self.n)
        return self.pref[v] + idx

    # ---------------------------------------------------------------- decoding
    def _dec(self, m, v, idx, out):
        if m == 1:
            out.append(self.sym[v][idx]); return
        m1, m2 = self.split(m)
        GL, GR = self.G[m1], self.G[m2]
        a = max(0, v - (len(GR) - 1)); b = min(v, len(GL) - 1)
        cum = list(accumulate(map(mul, GL[a:b + 1], GR[v - b:v - a + 1][::-1])))
        j = bisect.bisect_right(cum, idx)            # first u with cumulative count > idx
        if j:
            idx -= cum[j - 1]
        u = a + j
        iL, iR = divmod(idx, GR[v - u])
        self._dec(m1, u, iL, out)
        self._dec(m2, v - u, iR, out)

    def decode(self, nu):
        v = bisect.bisect_right(self.pref, nu) - 1
        out = []
        self._dec(self.n, v, nu - self.pref[v], out)
        return out

    # ---------------------------------------------------------------- exact analysis
    def expected_len_grid(self, delta):
        """Exact E[ell(nu)] under the grid model itself (= L* of the grid model, "Exact optimality for the grid source")."""
        lnZ = math.log(sum(2.0 ** (-delta * v) for v in self.e))
        E = 0.0
        for v, c in enumerate(self.G[self.n]):
            if not c:
                continue
            lp = -delta * v * math.log(2) - self.n * lnZ        # log prob of one sequence of level v
            mass = math.exp(lp + math.log(c))
            lo, hi = self.pref[v] + 1, self.pref[v] + c
            E += mass * (sum_floor_log2(lo, hi) / c)
        return E


def sum_floor_log2(a, b):
    tot, r, k = 0, a, a.bit_length() - 1
    while r <= b:
        hi = min(b, (1 << (k + 1)) - 1); tot += k * (hi - r + 1); r = hi + 1; k += 1
    return tot


def ell(s):
    return (s + 1).bit_length() - 1
