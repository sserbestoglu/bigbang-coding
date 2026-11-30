"""Exact L*_n (minimum expected one-to-one length) for memoryless sources with rational p, by type classes,
and the asymptotic constant  L*_n - nH + 1/2 log2 n -> -1/2 log2(2 pi e sigma^2) + beta - 1/2."""
import math, itertools
from fractions import Fraction

def S(N):  # sum_{r=1}^N floor(log2 r)
    if N <= 0: return 0
    b = N.bit_length() - 1
    return b * (N + 1) - (1 << (b + 1)) + 2

def log2big(c):
    b = c.bit_length()
    if b < 1000: return math.log2(c)
    return math.log2(c >> (b - 60)) + (b - 60)

def lstar_types(f, n):
    """f: integer frequencies (p_a = f_a/F). Exact rational-free float result with exact integer ranks."""
    F = sum(f); m = len(f); lf = [math.log2(x) for x in f]
    types = []
    def rec(a, left, acc):
        if a == m - 1:
            yield acc + [left]; return
        for k in range(left + 1):
            yield from rec(a + 1, left - k, acc + [k])
    for k in rec(0, n, []):
        key = sum(ki * li for ki, li in zip(k, lf))  # log2 prod f^k (exact ordering via ints below if ties)
        types.append((key, k))
    # exact ordering: compare prod f_a^k_a as integers when keys are close
    types.sort(key=lambda t: -t[0])
    # group equal-probability types exactly
    E = 0.0; R = 0; i = 0
    lnF = n * math.log2(F)
    while i < len(types):
        j = i; val = math.prod(x ** kk for x, kk in zip(f, types[i][1]))
        cnt = 0
        while j < len(types) and abs(types[j][0] - types[i][0]) < 1e-9 and \
                math.prod(x ** kk for x, kk in zip(f, types[j][1])) == val:
            cnt += math.factorial(n) // math.prod(math.factorial(kk) for kk in types[j][1]); j += 1
        t = types[i][0] - lnF + log2big(cnt)
        if t > -80: E += 2.0 ** t * ((S(R + cnt) - S(R)) / cnt)
        R += cnt; i = j
    return E

def lstar_binary(f0, f1, n):
    """p1 = f1/(f0+f1) <= 1/2; weight classes in increasing weight."""
    F = f0 + f1; E = 0.0; R = 0; c = 1
    l0, l1, lF = math.log2(f0), math.log2(f1), math.log2(F)
    for w in range(n + 1):
        lp = w * l1 + (n - w) * l0 - n * lF
        lc = log2big(c); t = lp + lc
        if t > -80: E += 2.0 ** t * ((S(R + c) - S(R)) / c)
        R += c; c = c * (n - w) // (w + 1)
    return E

def entropy_var(p):
    H = -sum(x * math.log2(x) for x in p)
    V = sum(x * math.log2(x) ** 2 for x in p) - H * H
    return H, V

def beta(d):
    if d is None: return math.log2(math.log2(math.e))
    c = 1 / (2 ** d - 1)
    return math.log2(d) + ((c + 1) * math.log(c + 1) - c * math.log(c) - 1) / math.log(2)

def lstar_const(p, d):
    H, V = entropy_var(p)
    return -0.5 * math.log2(2 * math.pi * math.e * V) + beta(d) - 0.5
