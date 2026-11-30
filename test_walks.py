"""Exhaustive correctness tests (python3 test_walks.py)."""
import itertools, random
from walks import *

def main():
    # labelled walk: bijectivity of C and losslessness for several s0 and labellings
    for kind in ("sequential", "random"):
        row = LabelledRow([5, 2, 1], kind)
        for s in range(2000):
            a, p = row.D(s); assert row.C(p, a) == s
        for s0 in (0, 1, 8, 16):
            n = 7; seen = set()
            for x in itertools.product(range(3), repeat=n):
                x = list(x); s = lw_encode(x, s0, static(row))
                y, back = lw_decode(s, n, static(row)); assert y == x and back == s0; seen.add(s)
            assert len(seen) == 3 ** n
    # context (order-1) walk
    rows = [LabelledRow([7, 1], "random", 3), LabelledRow([3, 5], "random", 4)]
    ctx = lambda i, x: rows[x[i - 1]] if i else rows[0]
    for x in itertools.product((0, 1), repeat=12):
        x = list(x); s = lw_encode(x, 0, ctx); assert lw_decode(s, 12, ctx)[0] == x
    # Pascal walk: bijection onto [0, 2^n), nondecreasing in weight
    n = 14; ranks = {}
    for v in range(2 ** n):
        b = [(v >> (n - 1 - i)) & 1 for i in range(n)]
        r = pascal_encode(b); assert pascal_decode(r, n) == b; ranks[r] = sum(b)
    assert sorted(ranks) == list(range(2 ** n))
    assert all(ranks[r] <= ranks[r + 1] for r in range(2 ** n - 1))
    # multinomial walk: bijection onto [0, m^n), nonincreasing probability
    mw = MultinomialWalk(7, [5, 2, 1])
    pr = {}
    for x in itertools.product(range(3), repeat=7):
        x = list(x); r = mw.encode(x); assert mw.decode(r) == x
        pr[r] = math.prod([5, 2, 1][a] for a in x)
    assert sorted(pr) == list(range(3 ** 7))
    assert all(pr[r] >= pr[r + 1] for r in range(3 ** 7 - 1))
    # arithmetic one-to-one: injective
    row = LabelledRow([6, 2], "sequential"); seen = set()
    for x in itertools.product((0, 1), repeat=12):
        x = list(x); k = arith_one_to_one_len(x, static(row))
        L = 8; low = 0; W = 1; den = 1
        for a in x: low = low * L + W * row.start[a]; W *= row.f[a]; den *= L
        m = -(-(low << k) // den); seen.add((k, m))
    assert len(seen) == 2 ** 12
    # minimality: brute-force check of the shortest dyadic point on short messages
    for x in itertools.product((0, 1), repeat=6):
        x = list(x); k = arith_one_to_one_len(x, static(row))
        L = 8; low = 0; W = 1; den = 1
        for a in x: low = low * L + W * row.start[a]; W *= row.f[a]; den *= L
        best = next(j for j in range(64) if -(-(low << j) // den) * den < ((low + W) << j))
        assert k == best
    # practical rANS round trip (sequential rows, L = 2^12)
    rng = random.Random(5)
    rows = [LabelledRow([3500, 596]), LabelledRow([1200, 2896])]
    ctx = lambda i, x: rows[x[i - 1]] if i else rows[0]
    for _ in range(200):
        x = [1 if rng.random() < 0.2 else 0 for _ in range(rng.randint(1, 3000))]
        data = rans32_encode(x, ctx, 12); assert rans32_decode(data, len(x), ctx, 12) == x
    test_rans32_min_roundtrip()
    print("all tests passed")

def test_rans32_min_roundtrip():
    import random
    rng = random.Random(5)
    row = LabelledRow([40000, 20000, 5000, 536], "sequential")
    for n in (1, 2, 5, 16, 100, 1000):
        for _ in range(30):
            x = [rng.choices(range(4), weights=row.f)[0] for _ in range(n)]
            bits = rans32_encode_min(x, static(row), 16)
            assert rans32_decode_min(bits, n, static(row), 16) == x
            assert len(bits) <= 8 * len(rans32_encode(x, static(row), 16)) - 1

if __name__ == "__main__":
    main()
