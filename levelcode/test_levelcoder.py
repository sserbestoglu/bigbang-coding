"""Exhaustive / randomised correctness tests for the level coder."""
import itertools, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from levelcoder import *

def exhaustive(m, n, e):
    c = LevelCoder(n, e); seen = set(); prev = None
    for x in itertools.product(range(m), repeat=n):
        nu = c.encode(list(x)); assert c.decode(nu) == list(x); seen.add(nu)
    assert seen == set(range(m ** n))
    # ordering by level: nu sorted <=> level nondecreasing
    lev = {}
    for x in itertools.product(range(m), repeat=n):
        lev[c.encode(list(x))] = sum(e[a] for a in x)
    L = [lev[i] for i in range(m ** n)]
    assert L == sorted(L)

rng = random.Random(1)
for (m, n) in [(2, 1), (2, 7), (2, 10), (3, 6), (4, 5), (5, 4), (7, 3)]:
    for t in range(4):
        e = [rng.randrange(0, 6) for _ in range(m)]
        exhaustive(m, n, e)
print("exhaustive bijectivity + level order: ok")
for (m, n) in [(256, 16), (256, 64), (256, 255), (16, 300)]:
    e = [rng.randrange(0, 40) for _ in range(m)]
    c = LevelCoder(n, e)
    for t in range(30):
        x = [rng.randrange(m) for _ in range(n)]
        assert c.decode(c.encode(x)) == x
print("random round trips (bytes, n up to 300): ok")

# exact optimality under the grid model: compare with brute-force L* (sort all sequences)
import math
for (m, n, delta) in [(3, 6, 0.5), (4, 5, 0.25), (2, 12, 0.3)]:
    p = [rng.random() + 0.1 for _ in range(m)]; s = sum(p); p = [q / s for q in p]
    e = grid_weights(p, delta); ph = grid_model(e, delta); c = LevelCoder(n, e)
    probs = sorted((math.prod(ph[a] for a in x) for x in itertools.product(range(m), repeat=n)), reverse=True)
    Lstar = sum(q * (j + 1).bit_length() - q for j, q in enumerate(probs))  # floor(log2 j), j from 1
    Lstar = sum(q * ((j + 1).bit_length() - 1) for j, q in enumerate(probs))
    E = c.expected_len_grid(delta)
    Ebf = sum(math.prod(ph[a] for a in x) * ell(c.encode(list(x))) for x in itertools.product(range(m), repeat=n))
    assert abs(E - Lstar) < 1e-9 and abs(Ebf - Lstar) < 1e-9, (E, Ebf, Lstar)
print("E ell = L* of the grid model (brute force): ok")

# pure-Python fallback agrees with flint
import levelcoder
saved = levelcoder.flint; levelcoder.flint = None
e = [rng.randrange(0, 30) for _ in range(256)]
c0 = LevelCoder(40, e); levelcoder.flint = saved; c1 = LevelCoder(40, e)
assert c0.G[40] == c1.G[40]
print("pure-Python polynomial product agrees: ok")
