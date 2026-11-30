"""Run time of the unbounded walks versus the 32-bit rANS (pure Python). Complexity subsection.
Usage: python3 exp_runtime.py"""
import time, random, math
from walks import *

def timeit(fn, reps):
    t = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t) / reps

if __name__ == "__main__":
    rng = random.Random(7)
    row = LabelledRow([3584, 512])
    print("== Table: encode+decode time per message (ms), binary p1 = 1/8, pure Python ==")
    print("n | labelled walk (unbounded) | Pascal walk | rANS 32-bit")
    res = []
    for n in (1024, 4096, 16384, 65536):
        x = [1 if rng.random() < 0.125 else 0 for _ in range(n)]
        reps = max(1, 20000 // n)
        def lw():
            s = lw_encode(x, 0, static(row)); assert lw_decode(s, n, static(row))[0] == x
        def pw():
            assert pascal_decode(pascal_encode(x), n) == x
        def r32():
            d = rans32_encode(x, static(row), 12); assert rans32_decode(d, n, static(row), 12) == x
        a, b, c = timeit(lw, reps), timeit(pw, reps), timeit(r32, reps)
        res.append((n, a, b, c))
        print(f"{n} | {1e3*a:.1f} | {1e3*b:.1f} | {1e3*c:.1f}")
    (n1, a1, b1, c1), (n2, a2, b2, c2) = res[-2], res[-1]
    sl = lambda u, v: math.log(v / u) / math.log(n2 / n1)
    print(f"log-log slope between n={n1} and n={n2}: labelled {sl(a1,a2):.2f}, Pascal {sl(b1,b2):.2f}, rANS32 {sl(c1,c2):.2f}")
