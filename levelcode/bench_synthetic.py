"""4-ary i.i.d. source p = (10,6,3,1)/20: level coder vs exact optimum L* (multinomial walk),
labeled-row walk (rANS, s0=0), and one-to-one arithmetic coding.  Paired Monte Carlo, N samples."""
import sys, os, math, random, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from levelcoder import LevelCoder, grid_weights, grid_model, ell
from walks import MultinomialWalk, LabelledRow, lw_encode, static, arith_one_to_one_len

f = [10, 6, 3, 1]; F = sum(f); p = [a / F for a in f]
row = LabelledRow(f); N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
deltas = [0.5, 0.25, 0.125, 0.0625]
def D(p, q): return sum(a * math.log2(a / b) for a, b in zip(p, q))
print(f"source p = {p}, N = {N} paired samples per n; excess = E ell - L* (bits), +- = 2 s.e.")
print("n | L* exact | LW s0=0 | arith 1:1 | " + " | ".join(f"level d=1/{int(1/d)} (nD)" for d in deltas))
for n in (16, 32, 64, 128):
    rng = random.Random(2026 + n)
    X = [rng.choices(range(4), weights=f, k=n) for _ in range(N)]
    mw = MultinomialWalk(n, f); Ls = mw.expected_len()
    opt = [ell(mw.encode(x)) for x in X]          # optimal codeword length of each sample
    def mc(fun):                                  # paired: E[ell(code) - ell(optimal)]
        v = [fun(x) - o for x, o in zip(X, opt)]; m = sum(v) / N
        s = math.sqrt(sum((a - m) ** 2 for a in v) / (N - 1) / N); return f"{m:+.3f}±{2*s:.3f}"
    cols = [mc(lambda x: ell(lw_encode(x, 0, static(row)))), mc(lambda x: arith_one_to_one_len(x, static(row)))]
    for d in deltas:
        e = grid_weights(p, d); c = LevelCoder(n, e)
        for x in X[:50]: assert c.decode(c.encode(x)) == x
        cols.append(f"{mc(lambda x: ell(c.encode(x)))} ({n*D(p, grid_model(e, d)):.3f})")
    print(f"{n} | {Ls:.3f} | " + " | ".join(cols)); sys.stdout.flush()
