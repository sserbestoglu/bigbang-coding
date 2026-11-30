"""Exhaustive collision simulation for additive matrix-walk rules (collision table in the appendix "Bounded steps on a finite table").

A fixed random N x N matrix M (cyclic, K = N*N cells) is shared. Position t is an integer;
lap = t // K, cell = t % K. Each bit advances t by a step f(bit, M[t % K], i).
All 2^n messages are walked and distinct endpoints are counted. Start t = 0.
Usage: python3 collision_sim.py collision_sim_output.txt   (needs numpy)
"""
import numpy as np, sys, math
from collections import defaultdict

rng = np.random.default_rng(12345)

def make_variants(N):
    C = N * N
    M = rng.integers(0, 1_000_000, size=C)            # fixed random matrix, stored as a flat cyclic array
    # each rule: (name, f(bit, cell_value, i) -> step)
    return M, [
        ("A: small steps (1->M%7+1, 0->M%13+1), S=13",
            lambda b, m, i: np.where(b == 1, m % 7 + 1, m % 13 + 1)),
        ("B: large steps derived from M, S=1009",
            lambda b, m, i: np.where(b == 1, m % 997 + 1, (m * 31 + 713) % 1009 + 1)),
        ("C: very large steps, S=3K",
            lambda b, m, i: np.where(b == 1, m % C + 1, (m * 7919 + 1) % (3 * C) + 1)),
        ("D: steps also depend on bit index i, S=1000",
            lambda b, m, i: np.where(b == 1, (m + 37 * i) % 1000 + 1, (m * 13 + 101 * i) % 1000 + 1)),
        ("E: doubling steps (1 -> 2^(i+1), 0 -> 1), i = 0-based index",
            lambda b, m, i: np.where(b == 1, 2 ** (i + 1), 1)),
    ]

def encode_all(n, N, f, M):
    """Walk all 2^n messages at once; return the absolute endpoint t of each."""
    C = N * N
    msgs = np.arange(2 ** n, dtype=np.int64)
    t = np.zeros(2 ** n, dtype=np.int64)
    for i in range(n):
        b = (msgs >> (n - 1 - i)) & 1
        t = t + f(b, M[t % C], i)
    return msgs, t

def decode_backward(t_end, n, N, f, M, maxstep):
    """Walk back: all bit strings that reach t=0 from t_end in n steps."""
    C = N * N
    sols = []
    def rec(t, i, bits):          # i: index of the bit being undone (n-1 ... 0)
        if i < 0:
            if t == 0: sols.append(bits[::-1])
            return
        lo = max(0, t - maxstep)
        cand = np.arange(lo, t, dtype=np.int64)
        for b in (0, 1):
            steps = f(np.full(len(cand), b), M[cand % C], i)
            for tp in cand[cand + steps == t]:
                rec(int(tp), i - 1, bits + [b])
    rec(t_end, n - 1, [])
    return sols

def bits(x, n): return format(int(x), f"0{n}b")

def run(N, n, out):
    M, variants = make_variants(N)
    C = N * N
    out.append(f"\n=== Matrix {N}x{N} ({C} cells), message length n={n} bits, number of messages 2^{n}={2**n} ===")
    rows = []
    for name, f in variants:
        msgs, t = encode_all(n, N, f, M)
        uniq, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
        laps = t // C
        endpoint_bits = math.log2(max(len(uniq), 1))
        # bits needed for the largest endpoint (lap + cell)
        need_bits = math.ceil(math.log2(int(t.max()) + 1))
        # find a colliding pair at the most crowded endpoint
        pair = ""
        dup = np.where(cnt > 1)[0]
        if len(dup):
            k = dup[np.argmax(cnt[dup])]
            members = msgs[inv == k][:2]
            tt = int(uniq[k])
            pair = (f"{bits(members[0],n)} and {bits(members[1],n)} -> both end at "
                    f"lap {tt//C}, cell {tt%C} (row {(tt%C)//N}, col {(tt%C)%N}); "
                    f"total messages ending here: {cnt[k]}")
        rows.append((name, 2**n, len(uniq), int(laps.max()), need_bits, int(cnt.max()), pair))
        out.append(f"\n[{name}]")
        out.append(f"  messages              : {2**n}")
        out.append(f"  distinct endpoints    : {len(uniq)}   (lossless needs {2**n})")
        out.append(f"  max lap               : {int(laps.max())}")
        out.append(f"  endpoint bits (lap+cell): {need_bits}  vs message: {n} bit")
        out.append(f"  max messages per endpoint: {int(cnt.max())}")
        if pair: out.append(f"  example collision: {pair}")
    return rows, M, variants

def decode_demo(N, n, out):
    M, variants = make_variants(N)
    name, f = variants[1]   # rule B
    msgs, t = encode_all(n, N, f, M)
    uniq, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    k = int(np.argmax(cnt)); tt = int(uniq[k])
    sols = decode_backward(tt, n, N, f, M, maxstep=1010)
    C = N*N
    out.append(f"\n=== Backward-decoding test: {N}x{N}, n={n}, rule B (most crowded endpoint) ===")
    out.append(f"Receiver is given: lap {tt//C}, cell {tt%C}, length {n}")
    out.append(f"Valid bit strings reaching t=0: {len(sols)}")
    for s in sols[:5]: out.append("  " + "".join(map(str, s)))
    if len(sols) > 5: out.append(f"  ... (+{len(sols)-5} more)")
    out.append("All obey the rule; the receiver cannot tell which was sent.")

if __name__ == "__main__":
    out = []
    allrows = []
    for N, n in [(100, 16), (1000, 20)]:
        rows, _, _ = run(N, n, out); allrows.append((N, n, rows))
    decode_demo(100, 12, out)
    txt = "\n".join(out); print(txt)
    open(sys.argv[1] if len(sys.argv) > 1 else "collision_sim_output.txt", "w").write(txt)
