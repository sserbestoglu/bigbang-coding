"""Synthetic sources: binary i.i.d., 4-ary i.i.d., binary Markov (exact). Binary, 4-ary and Markov tables.
Usage: python3 exp_synthetic.py   (seed fixed; about 10 minutes)"""
import math, random, itertools, statistics, sys
from walks import *

def H(ps): return -sum(p * math.log2(p) for p in ps if p > 0)

def binary_table(p_num, L, ns, T, rng):
    f1 = p_num; f0 = L - f1; p = f1 / L
    seq, rnd = LabelledRow([f0, f1], "sequential"), LabelledRow([f0, f1], "random", 1)
    print(f"\n== Binary i.i.d., p1 = {f1}/{L}, {T} samples per n ==")
    print("n | nH | L* exact | Pascal (MC) | LW s0=0 random | LW s0=0 seq | LW s0=L seq | arithmetic | gap(best LW)-0.5log2n +- 95%CI")
    for n in ns:
        Ls = MultinomialWalk_binary_opt(n, p)
        acc = {k: [] for k in ("pas", "r0", "s0", "sL", "ar")}
        for _ in range(T):
            x = [1 if rng.random() < p else 0 for _ in range(n)]
            acc["pas"].append(ell(pascal_encode(x)))
            acc["r0"].append(ell(lw_encode(x, 0, static(rnd))))
            acc["s0"].append(ell(lw_encode(x, 0, static(seq))))
            acc["sL"].append(ell(lw_encode(x, L, static(seq))))
            acc["ar"].append(arith_one_to_one_len(x, static(seq)))
        m = {k: statistics.fmean(v) for k, v in acc.items()}
        d = [a - b for a, b in zip(acc["r0"], acc["pas"])]          # paired difference
        ci = 1.96 * statistics.stdev(d) / math.sqrt(T)
        gap = statistics.fmean(d) + (m["pas"] - Ls) * 0  # use paired estimate of gap to Pascal = L*
        print(f"{n} | {n*H([p,1-p]):.2f} | {Ls:.2f} | {m['pas']:.2f} | {m['r0']:.2f} | {m['s0']:.2f} | "
              f"{m['sL']:.2f} | {m['ar']:.2f} | {gap - 0.5*math.log2(n):+.2f} +- {ci:.2f}")
        sys.stdout.flush()

def MultinomialWalk_binary_opt(n, p):
    E, R = 0.0, 0
    for w in range(n + 1):
        c = math.comb(n, w)
        lp = (math.lgamma(n + 1) - math.lgamma(w + 1) - math.lgamma(n - w + 1)
              + w * math.log(p) + (n - w) * math.log(1 - p))
        E += math.exp(lp) * (sum_floor_log2(R + 1, R + c) / c); R += c
    return E

def mary_table(freqs, ns, T, rng):
    L = sum(freqs); ps = [f / L for f in freqs]
    seq, rnd = LabelledRow(freqs, "sequential"), LabelledRow(freqs, "random", 1)
    print(f"\n== 4-ary i.i.d., P = {freqs}/{L}, {T} samples per n ==")
    print("n | nH | L* exact (multinomial walk) | multinomial walk (MC) | LW s0=0 random | LW s0=L seq | arithmetic | gap(best LW)-0.5log2n +- 95%CI")
    for n in ns:
        mw = MultinomialWalk(n, freqs); Ls = mw.expected_len()
        acc = {k: [] for k in ("mw", "r0", "sL", "ar")}
        for _ in range(T):
            x = rng.choices(range(len(freqs)), weights=freqs, k=n)
            acc["mw"].append(ell(mw.encode(x)))
            acc["r0"].append(ell(lw_encode(x, 0, static(rnd))))
            acc["sL"].append(ell(lw_encode(x, L, static(seq))))
            acc["ar"].append(arith_one_to_one_len(x, static(seq)))
        m = {k: statistics.fmean(v) for k, v in acc.items()}
        d = [a - b for a, b in zip(acc["r0"], acc["mw"])]
        ci = 1.96 * statistics.stdev(d) / math.sqrt(T)
        print(f"{n} | {n*H(ps):.2f} | {Ls:.2f} | {m['mw']:.2f} | {m['r0']:.2f} | {m['sL']:.2f} | {m['ar']:.2f} | "
              f"{statistics.fmean(d) - 0.5*math.log2(n):+.2f} +- {ci:.2f}")
        sys.stdout.flush()

def markov_table(ns):
    # P(1|0) = 0.1, P(1|1) = 0.6, stationary start P(1) = 0.2; all exactly representable with L = 1000
    first = [800, 200]; t0 = [900, 100]; t1 = [400, 600]
    rows_r = {"f": LabelledRow(first, "random", 1), 0: LabelledRow(t0, "random", 2), 1: LabelledRow(t1, "random", 3)}
    rows_s = {"f": LabelledRow(first), 0: LabelledRow(t0), 1: LabelledRow(t1)}
    ctx = lambda rows: (lambda i, x: rows["f"] if i == 0 else rows[x[i - 1]])
    cr, cs = ctx(rows_r), ctx(rows_s)
    print("\n== Binary Markov source (exact enumeration of all 2^n sequences) ==")
    print("n | H(X^n) | L* exact | LW s0=0 random | LW s0=L seq | arithmetic | gap(LW s0=0)-0.5log2n")
    for n in ns:
        probs, l_r, l_s, l_a = [], [], [], []
        for x in itertools.product((0, 1), repeat=n):
            x = list(x)
            P = first[x[0]] / 1000
            for i in range(1, n): P *= (t0 if x[i - 1] == 0 else t1)[x[i]] / 1000
            probs.append(P)
            l_r.append(ell(lw_encode(x, 0, cr))); l_s.append(ell(lw_encode(x, 1000, cs)))
            l_a.append(arith_one_to_one_len(x, cs))
        Hn = -sum(P * math.log2(P) for P in probs)
        Ls = sum(P * (r.bit_length() - 1) for r, P in enumerate(sorted(probs, reverse=True), start=1))
        E = lambda ls: sum(P * l for P, l in zip(probs, ls))
        print(f"{n} | {Hn:.3f} | {Ls:.3f} | {E(l_r):.3f} | {E(l_s):.3f} | {E(l_a):.3f} | {E(l_r)-Ls-0.5*math.log2(n):+.3f}")
        sys.stdout.flush()

if __name__ == "__main__":
    rng = random.Random(2026)
    binary_table(512, 4096, [16, 32, 64, 128, 256, 512, 1024, 2048, 4096], 4000, rng)
    binary_table(300, 1000, [16, 64, 256, 1024, 4096], 4000, rng)
    mary_table([2048, 1024, 614, 410], [8, 16, 32, 64, 128], 3000, rng)
    markov_table([6, 8, 10, 12, 14, 16, 18])
