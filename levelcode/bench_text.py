"""Canterbury text packets, order-0 (i.i.d.) byte model trained on lcet10+plrabn12, tested on
alice29+asyoulik.  Bits per packet, averaged over all packets; times are per packet, encode+decode,
pure Python on one core."""
import sys, os, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, "..")
sys.path.insert(0, HERE); sys.path.insert(0, CODE)
from levelcoder import LevelCoder, grid_weights, grid_model, ell
from walks import LabelledRow, lw_encode, lw_decode, static, arith_one_to_one_len, rans32_encode_min, rans32_decode_min

def load(nm): return open(os.path.join(CODE, "data", nm), "rb").read()
SCALE = 16; L = 1 << SCALE
def quantise(counts):
    tot = sum(counts); raw = [c * (L - len(counts)) / tot for c in counts]
    f = [1 + int(r) for r in raw]; rest = L - sum(f)
    for a in sorted(range(len(counts)), key=lambda a: -(raw[a] - int(raw[a])))[:rest]: f[a] += 1
    return f
train = load("lcet10.txt") + load("plrabn12.txt"); test = load("alice29.txt") + load("asyoulik.txt")
cnt = [0] * 256
for b in train: cnt[b] += 1
f = quantise(cnt); p = [a / L for a in f]; row = LabelledRow(f); model = static(row)
H = -sum(q * math.log2(q) for q in p)
DELTAS = [0.125, 0.0625]
def D(p, q): return sum(a * math.log2(a / b) for a, b in zip(p, q))
maxpk = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9
print("order-0 model, L = 2^16 frequencies; columns are bits per PACKET (mean over test packets)")
print("B | packets | I_Q | LW s0=0 | arith 1:1 | rANS32 min flush | " +
      " | ".join(f"level d=1/{int(1/d)}" for d in DELTAS) +
      " | level - arith | E_model[L*(grid)] - nH | build s | ms/pkt LW | ms/pkt rANS | ms/pkt level")
for B in (16, 32, 64, 128, 256, 512, 1024):
    pk = [list(test[i:i + B]) for i in range(0, len(test) - B + 1, B)][:maxpk]
    coders = []
    t0 = time.time()
    for d in DELTAS: coders.append(LevelCoder(B, grid_weights(p, d)))
    build = (time.time() - t0) / len(DELTAS)
    tot = dict(I=0, lw=0, ar=0, rm=0); lev = [0] * len(DELTAS)
    tl = tr = tv = 0.0
    for x in pk:
        tot["I"] += -sum(math.log2(p[a]) for a in x)
        t = time.time(); s = lw_encode(x, 0, model); assert lw_decode(s, B, model)[0] == x; tl += time.time() - t
        tot["lw"] += ell(s)
        tot["ar"] += arith_one_to_one_len(x, model)
        t = time.time(); bits = rans32_encode_min(x, model, SCALE); assert rans32_decode_min(bits, B, model, SCALE) == x; tr += time.time() - t
        tot["rm"] += len(bits)
        for k, c in enumerate(coders):
            t = time.time(); nu = c.encode(x); assert c.decode(nu) == x
            if k == 0: tv += time.time() - t
            lev[k] += ell(nu)
    P = len(pk); g = lambda v: v / P
    Lg = coders[0].expected_len_grid(DELTAS[0])
    Hg = -B * sum(q * math.log2(q) for q in grid_model(coders[0].e, DELTAS[0]))
    print(f"{B} | {P} | {g(tot['I']):.2f} | {g(tot['lw']):.2f} | {g(tot['ar']):.2f} | {g(tot['rm']):.2f} | " +
          " | ".join(f"{g(v):.2f}" for v in lev) +
          f" | {g(lev[0]-tot['ar']):+.2f} | {Lg - Hg:+.2f} | {build:.2f} | {1e3*tl/P:.2f} | {1e3*tr/P:.2f} | {1e3*tv/P:.1f}")
    sys.stdout.flush()
print(f"nD(p||p^) per byte: d=1/8 {D(p, grid_model(grid_weights(p,0.125),0.125)):.2e}, d=1/16 {D(p, grid_model(grid_weights(p,0.0625),0.0625)):.2e}")
