"""Canterbury corpus text files (data/): whole files and short packets (packet and whole-file tables).
Usage: python3 exp_text.py   (needs the 'zstandard' package for the zstd column)"""
import math, zlib, bz2, lzma, sys, os
from walks import *
try:
    import zstandard
except ImportError:
    zstandard = None

HERE = os.path.dirname(os.path.abspath(__file__))
def load(name): return open(os.path.join(HERE, "data", name), "rb").read()

SCALE = 16; L = 1 << SCALE

def quantise(counts):
    """Integer frequencies summing to L, every symbol >= 1 (largest-remainder rounding)."""
    tot = sum(counts); raw = [c * (L - len(counts)) / tot for c in counts]
    f = [1 + int(r) for r in raw]
    rest = L - sum(f)
    for a in sorted(range(len(counts)), key=lambda a: -(raw[a] - int(raw[a])))[:rest]: f[a] += 1
    assert sum(f) == L and min(f) >= 1
    return f

def order0(data):
    c = [0] * 256
    for b in data: c[b] += 1
    return LabelledRow(quantise(c))

def order1(data):
    c = [[0] * 256 for _ in range(256)]
    for a, b in zip(data, data[1:]): c[a][b] += 1
    rows = [LabelledRow(quantise(c[a])) if sum(c[a]) else None for a in range(256)]
    flat = order0(data)
    rows = [r if r is not None else flat for r in rows]
    return rows, flat

def ctx1(rows, first):
    return lambda i, x: first if i == 0 else rows[x[i - 1]]

def info(x, row_for):
    return -sum(math.log2(row_for(i, x).f[a] / L) for i, a in enumerate(x))

def emp_entropy(data, order):
    from collections import Counter
    if order == 0:
        c = Counter(data); n = len(data)
        return -sum(v * math.log2(v / n) for v in c.values()) / n
    pair = Counter(zip(data, data[1:])); single = Counter(data[:-1])
    return -sum(v * math.log2(v / single[a]) for (a, b), v in pair.items()) / (len(data) - 1)

def whole_files():
    print("== Table: whole files, semi-static models, bits per byte (+model: type counts sent enumeratively) ==")
    print("file | bytes | H0 | walk order-0 | walk o0 +model | H1 | walk order-1 | walk o1 +model | walk1 - I_Q (bits) | gzip -9 | bzip2 -9 | xz -9e | zstd -19")
    for name in ("alice29.txt", "asyoulik.txt", "lcet10.txt", "plrabn12.txt"):
        d = load(name); x = list(d); n = len(x)
        r0 = order0(d); rows, flat = order1(d)
        s0 = lw_encode(x, L, static(r0)); s1 = lw_encode(x, L, ctx1(rows, flat))
        assert lw_decode(s1, n, ctx1(rows, flat))[0] == x
        I1 = info(x, ctx1(rows, flat))
        # model cost: the counts (type) of each context, described by enumerating compositions
        c0 = [0] * 256
        for b in d: c0[b] += 1
        cost0 = log2_binom(n + 255, 255)
        cctx = [0] * 256
        for b in d[:-1]: cctx[b] += 1
        cost1 = 16 + log2_binom(n - 1 + 255, 255) + sum(log2_binom(m + 255, 255) for m in cctx if m)
        gz = len(zlib.compress(d, 9)); bz = len(bz2.compress(d, 9)); xz = len(lzma.compress(d, preset=9 | lzma.PRESET_EXTREME))
        zs = len(zstandard.ZstdCompressor(level=19).compress(d)) if zstandard else float("nan")
        bpb = lambda bits: bits / n
        print(f"{name} | {n} | {emp_entropy(d,0):.3f} | {bpb(ell(s0)):.3f} | {bpb(ell(s0)+cost0):.3f} | {emp_entropy(d,1):.3f} | {bpb(ell(s1)):.3f} | {bpb(ell(s1)+cost1):.3f} | "
              f"{ell(s1) - I1:.1f} | {bpb(8*gz):.3f} | {bpb(8*bz):.3f} | {bpb(8*xz):.3f} | {bpb(8*zs):.3f}")
        sys.stdout.flush()

def packets():
    train = load("lcet10.txt") + load("plrabn12.txt")
    test = load("alice29.txt") + load("asyoulik.txt")
    rows, flat = order1(train); model = ctx1(rows, flat)
    rows_r = [LabelledRow(r.f, "random", 100 + a) for a, r in enumerate(rows)]
    model_r = ctx1(rows_r, LabelledRow(flat.f, "random", 99))
    zdict = train[-32768:]
    zd = None
    if zstandard:
        samples = [train[i:i + 512] for i in range(0, len(train), 512)]
        zd = zstandard.train_dictionary(16384, samples)
        zc = zstandard.ZstdCompressor(level=19, dict_data=zd, write_checksum=False,
                                      write_content_size=False, write_dict_id=False)
    print("\n== Table: packets of B bytes, order-1 model trained on lcet10+plrabn12, test alice29+asyoulik, bits per byte ==")
    print("B | packets | I_Q (ideal) | walk s0=0 | walk s0=0 random labels | walk s0=L | arithmetic 1:1 | rANS 32-bit | rANS 32-bit min. flush | Huffman (order-1, no framing) | deflate+dict | zstd+dict")
    hl = [huffman_lengths(r.f) for r in rows]; hl_first = huffman_lengths(flat.f)
    for B in (16, 32, 64, 128, 256, 1024):
        tot = {k: 0 for k in ("I", "w0", "wr", "wL", "ar", "r32", "rmin", "huf", "zl", "zs")}; nbytes = 0; npk = 0
        for i in range(0, len(test) - B + 1, B):
            pk = test[i:i + B]; x = list(pk); nbytes += B; npk += 1
            tot["I"] += info(x, model)
            s = lw_encode(x, 0, model); tot["w0"] += ell(s)
            if npk <= 50: assert lw_decode(s, B, model)[0] == x
            sr = lw_encode(x, 0, model_r); tot["wr"] += ell(sr)
            if npk <= 50: assert lw_decode(sr, B, model_r)[0] == x
            tot["wL"] += ell(lw_encode(x, L, model))
            tot["ar"] += arith_one_to_one_len(x, model)
            tot["r32"] += 8 * len(rans32_encode(x, model, SCALE))
            mb = rans32_encode_min(x, model, SCALE); tot["rmin"] += len(mb)
            if npk <= 50: assert rans32_decode_min(mb, B, model, SCALE) == x
            tot["huf"] += hl_first[x[0]] + sum(hl[x[j - 1]][x[j]] for j in range(1, B))
            c = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY, zdict)
            tot["zl"] += 8 * len(c.compress(pk) + c.flush())
            if zd: tot["zs"] += 8 * len(zc.compress(pk))
        f = lambda k: tot[k] / nbytes
        print(f"{B} | {npk} | {f('I'):.3f} | {f('w0'):.3f} | {f('wr'):.3f} | {f('wL'):.3f} | {f('ar'):.3f} | {f('r32'):.3f} | {f('rmin'):.3f} | {f('huf'):.3f} | {f('zl'):.3f} | {f('zs') if zd else float('nan'):.3f}")
        sys.stdout.flush()

if __name__ == "__main__":
    packets()
    whole_files()
