"""Binary images (scikit-image sample data: 'page' thresholded with Otsu, 'horse'), coded in
blocks of n pixels (binary-image table). Model costs are included: the global count of ones,
and for the context model the context totals and the count of ones per context. Usage: python3 exp_bitmaps.py   (needs scikit-image, zstandard)"""
import math, sys
import numpy as np
from walks import *
try:
    import zstandard
except ImportError:
    zstandard = None
import skimage.data, skimage.filters

def images():
    page = skimage.data.page(); page_bits = (page < skimage.filters.threshold_otsu(page))  # dark ink = 1
    horse = ~skimage.data.horse()  # horse silhouette = 1
    return {"page (191x384)": page_bits.astype(np.uint8), "horse (328x400)": horse.astype(np.uint8)}

def run():
    print("== Table: binary images, blocks of n pixels (row-major), bits per pixel, model cost included ==")
    print("image | p1 | n | Pascal (no parameters) | walk s0=0, global p | arithmetic, global p | walk s0=0, 2-pixel context | zstd-19 per block")
    for name, img in images().items():
        H_, W_ = img.shape; bits = img.flatten().tolist()
        if sum(bits) > len(bits) / 2: bits = [1 - b for b in bits]
        p1 = sum(bits) / len(bits)
        Lq = 4096; f1 = max(1, round(p1 * Lq)); row = LabelledRow([Lq - f1, f1], "sequential")
        # 2-pixel context (left, up) with counts from the whole image, quantised to L = 4096
        cnt = [[1, 1] for _ in range(4)]
        def ctx_of(k):
            r, c = divmod(k, W_)
            left = bits[k - 1] if c > 0 else 0; up = bits[k - W_] if r > 0 else 0
            return 2 * left + up
        for k, b in enumerate(bits): cnt[ctx_of(k)][b] += 1
        rows = []
        for c0, c1 in cnt:
            g1 = min(Lq - 1, max(1, round(c1 / (c0 + c1) * Lq))); rows.append(LabelledRow([Lq - g1, g1]))
        N = len(bits)
        cost_glob = math.log2(N + 1)
        ctxN = [c0 + c1 - 2 for c0, c1 in cnt]
        cost_ctx = log2_binom(N + 3, 3) + sum(math.log2(m + 1) for m in ctxN)
        for n in (64, 256, 1024, 4096):
            tot = {"pas": 0, "w": 0, "ar": 0, "wc": 0, "zs": 0}; npix = 0
            for start in range(0, len(bits) - n + 1, n):
                x = bits[start:start + n]; npix += n
                tot["pas"] += ell(pascal_encode(x))
                tot["w"] += ell(lw_encode(x, 0, static(row)))
                tot["ar"] += arith_one_to_one_len(x, static(row))
                ctxf = lambda i, xx, s=start: rows[ctx_of(s + i)]
                tot["wc"] += ell(lw_encode(x, 0, ctxf))
                if zstandard:
                    packed = np.packbits(np.array(x, dtype=np.uint8)).tobytes()
                    tot["zs"] += 8 * len(zstandard.ZstdCompressor(level=19, write_checksum=False,
                                    write_content_size=False).compress(packed))
            tot["w"] += cost_glob; tot["ar"] += cost_glob; tot["wc"] += cost_ctx
            f = lambda k: tot[k] / npix
            print(f"{name} | {p1:.3f} | {n} | {f('pas'):.4f} | {f('w'):.4f} | {f('ar'):.4f} | {f('wc'):.4f} | {f('zs'):.4f}")
            sys.stdout.flush()

if __name__ == "__main__":
    run()
