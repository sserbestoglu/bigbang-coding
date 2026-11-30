import math, time
from lstar import *
print("binary: L*_n - nH + 0.5 log2 n  vs predicted constant")
for f0, f1 in [(3584, 512), (700, 300)]:
    p = [f0 / (f0 + f1), f1 / (f0 + f1)]; H, V = entropy_var(p); d = math.log2(f0 / f1)
    print(f"p1={f1}/{f0+f1}: predicted {lstar_const(p, d):.5f}")
    for n in [16, 64, 256, 1024, 4096, 16384, 65536]:
        t = time.time(); Ls = lstar_binary(f0, f1, n)
        print(f"  n={n:6d} L*={Ls:.5f} delta={Ls - n*H + 0.5*math.log2(n):.5f}  ({time.time()-t:.1f}s)", flush=True)
