import math
from lstar import *
f0, f1 = 3584, 512; p = [7/8, 1/8]; H, V = entropy_var(p)
print("bin 1/8 predicted", lstar_const(p, math.log2(7)))
for n in [2**18, 2**20]:
    print(n, lstar_binary(f0, f1, n) - n*H + .5*math.log2(n), flush=True)
for f in ([2048, 1024, 614, 410], [1, 2, 3]):
    F = sum(f); p = [x/F for x in f]; H, V = entropy_var(p)
    print(f, "non-lattice predicted", lstar_const(p, None))
    for n in ([16, 32, 64, 128] if len(f) == 4 else [16, 64, 256, 512, 1024]):
        print(" ", n, lstar_types(f, n) - n*H + .5*math.log2(n), flush=True)
