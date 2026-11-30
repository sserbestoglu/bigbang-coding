"""Dyadic-ratio example p=(2/3,1/3) (f0/f1 = 2): condition (E) fails, the excess oscillates (observed only)."""
import math
from finite_n import run
run("bin 1/3 (dyadic ratio)", [1024, 512], "random", 0, [64, 65, 66, 67, 128, 129, 130, 256, 257, 512, 1024, 1025, 1026, 1027])
