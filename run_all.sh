#!/bin/sh
# Reproduces every table and figure of the paper. All random seeds are fixed inside the scripts.
# Run time on one laptop core: a few hours (dominated by exp_synthetic.py, markov_exp.py, constant/finite_n.py).
set -e
cd "$(dirname "$0")"
python3 test_walks.py
python3 levelcode/test_levelcoder.py
python3 collision_sim.py collision_sim_output.txt > /dev/null
python3 walk_codes.py    > walk_codes_output.txt
python3 exp_synthetic.py > exp_synthetic_output.txt
python3 exp_text.py      > exp_text_output.txt
python3 exp_bitmaps.py   > exp_bitmaps_output.txt
python3 exp_runtime.py   > exp_runtime_output.txt
python3 markov_exp.py    # writes markov_exp_output.txt, results.npy, excess.png
(cd converse && python3 converse_num.py > /dev/null)   # writes converse_num_output.txt
(cd levelcode && python3 bench_synthetic.py 20000 > bench_synthetic_output.txt)
(cd levelcode && python3 bench_text.py > bench_text_output.txt)
(cd constant && python3 run_lstar.py  > lstar_output.txt)
(cd constant && python3 run_lstar2.py > lstar2_output.txt)
(cd constant && python3 finite_n.py   > finite_n_output.txt)
(cd constant && python3 dyadic.py     > dyadic_output.txt)
(cd constant && python3 lam_vs_L.py   > lam_vs_L_output.txt)
(cd constant && python3 best_labeling.py > best_labeling_output.txt)
(cd constant && python3 window.py     > window_output.txt)
echo "done; see *_output.txt"
