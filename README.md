# Code and data for "The One-to-One Redundancy of Unbounded Asymmetric Numeral Systems and the Value of Knowing the Block Length"

Author: Sinan Serbestoğlu (ORCID 0009-0006-2642-4786).

All coders are pure Python 3 with exact integer arithmetic. All random seeds are fixed. One command reproduces every table and figure of the paper:

```sh
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` first runs the correctness tests, then every experiment, and overwrites the `*_output.txt` files. The committed `*_output.txt` files are the outputs reported in the paper. Run times depend on the machine; all other numbers are deterministic. Total run time on one laptop core is a few hours, dominated by `exp_synthetic.py`, `markov_exp.py` and `constant/finite_n.py`.

## Top level: coders and main experiments

| File | What it does | Paper |
|---|---|---|
| `walks.py` | All coders: labeled-row (multiplicative) coder with any labeling and causal context models (rANS = sequential labeling), Pascal code, multinomial code, exact one-to-one arithmetic coding, 32-bit byte-renormalized rANS (4-byte and minimal flush), static Huffman code lengths | all sections |
| `test_walks.py` | Exhaustive correctness tests (bijectivity, losslessness, ordering by probability, minimal termination) | - |
| `walk_codes.py` | Sandwich check at n = 10 000 and stress test over 12 configurations | Sandwich table |
| `exp_synthetic.py` | Binary and 4-ary memoryless sources: exact one-to-one optimum L* and coder excess | Binary and 4-letter tables, excess figure |
| `markov_exp.py` | Markov chains A-E: exact L*, coder excess, varentropy rate (also writes `results.npy`, `excess.png`) | Markov table and figure |
| `exp_text.py` | Canterbury corpus: short packets and whole files, vs arithmetic coding, Huffman, rANS, deflate, zstd, gzip, bzip2, xz | Packet and whole-file tables |
| `exp_bitmaps.py` | Binary images from scikit-image (`page`, `horse`) in blocks, model cost included | Binary-image table |
| `exp_runtime.py` | Encode + decode time versus n | Complexity subsection |
| `collision_sim.py` | Additive walks on a fixed random 1000x1000 / 100x100 table, all 2^20 / 2^16 messages | Collision table (appendix) |

## `constant/`: the constant term

| File | What it does | Output |
|---|---|---|
| `lam.py` | Effective log-state lambda(s0) with a rigorous bracket, backward sweep | (library) |
| `run_lam.py` | lambda(s0) for the rows of the paper, M = 2^12 L, 2^14 L, 2^16 L | console |
| `lstar.py`, `run_lstar.py`, `run_lstar2.py` | Exact L*_n (binary up to n = 2^16, 3- and 4-letter by types) versus the predicted limit | `lstar_output.txt`, `lstar2_output.txt` |
| `finite_n.py` | Variance-reduced E l(s_n): walk up to tau_M, exact average of the late phase, control variate | `finite_n_output.txt` (constant table) |
| `dyadic.py` | p = (2/3, 1/3): the non-lattice condition fails and the constant oscillates | `dyadic_output.txt` |
| `lam_vs_L.py` | lambda(0) and lambda(L) versus L, random versus contiguous rows | `lam_vs_L_output.txt` |
| `best_labeling.py` | Exhaustive search over binary labelings | `best_labeling_output.txt` |
| `window.py` | Non-asymptotic window for E l - nh with exact tails | `window_output.txt` |

## `converse/`: the value of knowing the block length

`converse_num.py` computes exactly, for windows of block lengths, the optimum of length-free codes (codes injective on all finite strings) against the average of the one-to-one optima, checks the window lower bound, checks injectivity of the labeled-row coder on A^* for s0 >= L, and estimates rANS on the same windows. Output: `converse_num_output.txt` (length-free table).

## `levelcode/`: the level code

| File | What it does | Output |
|---|---|---|
| `levelcoder.py` | The level code (encode, decode, exact expected length under the grid model). Uses `python-flint` for polynomial products if installed, pure Python otherwise | (library) |
| `test_levelcoder.py` | Exhaustive bijectivity and level order, byte round trips, E l = L* by brute force, fallback check | - |
| `bench_synthetic.py` | 4-letter source: excess over the exact L* for several grid steps | `bench_synthetic_output.txt` (level-code synthetic table) |
| `bench_text.py` | Canterbury packets of 16..1024 bytes, order-0 model, vs labeled-row coder, one-to-one arithmetic coding, rANS | `bench_text_output.txt` (level-code text table) |

## Data

`data/` holds four files of the Canterbury corpus (alice29.txt, asyoulik.txt, lcet10.txt, plrabn12.txt), byte-identical to the originals (sizes 152089, 125179, 426754, 481861; check with `md5sum -c data/MD5SUMS` from the repository root). They are redistributed unchanged for reproducibility; the Canterbury corpus is available from its maintainers at the University of Canterbury.

## Seeds

`exp_synthetic.py` uses `random.Random(2026)`, labelings use fixed seeds 1-4, `collision_sim.py` uses `numpy.random.default_rng(12345)`, `exp_runtime.py` uses `random.Random(7)`; the scripts in `constant/`, `converse/` and `levelcode/` fix their seeds at the top.

## License

Code: MIT License (see `LICENSE`). The files in `data/` are not covered by this license.
