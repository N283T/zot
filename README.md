# zot

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25615873.svg)](https://doi.org/10.5281/zenodo.25615873)

Clean-room MIT **Entropic Sinkhorn Optimal Transport**, **Gromov-Wasserstein**, and **Fused Gromov-Wasserstein** conformational ensemble & binding-pocket metrics in Zig 0.17.1, with self-contained Apple Metal & NVIDIA CUDA GPU acceleration (zero SDK, zero extra link flags) and pure Lean 4 soundness proofs.

## Features

- **Log-domain stabilized Sinkhorn-Knopp (`src/sinkhorn.zig`)** — operates strictly in log space (`-C / eps`, zero matrix underflow/overflow at small `eps`), matching POT's `ot.bregman.sinkhorn_log`. Computes transport cost `<T, C>`, entropic objective, KL-regularized cost, dual objective, and debiased **Sinkhorn Divergence** `S_eps(mu, nu) = OT_eps(mu, nu) - 0.5 * OT_eps(mu, mu) - 0.5 * OT_eps(nu, nu)`.
- **Entropic Gromov-Wasserstein (`src/gw.zig`)** — Peyré, Cuturi & Solomon (2016, *ICML*) squared-loss GW factorized via `O(n^2 m + n m^2)` matrix multiplications (`constC - 2 * C1 * T * C2^T`, with the factor-of-2 gradient matching POT's `gwggrad`). Supports both symmetric and asymmetric `C1, C2` on CPU FP64, and symmetric matrices on Metal/CUDA GPU FP32.
- **Fused Gromov-Wasserstein (`src/fgw.zig`)** — Vayer et al. (2019/2020) joint structure-and-feature optimal transport `min_{T in Pi(p,q)} (1 - alpha)<M, T> + alpha sum (C1_ik - C2_jl)^2 T_ij T_kl` using the `O(nm(n+m))` tensor-product factorization. Supports:
  - **Entropic PGD (`--solver pgd`, default)** — exact parity with POT `ot.gromov.entropic_fused_gromov_wasserstein2(..., solver="PGD")`, accelerated on Apple Metal GPU FP32, NVIDIA CUDA GPU FP32, and CPU FP64.
  - **Proximal Point (`--solver ppa`)** — Bregman proximal mirror descent (Xu et al. 2019) solving the unregularized FGW objective in stabilized log-domain (`Mr = -grad(T)/reg + log(T)`).
  - **Conditional Gradient (`--solver cg`)** — Frank-Wolfe with exact closed-form quadratic line search and log-domain stabilized Sinkhorn linear oracle.
  - **Exact boundary reductions**: `alpha = 0.0` reduces identically to Sinkhorn OT on `M`; `alpha = 1.0` reduces identically to GW on `(C1, C2)`.
  - **Pocket-friendly point-cloud + batch I/O**: accepts direct matrices (`--c1`, `--c2`, `--m`), 3D point clouds with physicochemical features (`--p1`, `--p2` as `.csv`/`.tsv`/`.npy`/`.jsonl` where cols `0..2` = `(x, y, z)` and cols `3..` = features; optional `--normalize-dist`, `--normalize-feat`, `--feat-metric`), and batch `--pairs <pairs.jsonl>` manifests that reuse a single GPU context and cache parsed clouds.
- **Conformational ensemble & matrix I/O (`src/ensemble.zig`)** — built on [`zbiokit-commons`](https://github.com/N283T/zbiokit-commons). Reads multi-model `.pdb` / `.cif` / `.mmcif` (optionally `.gz` / `.zst` / `.lz4`), `.xtc` and `.dcd` MD trajectories (with optional `--top1`/`--top2` Cα topology selection), `.npy` (f32/f64 C-order), and `.csv`/`.tsv`. Pairwise metrics: proper-rotation Kabsch Cα `rmsd`, rigid-invariant internal distance-matrix vector `dmat`, and `euclidean`.
- **Self-contained Apple Metal & NVIDIA CUDA backends (`src/metal.zig`, `src/cuda.zig`, `src/shaders/ot.{metal,cu}`)** — runtime `dlopen` with shaders compiled from embedded source (`fastMathEnabled = false` on Metal). On CPU-only hosts, compiles cleanly with automatic CPU FP64 fallback. Kernels:
  - `sinkhorn_row_lse` / `sinkhorn_col_lse` (online single-pass log-sum-exp; pre-transposed `Mr_T` for coalesced column reads; `check_every` iterations encoded back-to-back per command buffer with zero per-step matrix round-trips)
  - `sinkhorn_row_err`, `sinkhorn_plan_cost`, `scale_neg_inv_eps`, `transpose_f32`
  - `gw_cost_matmul` (tiled 16×16 GEMM), `gw_cost_combine`, `gw_plan_and_diff`
  - `fgw_cost_combine` (fused PGD/PPA gradient + tensor assembly), `fgw_plan_and_diff`
  - `pairwise_dist_sq`
- **Pure Lean 4 proofs (`proofs/OtSoundness.lean`)** — zero Mathlib, zero `sorry`, zero custom axioms (uses only Lean core `[propext, Classical.choice, Quot.sound]`). Proves 20 theorems over `Rat`:
  - Sinkhorn OT & Divergence: non-negativity of transport plan/cost, exact marginal & total mass conservation, Sinkhorn divergence symmetry & zero-on-diagonal, transpose symmetry.
  - Gromov-Wasserstein: squared-loss non-negativity and relabeling invariance under arbitrary bijections.
  - Fused Gromov-Wasserstein: non-negativity (`fgwLoss_nonneg`), exact boundary reductions (`fgwLoss_alpha_zero`, `fgwLoss_alpha_one`), exact domain-swap symmetry (`fgwLoss_swap_symm`), simultaneous relabeling invariance (`fgwLoss_relabeling_invariant`), convex-combination lower bound (`fgwLoss_lower_bound`: `FGW_alpha(T) >= (1 - alpha) OT*(M) + alpha GW*(C1, C2)`), exact affinity/convexity in `alpha` (`fgwLoss_affine_alpha`, `fgwLoss_convex_alpha`), and monotonicity/antitonicity in `alpha` for fixed coupling `T` (`fgwLoss_mono_alpha`, `fgwLoss_antitone_alpha`).

## Build & Test

Requires Zig 0.17.1.

```bash
zig build -Doptimize=ReleaseFast
zig build test --summary all
zig fmt --check src/ build.zig
zig build -Dtarget=x86_64-linux-gnu
```

Verify Lean 4 proofs (tested with Lean 4.36.0, no Mathlib):

```bash
lean proofs/OtSoundness.lean
```

Run Python oracle verification against [POT](https://pythonot.github.io/) and CPU vs Metal GPU benchmarks:

```bash
uv run --with pot --with numpy --with scipy scripts/verify_zot_oracle.py
```

## CLI Usage

```bash
# Log-domain Sinkhorn OT
zot sinkhorn cost.npy --a weights_a.npy --b weights_b.npy --eps 0.1 --device auto --json

# Debiased Sinkhorn divergence (square ground metric, or pass --c-aa / --c-bb)
zot sinkhorn cost.npy --a mu.npy --b nu.npy --eps 0.1 --divergence --json

# Entropic Gromov-Wasserstein
zot gw dist1.npy dist2.npy --eps 0.1 --emit-plan T.npy --json

# Fused Gromov-Wasserstein from matrices
zot fgw --c1 dist1.npy --c2 dist2.npy --m feat_cost.npy --alpha 0.5 --reg 0.1 --json

# Fused Gromov-Wasserstein from 3D point clouds + physicochemical features
zot fgw --p1 pocket1.csv --p2 pocket2.csv --normalize-dist --alpha 0.5 --reg 0.1 --device auto --json

# Batch Fused Gromov-Wasserstein (reuses single GPU context + caches parsed clouds)
zot fgw --pairs pairs.jsonl --normalize-dist --alpha 0.5 --reg 0.1 --device auto --json

# Conformational ensemble comparison (multi-model PDB/mmCIF or XTC/DCD)
zot ensemble ens1.pdb ens2.pdb --metric rmsd --mode both --divergence --eps 0.5 --json
zot ensemble traj1.xtc traj2.xtc --top1 top1.pdb --top2 top2.pdb --stride 10 --max-frames 500 --mode gw --json
```

### Key Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--device auto\|cuda\|metal\|cpu` | `auto` | Compute backend (`auto` uses GPU above `768×768` cold / `384×384` warm) |
| `--eps F`, `--reg F` | `0.1` | Entropic / proximal regularization parameter `> 0` |
| `--alpha F` | `0.5` | FGW trade-off in `[0, 1]` (`0` = feature OT, `1` = structural GW) |
| `--solver pgd\|ppa\|cg` | `pgd` | FGW solver: entropic PGD, proximal PPA, or Frank-Wolfe CG |
| `--c1` / `--c2` / `--m PATH` | none | FGW intra-domain (`C1`, `C2`) and cross-domain feature (`M`) matrices |
| `--p1` / `--p2 PATH` | none | FGW point-cloud + feature inputs (`.csv`/`.tsv`/`.npy`/`.jsonl`) |
| `--pairs PATH` | none | FGW batch JSONL manifest (`p1`/`p2` or `c1`/`c2`/`m` per line) |
| `--normalize-dist` / `--normalize-feat` | off | Scale `C1`/`C2` (or `M`) by their maximum entries |
| `--feat-metric sqeuclidean\|euclidean` | `sqeuclidean` | Feature cost metric for point-cloud FGW inputs |
| `--max-iter N` | `1000` / `500` | Max outer iterations (Sinkhorn / GW & FGW) |
| `--inner-max-iter N` | `2000` | Max inner Sinkhorn iterations per GW/FGW outer step |
| `--tol F` | `1e-9` | Marginal error (Sinkhorn) or Frobenius delta (GW/FGW) stopping tolerance |
| `--check-every N` | `10` | Iterations per convergence check (batches GPU dispatches per command buffer) |
| `--divergence` | off | Compute Sinkhorn divergence `S_eps(mu, nu)` (reports both `<T, C>` and KL-debiased versions) |
| `--metric rmsd\|dmat\|euclidean` | `rmsd` | Pairwise conformational cost metric |
| `--mode sinkhorn\|gw\|both` | `sinkhorn` | Ensemble comparison method |
| `--emit-plan PATH` | none | Write transport plan matrix (`.npy` or `.csv`) |
| `--json` | off | Emit RFC 8259 JSON summary (or JSONL for `--pairs`) including `elapsed_ms` |

## Verification & Benchmarks

### Oracle Accuracy vs POT (`pot==0.9.7.post1`)

Measured via `scripts/verify_zot_oracle.py`:

- **Sinkhorn CPU FP64 vs `ot.bregman.sinkhorn_log`**: max cost error `1.9e-16` to `2.3e-14`, plan error `2.8e-18` to `9.3e-12` (down to `eps=0.005`).
- **Sinkhorn Metal GPU FP32 vs CPU FP64**: `1.2e-8` to `2.4e-7`.
- **Sinkhorn divergence**: self-divergence `0.00e+00`, symmetry error `5.8e-16`.
- **Entropic GW CPU FP64 vs `ot.gromov.entropic_gromov_wasserstein`**: `gw_dist` error `2.8e-17` to `1.7e-14` (symmetric & asymmetric); relabeling invariance error `4.2e-17`.
- **Entropic GW Metal GPU FP32 vs CPU FP64**: `1.8e-7` to `2.5e-7`.
- **Entropic FGW CPU FP64 vs `ot.gromov.entropic_fused_gromov_wasserstein2`**: `fgw_dist` error `5.6e-17` to `7.3e-15` across `alpha in {0.0, 0.25, 0.5, 0.75, 1.0}` on symmetric matrices, asymmetric matrices, and 3D pocket-like point clouds + 8D features; swap-symmetry error `2.8e-17`.
- **Entropic FGW Metal GPU FP32 vs CPU FP64**: `3.2e-10` to `2.9e-6` across all tested `alpha` values and problem sizes.

### Apple M5 Ultra Benchmark (Sinkhorn `eps=0.1`, 10 iterations, ReleaseFast)

Warm solve times exclude one-time runtime Metal shader compilation (~35–45 ms per fresh process, amortized when reusing `OtContext` via the Zig library API or `zot fgw --pairs`):

| N | CPU FP64 (ms) | Metal FP32 (ms) | Speedup | iters (C/G) | \|cost diff\| |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.96 | 4.99 | 0.19× | 10 / 10 | 1.00e-8 |
| 256 | 3.63 | 4.83 | 0.75× | 10 / 10 | 1.09e-8 |
| 512 | 15.69 | 5.00 | 3.14× | 10 / 10 | 1.50e-8 |
| 1024 | 72.99 | 6.01 | 12.15× | 10 / 10 | 1.73e-8 |
| 2048 | 489.83 | 12.25 | 39.98× | 10 / 10 | 2.33e-8 |

### Apple M5 Ultra Warm Benchmark (FGW `alpha=0.5`, `reg=0.1`, `tol=1e-5`, ReleaseFast)

Measured via `zot fgw --pairs` (single shared `OtContext`, apples-to-apples outer iteration count):

| N | CPU FP64 (ms) | Metal FP32 (ms) | Speedup | iters (C/G) | \|fgw diff\| |
|---:|---:|---:|---:|---:|---:|
| 128 | 10.01 | 3.13 | 3.20× | 3 / 3 | 1.51e-10 |
| 512 | 345.13 | 5.72 | 60.38× | 2 / 2 | 7.89e-10 |
| 1024 | 2590.64 | 20.87 | 124.13× | 2 / 2 | 3.16e-09 |

## Scientific Caveats & Limitations

- **Entropic regularization bias**: Sinkhorn solves an entropy-regularized proxy rather than exact linear-program Earth Mover's Distance. Larger `eps` blurs the coupling and increases `OT_eps(mu, mu) > 0`; use `--divergence` (specifically `divergence_kl`, the Feydy et al. 2019 KL-debiased divergence) to remove self-transport bias, while keeping in mind that the `<T, C>`-based `S_eps` can become slightly negative for large `eps`.
- **GW / FGW non-convexity & scale sensitivity**: Both GW and FGW objectives are non-convex (quadratic assignment-like). Projected gradient descent (`pgd`), proximal point (`ppa`), and Frank-Wolfe (`cg`) initialized from `p q^T` can converge to local optima and are sensitive to `alpha`, `reg`, and relative scaling between `C1, C2` (squared distance mismatch) and `M` (feature cost). Use `--normalize-dist` / `--normalize-feat` when comparing heterogeneous coordinate and feature scales, and check sensitivity across `alpha` and `reg`. Note that `cg` uses a log-domain Sinkhorn linear oracle (rather than an exact network-simplex LP) and converges toward exact CG as `reg -> 0`.
- **Quadratic memory & compute in ensemble size**: Cost matrices require `O(M^2)` memory (`M` = number of frames or pocket points). For very large MD trajectories (e.g. `M > 10^4`), subsample first using `--stride` / `--max-frames` or cluster representatives externally.
- **GPU FP32 precision & startup cost**: Metal and CUDA kernels run in FP32 (`fastMathEnabled = false` on Metal), which is accurate to `~1e-7`–`1e-6` for well-conditioned problems (inner GPU Sinkhorn tolerance floors at `1e-6` to prevent FP32 ULP stagnation). Use `--device cpu` for strict FP64 convergence (`tol < 1e-6`) or tiny single-shot inputs where runtime shader compilation (~40 ms) dominates wall-clock latency.
- **GW / FGW GPU scope**: The Metal and CUDA GW/FGW paths accelerate symmetric `C1, C2` matrices (`pgd` and `ppa`); asymmetric matrices and `cg` fall back cleanly to CPU FP64.

## License

MIT — Copyright (c) 2026 N283T. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
