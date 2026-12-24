# zot

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25615873.svg)](https://doi.org/10.5281/zenodo.25615873)

Clean-room MIT **Entropic Sinkhorn Optimal Transport** and **Gromov-Wasserstein** conformational ensemble metrics in Zig 0.17.1, with self-contained Apple Metal GPU acceleration (zero Xcode SDK, zero extra link flags) and pure Lean 4 soundness proofs.

## Features

- **Log-domain stabilized Sinkhorn-Knopp (`src/sinkhorn.zig`)** — operates strictly in log space (`-C / eps`, zero matrix underflow/overflow at small `eps`), matching POT's `ot.bregman.sinkhorn_log`. Computes transport cost `<T, C>`, entropic objective, KL-regularized cost, dual objective, and debiased **Sinkhorn Divergence** `S_eps(mu, nu) = OT_eps(mu, nu) - 0.5 * OT_eps(mu, mu) - 0.5 * OT_eps(nu, nu)`.
- **Entropic Gromov-Wasserstein (`src/gw.zig`)** — Peyré, Cuturi & Solomon (2016, *ICML*) squared-loss GW factorized via `O(n^2 m + n m^2)` matrix multiplications (`constC - 2 * C1 * T * C2^T`, with the factor-of-2 gradient matching POT's `gwggrad`). Supports both symmetric and asymmetric `C1, C2` on CPU FP64, and symmetric matrices on Metal GPU FP32.
- **Conformational ensemble & matrix I/O (`src/ensemble.zig`)** — built on [`zbiokit-commons`](https://github.com/N283T/zbiokit-commons). Reads multi-model `.pdb` / `.cif` / `.mmcif` (optionally `.gz` / `.zst` / `.lz4`), `.xtc` and `.dcd` MD trajectories (with optional `--top1`/`--top2` Cα topology selection), `.npy` (f32/f64 C-order), and `.csv`/`.tsv`. Pairwise metrics: proper-rotation Kabsch Cα `rmsd`, rigid-invariant internal distance-matrix vector `dmat`, and `euclidean`.
- **Self-contained Apple Metal backend (`src/metal.zig`, `src/shaders/ot.metal`)** — runtime `dlopen` of `libobjc.A.dylib`, `Foundation.framework`, and `Metal.framework` with MSL compiled from embedded source (`fastMathEnabled = false`). On Linux/x86_64, compiles cleanly with automatic CPU FP64 fallback. Kernels:
  - `sinkhorn_row_lse` / `sinkhorn_col_lse` (online single-pass log-sum-exp; pre-transposed `Mr_T` for coalesced column reads; `check_every` iterations encoded back-to-back per command buffer with zero per-step matrix round-trips)
  - `sinkhorn_row_err`, `sinkhorn_plan_cost`, `scale_neg_inv_eps`, `transpose_f32`
  - `gw_cost_matmul` (tiled 16×16 GEMM), `gw_cost_combine`, `gw_plan_and_diff`
  - `pairwise_dist_sq`
- **Pure Lean 4 proofs (`proofs/OtSoundness.lean`)** — zero Mathlib, zero `sorry`, zero custom axioms (uses only Lean core `[propext, Classical.choice, Quot.sound]`). Proves non-negativity of transport plan/cost, marginal & total mass conservation, Sinkhorn divergence symmetry & zero-on-diagonal, transpose symmetry, and GW squared-loss relabeling invariance over `Rat`.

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

# Conformational ensemble comparison (multi-model PDB/mmCIF or XTC/DCD)
zot ensemble ens1.pdb ens2.pdb --metric rmsd --mode both --divergence --eps 0.5 --json
zot ensemble traj1.xtc traj2.xtc --top1 top1.pdb --top2 top2.pdb --stride 10 --max-frames 500 --mode gw --json
```

### Key Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--device auto\|metal\|cpu` | `auto` | Compute backend (`auto` uses Metal above `768×768` cold / `384×384` warm) |
| `--eps F` | `0.1` | Entropic regularization parameter `> 0` |
| `--max-iter N` | `1000` / `500` | Max outer iterations (Sinkhorn / GW) |
| `--tol F` | `1e-9` | Marginal error (Sinkhorn) or Frobenius delta (GW) stopping tolerance |
| `--check-every N` | `10` | Iterations per convergence check (batches GPU dispatches per command buffer) |
| `--divergence` | off | Compute Sinkhorn divergence `S_eps(mu, nu)` (reports both `<T, C>` and KL-debiased versions) |
| `--metric rmsd\|dmat\|euclidean` | `rmsd` | Pairwise conformational cost metric |
| `--mode sinkhorn\|gw\|both` | `sinkhorn` | Ensemble comparison method |
| `--emit-plan PATH` | none | Write transport plan matrix (`.npy` or `.csv`) |
| `--json` | off | Emit RFC 8259 JSON summary including `elapsed_ms` |

## Verification & Benchmarks

### Oracle Accuracy vs POT (`pot==0.9.7.post1`)

Measured via `scripts/verify_zot_oracle.py`:

- **Sinkhorn CPU FP64 vs `ot.bregman.sinkhorn_log`**: max cost error `1.9e-16` to `2.3e-14`, plan error `2.8e-18` to `9.3e-12` (down to `eps=0.005`).
- **Sinkhorn Metal GPU FP32 vs CPU FP64**: `1.2e-8` to `2.4e-7`.
- **Sinkhorn divergence**: self-divergence `0.00e+00`, symmetry error `5.8e-16`.
- **Entropic GW CPU FP64 vs `ot.gromov.entropic_gromov_wasserstein`**: `gw_dist` error `2.8e-17` to `1.7e-14` (symmetric & asymmetric); relabeling invariance error `2.8e-17`.
- **Entropic GW Metal GPU FP32 vs CPU FP64**: `1.8e-7` to `2.5e-7`.

### Apple M5 Ultra Benchmark (Sinkhorn `eps=0.1`, 10 iterations, ReleaseFast)

Warm solve times exclude one-time runtime Metal shader compilation (~35–45 ms per fresh process, amortized when reusing `OtContext` via the Zig library API):

| N | CPU FP64 (ms) | Metal FP32 (ms) | Speedup | iters (C/G) | \|cost diff\| |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.96 | 4.99 | 0.19× | 10 / 10 | 1.00e-8 |
| 256 | 3.63 | 4.83 | 0.75× | 10 / 10 | 1.09e-8 |
| 512 | 15.69 | 5.00 | 3.14× | 10 / 10 | 1.50e-8 |
| 1024 | 72.99 | 6.01 | 12.15× | 10 / 10 | 1.73e-8 |
| 2048 | 489.83 | 12.25 | 39.98× | 10 / 10 | 2.33e-8 |

## Scientific Caveats & Limitations

- **Entropic regularization bias**: Sinkhorn solves an entropy-regularized proxy rather than exact linear-program Earth Mover's Distance. Larger `eps` blurs the coupling and increases `OT_eps(mu, mu) > 0`; use `--divergence` (specifically `divergence_kl`, the Feydy et al. 2019 KL-debiased divergence) to remove self-transport bias, while keeping in mind that the `<T, C>`-based `S_eps` can become slightly negative for large `eps`.
- **Gromov-Wasserstein non-convexity & sensitivity**: The GW objective is non-convex (quadratic assignment-like). Projected gradient descent initialized from `p q^T` can converge to local optima and is sensitive to both `eps` and initialization; small `eps` can cause slow inner Sinkhorn convergence or stagnation, and results should be checked across multiple `eps` values.
- **Quadratic memory & compute in ensemble size**: Cost matrices require `O(M^2)` memory (`M` = number of frames). For very large MD trajectories (e.g. `M > 10^4`), subsample first using `--stride` / `--max-frames` or cluster representatives externally.
- **GPU FP32 precision & startup cost**: Metal kernels run in FP32 (`fastMathEnabled = false`), which is accurate to ~`1e-7` for well-conditioned problems but can lose precision when `C / eps` spans extreme dynamic ranges or when `tol < 1e-6`. Use `--device cpu` for strict FP64 convergence or small problems where runtime shader compilation (~40 ms) dominates single-shot CLI latency.
- **GW Metal scope**: The Metal GW path currently accelerates symmetric `C1, C2` matrices; asymmetric matrices fall back cleanly to CPU FP64.

## License

MIT — Copyright (c) 2026 N283T. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
