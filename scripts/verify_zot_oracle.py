#!/usr/bin/env python3
"""Oracle verification and Apple Metal vs CPU benchmark suite for zot.

Run via:
    uv run --with pot --with numpy --with scipy scripts/verify_zot_oracle.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import ot


REPO_ROOT = Path(__file__).resolve().parent.parent
ZOT_BIN = REPO_ROOT / "zig-out" / "bin" / "zot"


def run_zot(args: list[str]) -> dict:
    proc = subprocess.run(
        [str(ZOT_BIN), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def make_sym_dist(rng: np.random.Generator, n: int, dim: int = 3) -> np.ndarray:
    pts = rng.normal(size=(n, dim))
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    return d.astype(np.float64)


def verify_sinkhorn(tmp: Path, rng: np.random.Generator) -> None:
    print("=== Sinkhorn-Knopp vs POT (ot.bregman.sinkhorn_log) ===")
    cases = [
        ("rect_30x20_eps0.5", 30, 20, 0.5, 1e-12),
        ("sq_64x64_eps0.05", 64, 64, 0.05, 1e-12),
        ("sq_128x128_eps0.1", 128, 128, 0.1, 1e-12),
        ("tiny_eps_32x32_eps0.005", 32, 32, 0.005, 1e-11),
    ]
    for name, n, m, eps, tol in cases:
        a = rng.uniform(0.1, 2.0, size=n)
        a /= a.sum()
        b = rng.uniform(0.1, 2.0, size=m)
        b /= b.sum()
        x = rng.normal(size=(n, 3))
        y = rng.normal(size=(m, 3))
        C = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
        C /= C.max()

        c_path = tmp / f"{name}_C.npy"
        a_path = tmp / f"{name}_a.npy"
        b_path = tmp / f"{name}_b.npy"
        p_cpu = tmp / f"{name}_plan_cpu.npy"
        np.save(c_path, C)
        np.save(a_path, a)
        np.save(b_path, b)

        T_pot = ot.bregman.sinkhorn_log(a, b, C, eps, numItermax=5000, stopThr=tol)
        cost_pot = float(np.sum(T_pot * C))

        res_cpu = run_zot([
            "sinkhorn", str(c_path), "--a", str(a_path), "--b", str(b_path),
            "--eps", str(eps), "--tol", str(tol), "--max-iter", "5000",
            "--device", "cpu", "--emit-plan", str(p_cpu), "--json",
        ])
        T_cpu = np.load(p_cpu)
        cost_err = abs(res_cpu["cost"] - cost_pot)
        plan_err = float(np.max(np.abs(T_cpu - T_pot)))
        row_err = float(np.max(np.abs(T_cpu.sum(axis=1) - a)))
        col_err = float(np.max(np.abs(T_cpu.sum(axis=0) - b)))

        assert cost_err < 1e-6, f"{name}: CPU cost err {cost_err}"
        assert plan_err < 1e-6, f"{name}: CPU plan err {plan_err}"
        assert row_err < 1e-6 and col_err < 1e-6, f"{name}: marginal err {row_err}, {col_err}"

        line = (
            f"  [PASS] {name}: CPU vs POT cost_err={cost_err:.2e}, "
            f"plan_max_err={plan_err:.2e}, marg_err=({row_err:.2e},{col_err:.2e})"
        )

        # Metal GPU check
        try:
            res_gpu = run_zot([
                "sinkhorn", str(c_path), "--a", str(a_path), "--b", str(b_path),
                "--eps", str(eps), "--tol", "1e-5", "--max-iter", "5000",
                "--device", "metal", "--json",
            ])
            gpu_err = abs(res_gpu["cost"] - res_cpu["cost"])
            assert gpu_err < 1e-4, f"{name}: GPU vs CPU cost err {gpu_err}"
            line += f", GPU_vs_CPU_err={gpu_err:.2e}"
        except subprocess.CalledProcessError:
            line += ", GPU=skipped"
        print(line)

    # Sinkhorn divergence symmetry & zero-on-diagonal
    n = 32
    C = make_sym_dist(rng, n)
    C /= C.max()
    a = rng.uniform(0.1, 2.0, size=n); a /= a.sum()
    b = rng.uniform(0.1, 2.0, size=n); b /= b.sum()
    c_path = tmp / "div_C.npy"; a_path = tmp / "div_a.npy"; b_path = tmp / "div_b.npy"
    np.save(c_path, C); np.save(a_path, a); np.save(b_path, b)

    d_self = run_zot(["sinkhorn", str(c_path), "--a", str(a_path), "--b", str(a_path),
                      "--eps", "0.2", "--tol", "1e-12", "--divergence", "--device", "cpu", "--json"])
    d_ab = run_zot(["sinkhorn", str(c_path), "--a", str(a_path), "--b", str(b_path),
                    "--eps", "0.2", "--tol", "1e-12", "--divergence", "--device", "cpu", "--json"])
    d_ba = run_zot(["sinkhorn", str(c_path), "--a", str(b_path), "--b", str(a_path),
                    "--eps", "0.2", "--tol", "1e-12", "--divergence", "--device", "cpu", "--json"])

    assert abs(d_self["divergence"]) < 1e-12
    assert abs(d_self["divergence_kl"]) < 1e-12
    assert abs(d_ab["divergence"] - d_ba["divergence"]) < 1e-12
    assert abs(d_ab["divergence_kl"] - d_ba["divergence_kl"]) < 1e-12
    print(f"  [PASS] sinkhorn_divergence: self={d_self['divergence']:.2e}, sym_err={abs(d_ab['divergence'] - d_ba['divergence']):.2e}")


def verify_gw(tmp: Path, rng: np.random.Generator) -> None:
    print("\n=== Entropic Gromov-Wasserstein vs POT (ot.gromov.entropic_gromov_wasserstein) ===")
    cases = [
        ("sym_20x15_eps0.2", 20, 15, 0.2, True),
        ("sym_48x48_eps0.1", 48, 48, 0.1, True),
        ("asym_16x12_eps0.2", 16, 12, 0.2, False),
    ]
    for name, n, m, eps, sym in cases:
        if sym:
            C1 = make_sym_dist(rng, n); C1 /= C1.max()
            C2 = make_sym_dist(rng, m); C2 /= C2.max()
        else:
            C1 = rng.uniform(0.0, 1.0, size=(n, n))
            C2 = rng.uniform(0.0, 1.0, size=(m, m))
        p = rng.uniform(0.2, 2.0, size=n); p /= p.sum()
        q = rng.uniform(0.2, 2.0, size=m); q /= q.sum()

        c1_path = tmp / f"{name}_C1.npy"
        c2_path = tmp / f"{name}_C2.npy"
        p_path = tmp / f"{name}_p.npy"
        q_path = tmp / f"{name}_q.npy"
        pl_cpu = tmp / f"{name}_plan.npy"
        np.save(c1_path, C1); np.save(c2_path, C2)
        np.save(p_path, p); np.save(q_path, q)

        T_pot, log_pot = ot.gromov.entropic_gromov_wasserstein(
            C1, C2, p, q, "square_loss", epsilon=eps, tol=1e-11, max_iter=500,
            log=True, verbose=False, numItermax=2000, stopThr=1e-12,
        )
        gw_pot = float(log_pot["gw_dist"])

        res_cpu = run_zot([
            "gw", str(c1_path), str(c2_path), "--a", str(p_path), "--b", str(q_path),
            "--eps", str(eps), "--tol", "1e-11", "--max-iter", "500",
            "--device", "cpu", "--emit-plan", str(pl_cpu), "--json",
        ])
        T_cpu = np.load(pl_cpu)
        gw_err = abs(res_cpu["gw_dist"] - gw_pot)
        plan_err = float(np.max(np.abs(T_cpu - T_pot)))
        assert gw_err < 1e-6, f"{name}: GW CPU err {gw_err}"
        assert plan_err < 1e-5, f"{name}: GW plan err {plan_err}"

        line = f"  [PASS] {name}: CPU vs POT gw_err={gw_err:.2e}, plan_max_err={plan_err:.2e}"
        if sym:
            try:
                res_gpu = run_zot([
                    "gw", str(c1_path), str(c2_path), "--a", str(p_path), "--b", str(q_path),
                    "--eps", str(eps), "--tol", "1e-5", "--max-iter", "500",
                    "--device", "metal", "--json",
                ])
                gpu_err = abs(res_gpu["gw_dist"] - res_cpu["gw_dist"])
                assert gpu_err < 1e-4, f"{name}: GW GPU vs CPU err {gpu_err}"
                line += f", GPU_vs_CPU_err={gpu_err:.2e}"
            except subprocess.CalledProcessError:
                line += ", GPU=skipped"
        print(line)

    # Relabeling invariance
    n, m = 18, 14
    C1 = make_sym_dist(rng, n); C1 /= C1.max()
    C2 = make_sym_dist(rng, m); C2 /= C2.max()
    perm = rng.permutation(n)
    C1_p = C1[np.ix_(perm, perm)]
    p = rng.uniform(0.2, 2.0, size=n); p /= p.sum()
    p_p = p[perm]
    q = rng.uniform(0.2, 2.0, size=m); q /= q.sum()

    np.save(tmp / "rel_C1.npy", C1); np.save(tmp / "rel_C1p.npy", C1_p)
    np.save(tmp / "rel_C2.npy", C2)
    np.save(tmp / "rel_p.npy", p); np.save(tmp / "rel_pp.npy", p_p)
    np.save(tmp / "rel_q.npy", q)

    r1 = run_zot(["gw", str(tmp / "rel_C1.npy"), str(tmp / "rel_C2.npy"),
                  "--a", str(tmp / "rel_p.npy"), "--b", str(tmp / "rel_q.npy"),
                  "--eps", "0.2", "--tol", "1e-11", "--device", "cpu", "--json"])
    r2 = run_zot(["gw", str(tmp / "rel_C1p.npy"), str(tmp / "rel_C2.npy"),
                  "--a", str(tmp / "rel_pp.npy"), "--b", str(tmp / "rel_q.npy"),
                  "--eps", "0.2", "--tol", "1e-11", "--device", "cpu", "--json"])
    rel_err = abs(r1["gw_dist"] - r2["gw_dist"])
    assert rel_err < 1e-8
    print(f"  [PASS] gw_relabeling_invariance: err={rel_err:.2e}")


def verify_ensemble(tmp: Path, rng: np.random.Generator) -> None:
    print("\n=== Ensemble multi-model PDB test ===")
    def write_pdb(path: Path, models: list[np.ndarray]) -> None:
        with path.open("w") as f:
            for mi, pts in enumerate(models, start=1):
                f.write(f"MODEL     {mi:4d}\n")
                for ai, (x, y, z) in enumerate(pts, start=1):
                    f.write(f"ATOM  {ai:5d}  CA  ALA A{ai:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
                f.write("ENDMDL\n")

    base = rng.normal(scale=5.0, size=(12, 3))
    e1 = [base + rng.normal(scale=0.5, size=base.shape) for _ in range(6)]
    e2 = [base + rng.normal(scale=1.2, size=base.shape) for _ in range(5)]
    p1 = tmp / "ens1.pdb"; p2 = tmp / "ens2.pdb"
    write_pdb(p1, e1); write_pdb(p2, e2)

    res = run_zot([
        "ensemble", str(p1), str(p2),
        "--metric", "rmsd", "--mode", "both", "--divergence",
        "--eps", "0.5", "--device", "cpu", "--json",
    ])
    assert res["frames_1"] == 6 and res["frames_2"] == 5 and res["atoms_1"] == 12
    assert res["sinkhorn_cost"] >= 0.0 and res["gw_dist"] >= 0.0
    print(f"  [PASS] ensemble both: ot={res['sinkhorn_cost']:.4f}, S_eps_kl={res['sinkhorn_divergence_kl']:.4f}, gw={res['gw_dist']:.4f}")


def benchmark_sinkhorn(tmp: Path, rng: np.random.Generator) -> None:
    print("\n=== Benchmark: Sinkhorn CPU FP64 vs Metal GPU FP32 (M5 Ultra) ===")
    print(f"{'N':>6s} | {'CPU (ms)':>10s} | {'Metal (ms)':>10s} | {'Speedup':>8s} | {'iters (C/G)':>12s} | {'|cost diff|':>11s}")
    print("-" * 72)
    sizes = [128, 256, 512, 1024, 2048]
    eps = 0.1
    max_iter = 200
    for n in sizes:
        x = rng.normal(size=(n, 3))
        y = rng.normal(size=(n, 3))
        C = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
        C /= C.max()
        c_path = tmp / f"bench_{n}.npy"
        np.save(c_path, C)

        # Warmup Metal once on smallest size
        if n == sizes[0]:
            try:
                run_zot(["sinkhorn", str(c_path), "--eps", str(eps), "--max-iter", "10", "--device", "metal", "--json"])
            except subprocess.CalledProcessError:
                print("  Metal GPU unavailable; skipping GPU benchmarks.")
                return

        cpu_res = run_zot([
            "sinkhorn", str(c_path), "--eps", str(eps), "--max-iter", str(max_iter),
            "--tol", "1e-6", "--device", "cpu", "--json",
        ])
        gpu_res = run_zot([
            "sinkhorn", str(c_path), "--eps", str(eps), "--max-iter", str(max_iter),
            "--tol", "1e-5", "--device", "metal", "--json",
        ])
        speedup = cpu_res["elapsed_ms"] / gpu_res["elapsed_ms"] if gpu_res["elapsed_ms"] > 0 else float("nan")
        diff = abs(gpu_res["cost"] - cpu_res["cost"])
        print(
            f"{n:6d} | {cpu_res['elapsed_ms']:10.2f} | {gpu_res['elapsed_ms']:10.2f} | "
            f"{speedup:7.2f}x | {cpu_res['iterations']:4d} / {gpu_res['iterations']:<4d} | {diff:11.2e}"
        )


def main() -> int:
    if not ZOT_BIN.exists():
        print(f"Error: {ZOT_BIN} not found; run 'zig build -Doptimize=ReleaseFast' first.", file=sys.stderr)
        return 1
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        verify_sinkhorn(tmp, rng)
        verify_gw(tmp, rng)
        verify_ensemble(tmp, rng)
        benchmark_sinkhorn(tmp, rng)
    print("\nALL ORACLE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
