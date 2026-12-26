//! Fused Gromov-Wasserstein (FGW) distance & coupling (Vayer et al. 2019/2020).
//!
//! Solves the quadratic-plus-linear optimal transport problem:
//!   FGW_{2,alpha}(C1, C2, M, p, q) =
//!     min_{T in Pi(p, q)} (1 - alpha) <M, T> + alpha sum_{i,j,k,l} (C1[i,k] - C2[j,l])^2 T[i,j] T[k,l]
//!
//! Using the O(n^2 m + n m^2) squared-loss tensor-product factorization:
//!   constC[i,j] = sum_k C1[i,k]^2 * p[k] + sum_l C2[j,l]^2 * q[l]
//!   tens(T)     = constC - 2 * C1 * T * C2^T
//!   grad(T)     = (1 - alpha) * M + 2 * alpha * tens(T)   (symmetric C1, C2)
//!   grad(T)     = (1 - alpha) * M + alpha * (tens(T) + tens_T(T))   (asymmetric)
//!
//! Supported solvers:
//! - `pgd` (default): Entropic FGW via Projected Gradient Descent with log-domain
//!   stabilized Sinkhorn inner loop. Exact parity with POT
//!   `ot.gromov.entropic_fused_gromov_wasserstein2(..., solver="PGD")`.
//!   Accelerated on Apple Metal GPU FP32, NVIDIA CUDA GPU FP32, and CPU FP64.
//! - `ppa`: Unregularized FGW via Bregman Proximal Point Algorithm (Xu et al. 2019),
//!   matching POT `entropic_fused_gromov_wasserstein2(..., solver="PPA")` in
//!   stabilized log-domain (avoids `log(0)` underflow). Supports CPU, Metal, and CUDA.
//! - `cg`: Conditional Gradient (Frank-Wolfe, Vayer et al. 2019) with exact
//!   closed-form quadratic line search and log-domain stabilized Sinkhorn linear oracle.
//!
//! Boundary reductions:
//! - `alpha == 0.0` reduces identically to entropic/linear Wasserstein OT on `M`.
//! - `alpha == 1.0` reduces identically to Gromov-Wasserstein on `(C1, C2)`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const sinkhorn = @import("sinkhorn.zig");
const gw = @import("gw.zig");
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");
const ensemble = @import("ensemble.zig");

pub const Error = error{
    NotSquare,
    InvalidAlpha,
    NegativeCost,
    InvalidPointCloud,
    FeatureDimMismatch,
} || sinkhorn.Error;

pub const Solver = enum {
    pgd,
    ppa,
    cg,

    pub fn parse(s: []const u8) ?Solver {
        if (std.mem.eql(u8, s, "pgd") or std.mem.eql(u8, s, "PGD")) return .pgd;
        if (std.mem.eql(u8, s, "ppa") or std.mem.eql(u8, s, "PPA")) return .ppa;
        if (std.mem.eql(u8, s, "cg") or std.mem.eql(u8, s, "CG")) return .cg;
        return null;
    }

    pub fn name(self: Solver) []const u8 {
        return switch (self) {
            .pgd => "pgd",
            .ppa => "ppa",
            .cg => "cg",
        };
    }
};

pub const FeatureMetric = enum {
    sqeuclidean,
    euclidean,

    pub fn parse(s: []const u8) ?FeatureMetric {
        if (std.mem.eql(u8, s, "sqeuclidean") or std.mem.eql(u8, s, "sq")) return .sqeuclidean;
        if (std.mem.eql(u8, s, "euclidean") or std.mem.eql(u8, s, "l2")) return .euclidean;
        return null;
    }

    pub fn name(self: FeatureMetric) []const u8 {
        return switch (self) {
            .sqeuclidean => "sqeuclidean",
            .euclidean => "euclidean",
        };
    }
};

pub const Options = struct {
    /// Trade-off parameter in `[0.0, 1.0]`: `0.0` = pure feature OT, `1.0` = pure structural GW.
    alpha: f64 = 0.5,
    /// Entropic / proximal regularization parameter `> 0`.
    eps: f64 = 0.1,
    solver: Solver = .pgd,
    max_iter: usize = 500,
    tol: f64 = 1e-9,
    inner_max_iter: usize = 2000,
    inner_tol: f64 = 1e-9,
    check_every: usize = 10,
    device: sinkhorn.DeviceMode = .auto,
    metal_ctx: ?*metal.OtContext = null,
    cuda_ctx: ?*cuda.OtContext = null,
};

pub const Result = struct {
    allocator: Allocator,
    n: usize,
    m: usize,
    alpha: f64,
    /// Total FGW squared-loss objective `(1 - alpha) <M, T> + alpha <tens(T), T>`.
    fgw_dist: f64,
    /// Weighted linear (feature) contribution `(1 - alpha) <M, T>`.
    lin_loss: f64,
    /// Weighted quadratic (structural GW) contribution `alpha <tens(T), T>`.
    quad_loss: f64,
    /// Unweighted linear feature OT cost `<M, T>`.
    ot_cost: f64,
    /// Unweighted quadratic structural GW distortion `<tens(T), T>`.
    gw_cost: f64,
    iterations: usize,
    converged: bool,
    frob_err: f64,
    device_used: sinkhorn.DeviceUsed,
    plan: []f64,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.plan);
        self.* = undefined;
    }
};

pub const PointCloud = struct {
    allocator: Allocator,
    n_points: usize,
    n_features: usize,
    /// `[n_points * 3]` row-major 3D coordinates `(x, y, z)`.
    coords: []f64,
    /// `[n_points * n_features]` row-major feature matrix (empty slice when `n_features == 0`).
    features: []f64,
    /// Optional simplex weights `[n_points]` (null when absent in input).
    weights: ?[]f64 = null,

    pub fn deinit(self: *PointCloud) void {
        self.allocator.free(self.coords);
        self.allocator.free(self.features);
        if (self.weights) |w| self.allocator.free(w);
        self.* = undefined;
    }
};

fn isSymmetric(c: []const f64, n: usize, atol: f64) bool {
    for (0..n) |i| {
        for (i + 1..n) |j| {
            if (@abs(c[i * n + j] - c[j * n + i]) > atol) return false;
        }
    }
    return true;
}

fn validate(
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    m_mat: []const f64,
    p: []const f64,
    q: []const f64,
    alpha: f64,
    eps: f64,
) Error!void {
    if (n == 0 or m == 0) return error.EmptyInput;
    if (c1.len != n * n or c2.len != m * m) return error.NotSquare;
    if (m_mat.len != n * m or p.len != n or q.len != m) return error.ShapeMismatch;
    if (!std.math.isFinite(alpha) or alpha < 0.0 or alpha > 1.0) return error.InvalidAlpha;
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidEpsilon;

    var sum_p: f64 = 0.0;
    for (p) |w| {
        if (!std.math.isFinite(w) or w < 0.0) return error.InvalidWeights;
        sum_p += w;
    }
    var sum_q: f64 = 0.0;
    for (q) |w| {
        if (!std.math.isFinite(w) or w < 0.0) return error.InvalidWeights;
        sum_q += w;
    }
    if (@abs(sum_p - 1.0) > 1e-5 or @abs(sum_q - 1.0) > 1e-5) return error.InvalidWeights;

    for (c1) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
        if (v < 0.0) return error.NegativeCost;
    }
    for (c2) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
        if (v < 0.0) return error.NegativeCost;
    }
    for (m_mat) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
        if (v < 0.0) return error.NegativeCost;
    }
}

fn matmul(a: []const f64, b: []const f64, out: []f64, m: usize, k: usize, n: usize, trans_b: bool) void {
    @memset(out, 0.0);
    if (!trans_b) {
        for (0..m) |i| {
            const out_row = out[i * n .. (i + 1) * n];
            const a_row = a[i * k .. (i + 1) * k];
            for (0..k) |kk| {
                const aik = a_row[kk];
                const b_row = b[kk * n .. (kk + 1) * n];
                for (0..n) |j| {
                    out_row[j] += aik * b_row[j];
                }
            }
        }
    } else {
        for (0..m) |i| {
            const a_row = a[i * k .. (i + 1) * k];
            for (0..n) |j| {
                const b_row = b[j * k .. (j + 1) * k];
                var s: f64 = 0.0;
                for (0..k) |kk| {
                    s += a_row[kk] * b_row[kk];
                }
                out[i * n + j] = s;
            }
        }
    }
}

fn computeTensor(
    c1_sq_p: []const f64,
    c2_sq_q: []const f64,
    c1: []const f64,
    c2: []const f64,
    t: []const f64,
    tmp: []f64,
    prod: []f64,
    out: []f64,
    n: usize,
    m: usize,
) void {
    matmul(c1, t, tmp, n, n, m, false);
    matmul(tmp, c2, prod, n, m, m, true);
    for (0..n) |i| {
        const c1p = c1_sq_p[i];
        for (0..m) |j| {
            const idx = i * m + j;
            out[idx] = c1p + c2_sq_q[j] - 2.0 * prod[idx];
        }
    }
}

fn computeConstMarginals(
    allocator: Allocator,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    p: []const f64,
    q: []const f64,
) Allocator.Error!struct { c1_sq_p: []f64, c2_sq_q: []f64 } {
    const c1_sq_p = try allocator.alloc(f64, n);
    errdefer allocator.free(c1_sq_p);
    for (0..n) |i| {
        var s: f64 = 0.0;
        for (0..n) |k| {
            const v = c1[i * n + k];
            s += v * v * p[k];
        }
        c1_sq_p[i] = s;
    }

    const c2_sq_q = try allocator.alloc(f64, m);
    errdefer allocator.free(c2_sq_q);
    for (0..m) |j| {
        var s: f64 = 0.0;
        for (0..m) |l| {
            const v = c2[j * m + l];
            s += v * v * q[l];
        }
        c2_sq_q[j] = s;
    }
    return .{ .c1_sq_p = c1_sq_p, .c2_sq_q = c2_sq_q };
}

fn computeGwCostCpu(
    allocator: Allocator,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    p: []const f64,
    q: []const f64,
    t: []const f64,
) Allocator.Error!f64 {
    const cm = try computeConstMarginals(allocator, c1, n, c2, m, p, q);
    defer allocator.free(cm.c1_sq_p);
    defer allocator.free(cm.c2_sq_q);

    const nm = n * m;
    const tmp = try allocator.alloc(f64, nm);
    defer allocator.free(tmp);
    const prod = try allocator.alloc(f64, nm);
    defer allocator.free(prod);
    const tens = try allocator.alloc(f64, nm);
    defer allocator.free(tens);

    computeTensor(cm.c1_sq_p, cm.c2_sq_q, c1, c2, t, tmp, prod, tens, n, m);
    var gw_cost: f64 = 0.0;
    for (0..nm) |idx| gw_cost += tens[idx] * t[idx];
    return gw_cost;
}

/// Log-domain Sinkhorn from a pre-scaled log-kernel matrix `mr` (used by PPA on CPU).
/// Updates `u`, `v`, `t_out`, and `log_t_out` in place.
fn sinkhornFromMrCpu(
    p: []const f64,
    q: []const f64,
    log_p: []const f64,
    log_q: []const f64,
    mr: []const f64,
    u: []f64,
    v: []f64,
    t_out: []f64,
    log_t_out: []f64,
    max_iter: usize,
    tol: f64,
    check_every: usize,
) void {
    const n = p.len;
    const m = q.len;
    for (p, 0..) |pi, i| u[i] = if (pi > 0.0) 0.0 else -std.math.inf(f64);
    for (q, 0..) |qj, j| v[j] = if (qj > 0.0) 0.0 else -std.math.inf(f64);

    var iter: usize = 0;
    while (iter < max_iter) {
        for (0..n) |i| {
            const lp = log_p[i];
            if (!std.math.isFinite(lp)) {
                u[i] = -std.math.inf(f64);
                continue;
            }
            const row = mr[i * m .. (i + 1) * m];
            var max_val = -std.math.inf(f64);
            for (0..m) |j| {
                const vj = v[j];
                if (!std.math.isFinite(vj)) continue;
                const val = row[j] + vj;
                if (val > max_val) max_val = val;
            }
            if (!std.math.isFinite(max_val)) {
                u[i] = 0.0;
                continue;
            }
            var sum_exp: f64 = 0.0;
            for (0..m) |j| {
                const vj = v[j];
                if (!std.math.isFinite(vj)) continue;
                sum_exp += @exp(row[j] + vj - max_val);
            }
            u[i] = lp - (max_val + @log(sum_exp));
        }

        for (0..m) |j| {
            const lq = log_q[j];
            if (!std.math.isFinite(lq)) {
                v[j] = -std.math.inf(f64);
                continue;
            }
            var max_val = -std.math.inf(f64);
            for (0..n) |i| {
                const ui = u[i];
                if (!std.math.isFinite(ui)) continue;
                const val = mr[i * m + j] + ui;
                if (val > max_val) max_val = val;
            }
            if (!std.math.isFinite(max_val)) {
                v[j] = 0.0;
                continue;
            }
            var sum_exp: f64 = 0.0;
            for (0..n) |i| {
                const ui = u[i];
                if (!std.math.isFinite(ui)) continue;
                sum_exp += @exp(mr[i * m + j] + ui - max_val);
            }
            v[j] = lq - (max_val + @log(sum_exp));
        }

        iter += 1;
        if (iter % check_every == 0 or iter == max_iter) {
            var max_err: f64 = 0.0;
            for (0..n) |i| {
                const ui = u[i];
                const pi = p[i];
                if (pi <= 0.0 or !std.math.isFinite(ui)) {
                    if (pi > max_err) max_err = pi;
                    continue;
                }
                const row = mr[i * m .. (i + 1) * m];
                var s: f64 = 0.0;
                for (0..m) |j| {
                    const vj = v[j];
                    if (!std.math.isFinite(vj)) continue;
                    s += @exp(row[j] + ui + vj);
                }
                const e = @abs(s - pi);
                if (e > max_err) max_err = e;
            }
            if (max_err <= tol) break;
        }
    }

    for (0..n) |i| {
        const ui = u[i];
        for (0..m) |j| {
            const idx = i * m + j;
            const vj = v[j];
            const lt = if (std.math.isFinite(ui) and std.math.isFinite(vj))
                mr[idx] + ui + vj
            else
                -std.math.inf(f64);
            log_t_out[idx] = lt;
            t_out[idx] = if (std.math.isFinite(lt)) @exp(lt) else 0.0;
        }
    }
}

pub fn solve(
    allocator: Allocator,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    m_mat: []const f64,
    p: []const f64,
    q: []const f64,
    opts: Options,
) Error!Result {
    try validate(c1, n, c2, m, m_mat, p, q, opts.alpha, opts.eps);

    // Exact boundary reduction for alpha == 0.0 in PGD mode: reduces directly to Sinkhorn OT on M.
    if (opts.solver == .pgd and opts.alpha == 0.0) {
        const eff_inner_tol = @min(opts.inner_tol, opts.tol);
        var sres = try sinkhorn.solve(allocator, p, q, m_mat, .{
            .eps = opts.eps,
            .max_iter = opts.inner_max_iter,
            .tol = eff_inner_tol,
            .check_every = opts.check_every,
            .device = opts.device,
            .return_plan = true,
            .metal_ctx = opts.metal_ctx,
            .cuda_ctx = opts.cuda_ctx,
        });
        defer sres.deinit();

        const plan = try allocator.dupe(f64, sres.plan.?);
        errdefer allocator.free(plan);

        // Only compute unweighted GW distortion when matrix size is modest or CPU was used;
        // quad_loss is identically 0.0 since alpha == 0.0.
        const gw_cost = try computeGwCostCpu(allocator, c1, n, c2, m, p, q, plan);

        return .{
            .allocator = allocator,
            .n = n,
            .m = m,
            .alpha = 0.0,
            .fgw_dist = sres.cost,
            .lin_loss = sres.cost,
            .quad_loss = 0.0,
            .ot_cost = sres.cost,
            .gw_cost = gw_cost,
            .iterations = 1,
            .converged = sres.converged,
            .frob_err = 0.0,
            .device_used = sres.device_used,
            .plan = plan,
        };
    }

    if (opts.solver == .cg) {
        return solveCgCpu(allocator, c1, n, c2, m, m_mat, p, q, opts);
    }

    const sym = isSymmetric(c1, n, 1e-10) and isSymmetric(c2, m, 1e-10);
    const use_metal: bool = switch (opts.device) {
        .cpu, .cuda => false,
        .metal => blk: {
            if (comptime !metal.enabled) return error.MetalUnavailable;
            break :blk sym;
        },
        .auto => (comptime metal.enabled) and sym and (n * m >= (if (opts.metal_ctx != null) sinkhorn.auto_metal_min_elements else sinkhorn.auto_metal_min_elements_cold)),
    };
    const use_cuda: bool = switch (opts.device) {
        .cpu, .metal => false,
        .cuda => blk: {
            if (comptime !cuda.enabled) return error.CudaUnavailable;
            break :blk sym;
        },
        .auto => !use_metal and (comptime cuda.enabled) and sym and (n * m >= (if (opts.cuda_ctx != null) sinkhorn.auto_metal_min_elements else sinkhorn.auto_metal_min_elements_cold)),
    };

    if (use_metal) {
        if (opts.metal_ctx) |ctx| {
            return solveMetalWithCtx(allocator, ctx, c1, n, c2, m, m_mat, p, q, opts);
        }
        var diag: metal.Diag = .{};
        var ctx = metal.OtContext.init(&diag) catch |err| {
            if (opts.device == .metal) return err;
            return solveCpu(allocator, c1, n, c2, m, m_mat, p, q, opts);
        };
        defer ctx.deinit();
        return solveMetalWithCtx(allocator, &ctx, c1, n, c2, m, m_mat, p, q, opts);
    }

    if (use_cuda) {
        if (opts.cuda_ctx) |ctx| {
            return solveCudaWithCtx(allocator, ctx, c1, n, c2, m, m_mat, p, q, opts);
        }
        var diag: cuda.Diag = .{};
        var ctx = cuda.OtContext.init(&diag) catch |err| {
            if (opts.device == .cuda) return err;
            return solveCpu(allocator, c1, n, c2, m, m_mat, p, q, opts);
        };
        defer ctx.deinit();
        return solveCudaWithCtx(allocator, &ctx, c1, n, c2, m, m_mat, p, q, opts);
    }

    return solveCpu(allocator, c1, n, c2, m, m_mat, p, q, opts);
}

/// CPU FP64 Fused Gromov-Wasserstein via Projected Gradient Descent (`pgd`, matching POT)
/// or Bregman Proximal Point Algorithm (`ppa`, Xu et al. 2019).
pub fn solveCpu(
    allocator: Allocator,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    m_mat: []const f64,
    p: []const f64,
    q: []const f64,
    opts: Options,
) Error!Result {
    try validate(c1, n, c2, m, m_mat, p, q, opts.alpha, opts.eps);

    if (opts.solver == .cg) {
        return solveCgCpu(allocator, c1, n, c2, m, m_mat, p, q, opts);
    }

    const alpha = opts.alpha;
    const one_minus_alpha = 1.0 - alpha;
    const nm = n * m;
    const sym = isSymmetric(c1, n, 1e-10) and isSymmetric(c2, m, 1e-10);
    const check_every = @max(@as(usize, 1), opts.check_every);
    const eff_inner_tol = @min(opts.inner_tol, opts.tol);

    // Exact alpha == 0.0 short-circuit for PGD.
    if (opts.solver == .pgd and alpha == 0.0) {
        var sres = try sinkhorn.solveCpu(allocator, p, q, m_mat, .{
            .eps = opts.eps,
            .max_iter = opts.inner_max_iter,
            .tol = eff_inner_tol,
            .check_every = check_every,
            .return_plan = true,
        });
        defer sres.deinit();

        const plan = try allocator.dupe(f64, sres.plan.?);
        errdefer allocator.free(plan);
        const gw_cost = try computeGwCostCpu(allocator, c1, n, c2, m, p, q, plan);
        return .{
            .allocator = allocator,
            .n = n,
            .m = m,
            .alpha = 0.0,
            .fgw_dist = sres.cost,
            .lin_loss = sres.cost,
            .quad_loss = 0.0,
            .ot_cost = sres.cost,
            .gw_cost = gw_cost,
            .iterations = 1,
            .converged = sres.converged,
            .frob_err = 0.0,
            .device_used = .cpu,
            .plan = plan,
        };
    }

    const cm = try computeConstMarginals(allocator, c1, n, c2, m, p, q);
    defer allocator.free(cm.c1_sq_p);
    defer allocator.free(cm.c2_sq_q);

    // Asymmetric fallback buffers (only allocated when needed).
    var c1_t: ?[]f64 = null;
    var c2_t: ?[]f64 = null;
    var c1t_sq_p: ?[]f64 = null;
    var c2t_sq_q: ?[]f64 = null;
    var tens_t: ?[]f64 = null;
    defer {
        if (c1_t) |buf| allocator.free(buf);
        if (c2_t) |buf| allocator.free(buf);
        if (c1t_sq_p) |buf| allocator.free(buf);
        if (c2t_sq_q) |buf| allocator.free(buf);
        if (tens_t) |buf| allocator.free(buf);
    }

    if (!sym) {
        c1_t = try allocator.alloc(f64, n * n);
        c2_t = try allocator.alloc(f64, m * m);
        c1t_sq_p = try allocator.alloc(f64, n);
        c2t_sq_q = try allocator.alloc(f64, m);
        tens_t = try allocator.alloc(f64, nm);
        for (0..n) |i| {
            for (0..n) |k| c1_t.?[k * n + i] = c1[i * n + k];
        }
        for (0..m) |j| {
            for (0..m) |l| c2_t.?[l * m + j] = c2[j * m + l];
        }
        for (0..n) |i| {
            var s: f64 = 0.0;
            for (0..n) |k| {
                const v = c1_t.?[i * n + k];
                s += v * v * p[k];
            }
            c1t_sq_p.?[i] = s;
        }
        for (0..m) |j| {
            var s: f64 = 0.0;
            for (0..m) |l| {
                const v = c2_t.?[j * m + l];
                s += v * v * q[l];
            }
            c2t_sq_q.?[j] = s;
        }
    }

    // Initialize T = p q^T.
    const t = try allocator.alloc(f64, nm);
    errdefer allocator.free(t);
    for (0..n) |i| {
        for (0..m) |j| t[i * m + j] = p[i] * q[j];
    }

    const tmp = try allocator.alloc(f64, nm);
    defer allocator.free(tmp);
    const prod = try allocator.alloc(f64, nm);
    defer allocator.free(prod);
    const tens = try allocator.alloc(f64, nm);
    defer allocator.free(tens);
    const grad = try allocator.alloc(f64, nm);
    defer allocator.free(grad);

    // PPA-specific buffers (only allocated when solver == .ppa).
    const is_ppa = (opts.solver == .ppa);
    const log_t: ?[]f64 = if (is_ppa) try allocator.alloc(f64, nm) else null;
    defer if (log_t) |buf| allocator.free(buf);
    const t_new_buf: ?[]f64 = if (is_ppa) try allocator.alloc(f64, nm) else null;
    defer if (t_new_buf) |buf| allocator.free(buf);
    const mr_buf: ?[]f64 = if (is_ppa) try allocator.alloc(f64, nm) else null;
    defer if (mr_buf) |buf| allocator.free(buf);
    const log_p: ?[]f64 = if (is_ppa) try allocator.alloc(f64, n) else null;
    defer if (log_p) |buf| allocator.free(buf);
    const log_q: ?[]f64 = if (is_ppa) try allocator.alloc(f64, m) else null;
    defer if (log_q) |buf| allocator.free(buf);
    const u_buf: ?[]f64 = if (is_ppa) try allocator.alloc(f64, n) else null;
    defer if (u_buf) |buf| allocator.free(buf);
    const v_buf: ?[]f64 = if (is_ppa) try allocator.alloc(f64, m) else null;
    defer if (v_buf) |buf| allocator.free(buf);

    if (is_ppa) {
        for (p, 0..) |pi, i| log_p.?[i] = if (pi > 0.0) @log(pi) else -std.math.inf(f64);
        for (q, 0..) |qj, j| log_q.?[j] = if (qj > 0.0) @log(qj) else -std.math.inf(f64);
        for (0..n) |i| {
            for (0..m) |j| {
                log_t.?[i * m + j] = if (std.math.isFinite(log_p.?[i]) and std.math.isFinite(log_q.?[j]))
                    log_p.?[i] + log_q.?[j]
                else
                    -std.math.inf(f64);
            }
        }
    }

    const inv_eps = 1.0 / opts.eps;
    var iterations: usize = 0;
    var converged = false;
    var frob_err: f64 = std.math.inf(f64);

    while (iterations < opts.max_iter) {
        if (alpha > 0.0) {
            computeTensor(cm.c1_sq_p, cm.c2_sq_q, c1, c2, t, tmp, prod, tens, n, m);
            if (sym) {
                for (0..nm) |idx| grad[idx] = one_minus_alpha * m_mat[idx] + (2.0 * alpha) * tens[idx];
            } else {
                computeTensor(c1t_sq_p.?, c2t_sq_q.?, c1_t.?, c2_t.?, t, tmp, prod, tens_t.?, n, m);
                for (0..nm) |idx| grad[idx] = one_minus_alpha * m_mat[idx] + alpha * (tens[idx] + tens_t.?[idx]);
            }
        } else {
            @memcpy(grad, m_mat);
        }

        const check_now = (iterations % check_every == 0) or (iterations + 1 == opts.max_iter);

        if (is_ppa) {
            const lt = log_t.?;
            const mr = mr_buf.?;
            for (0..nm) |idx| {
                mr[idx] = if (std.math.isFinite(lt[idx])) -grad[idx] * inv_eps + lt[idx] else -std.math.inf(f64);
            }
            sinkhornFromMrCpu(
                p,
                q,
                log_p.?,
                log_q.?,
                mr,
                u_buf.?,
                v_buf.?,
                t_new_buf.?,
                lt,
                opts.inner_max_iter,
                eff_inner_tol,
                check_every,
            );
            const t_new = t_new_buf.?;
            if (check_now) {
                var diff_sq: f64 = 0.0;
                for (0..nm) |idx| {
                    const d = t_new[idx] - t[idx];
                    diff_sq += d * d;
                }
                frob_err = @sqrt(diff_sq);
            }
            @memcpy(t, t_new);
        } else {
            var inner = try sinkhorn.solveCpu(allocator, p, q, grad, .{
                .eps = opts.eps,
                .max_iter = opts.inner_max_iter,
                .tol = eff_inner_tol,
                .check_every = check_every,
                .return_plan = true,
            });
            defer inner.deinit();

            const t_new = inner.plan.?;
            if (check_now) {
                var diff_sq: f64 = 0.0;
                for (0..nm) |idx| {
                    const d = t_new[idx] - t[idx];
                    diff_sq += d * d;
                }
                frob_err = @sqrt(diff_sq);
            }
            @memcpy(t, t_new);
        }

        iterations += 1;
        if (check_now and frob_err <= opts.tol) {
            converged = true;
            break;
        }
    }

    computeTensor(cm.c1_sq_p, cm.c2_sq_q, c1, c2, t, tmp, prod, tens, n, m);
    var ot_cost: f64 = 0.0;
    var gw_cost: f64 = 0.0;
    for (0..nm) |idx| {
        ot_cost += m_mat[idx] * t[idx];
        gw_cost += tens[idx] * t[idx];
    }
    const lin_loss = one_minus_alpha * ot_cost;
    const quad_loss = alpha * gw_cost;

    return .{
        .allocator = allocator,
        .n = n,
        .m = m,
        .alpha = alpha,
        .fgw_dist = lin_loss + quad_loss,
        .lin_loss = lin_loss,
        .quad_loss = quad_loss,
        .ot_cost = ot_cost,
        .gw_cost = gw_cost,
        .iterations = iterations,
        .converged = converged,
        .frob_err = frob_err,
        .device_used = .cpu,
        .plan = t,
    };
}

/// Conditional Gradient (Frank-Wolfe, Vayer et al. 2019) FGW solver with exact
/// closed-form quadratic line search and log-domain stabilized Sinkhorn linear oracle.
pub fn solveCgCpu(
    allocator: Allocator,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    m_mat: []const f64,
    p: []const f64,
    q: []const f64,
    opts: Options,
) Error!Result {
    try validate(c1, n, c2, m, m_mat, p, q, opts.alpha, opts.eps);

    const alpha = opts.alpha;
    const one_minus_alpha = 1.0 - alpha;
    const nm = n * m;
    const sym = isSymmetric(c1, n, 1e-10) and isSymmetric(c2, m, 1e-10);
    const check_every = @max(@as(usize, 1), opts.check_every);
    const eff_inner_tol = @min(opts.inner_tol, opts.tol);

    const cm = try computeConstMarginals(allocator, c1, n, c2, m, p, q);
    defer allocator.free(cm.c1_sq_p);
    defer allocator.free(cm.c2_sq_q);

    var c1_t: ?[]f64 = null;
    var c2_t: ?[]f64 = null;
    var c1t_sq_p: ?[]f64 = null;
    var c2t_sq_q: ?[]f64 = null;
    var tens_t: ?[]f64 = null;
    defer {
        if (c1_t) |buf| allocator.free(buf);
        if (c2_t) |buf| allocator.free(buf);
        if (c1t_sq_p) |buf| allocator.free(buf);
        if (c2t_sq_q) |buf| allocator.free(buf);
        if (tens_t) |buf| allocator.free(buf);
    }

    if (!sym) {
        c1_t = try allocator.alloc(f64, n * n);
        c2_t = try allocator.alloc(f64, m * m);
        c1t_sq_p = try allocator.alloc(f64, n);
        c2t_sq_q = try allocator.alloc(f64, m);
        tens_t = try allocator.alloc(f64, nm);
        for (0..n) |i| {
            for (0..n) |k| c1_t.?[k * n + i] = c1[i * n + k];
        }
        for (0..m) |j| {
            for (0..m) |l| c2_t.?[l * m + j] = c2[j * m + l];
        }
        for (0..n) |i| {
            var s: f64 = 0.0;
            for (0..n) |k| {
                const v = c1_t.?[i * n + k];
                s += v * v * p[k];
            }
            c1t_sq_p.?[i] = s;
        }
        for (0..m) |j| {
            var s: f64 = 0.0;
            for (0..m) |l| {
                const v = c2_t.?[j * m + l];
                s += v * v * q[l];
            }
            c2t_sq_q.?[j] = s;
        }
    }

    const t = try allocator.alloc(f64, nm);
    errdefer allocator.free(t);
    for (0..n) |i| {
        for (0..m) |j| t[i * m + j] = p[i] * q[j];
    }

    const tmp = try allocator.alloc(f64, nm);
    defer allocator.free(tmp);
    const prod = try allocator.alloc(f64, nm);
    defer allocator.free(prod);
    const tens = try allocator.alloc(f64, nm);
    defer allocator.free(tens);
    const grad = try allocator.alloc(f64, nm);
    defer allocator.free(grad);
    const delta = try allocator.alloc(f64, nm);
    defer allocator.free(delta);

    var iterations: usize = 0;
    var converged = false;
    var frob_err: f64 = std.math.inf(f64);

    while (iterations < opts.max_iter) {
        computeTensor(cm.c1_sq_p, cm.c2_sq_q, c1, c2, t, tmp, prod, tens, n, m);
        if (sym) {
            for (0..nm) |idx| grad[idx] = one_minus_alpha * m_mat[idx] + (2.0 * alpha) * tens[idx];
        } else {
            computeTensor(c1t_sq_p.?, c2t_sq_q.?, c1_t.?, c2_t.?, t, tmp, prod, tens_t.?, n, m);
            for (0..nm) |idx| grad[idx] = one_minus_alpha * m_mat[idx] + alpha * (tens[idx] + tens_t.?[idx]);
        }

        var f_t: f64 = 0.0;
        for (0..nm) |idx| f_t += (one_minus_alpha * m_mat[idx] + alpha * tens[idx]) * t[idx];

        var inner = try sinkhorn.solveCpu(allocator, p, q, grad, .{
            .eps = opts.eps,
            .max_iter = opts.inner_max_iter,
            .tol = eff_inner_tol,
            .check_every = check_every,
            .return_plan = true,
        });
        defer inner.deinit();

        const t_star = inner.plan.?;
        for (0..nm) |idx| delta[idx] = t_star[idx] - t[idx];

        // Exact closed-form quadratic line search along T + gamma * delta, gamma in [0, 1]:
        //   F(T + gamma * delta) = F(T) + gamma * b_lin + gamma^2 * a_quad
        var a_quad: f64 = 0.0;
        var b_lin: f64 = 0.0;
        if (alpha > 0.0) {
            matmul(c1, delta, tmp, n, n, m, false);
            matmul(tmp, c2, prod, n, m, m, true);
            var c1d_d: f64 = 0.0;
            var c1d_t: f64 = 0.0;
            var tens_d: f64 = 0.0;
            var m_d: f64 = 0.0;
            for (0..nm) |idx| {
                c1d_d += prod[idx] * delta[idx];
                c1d_t += prod[idx] * t[idx];
                tens_d += tens[idx] * delta[idx];
                m_d += m_mat[idx] * delta[idx];
            }
            a_quad = -2.0 * alpha * c1d_d;
            b_lin = one_minus_alpha * m_d + alpha * (tens_d - 2.0 * c1d_t);
        } else {
            for (0..nm) |idx| b_lin += m_mat[idx] * delta[idx];
        }

        const gamma: f64 = if (a_quad > 0.0)
            std.math.clamp(-b_lin / (2.0 * a_quad), 0.0, 1.0)
        else if (a_quad + b_lin < 0.0)
            1.0
        else
            0.0;

        var diff_sq: f64 = 0.0;
        for (0..nm) |idx| {
            const step = gamma * delta[idx];
            t[idx] += step;
            diff_sq += step * step;
        }
        frob_err = @sqrt(diff_sq);
        const df = -(a_quad * gamma * gamma + b_lin * gamma);
        iterations += 1;

        if (gamma == 0.0 or frob_err <= opts.tol or (df >= 0.0 and df <= opts.tol * (1.0 + @abs(f_t)))) {
            converged = true;
            break;
        }
    }

    computeTensor(cm.c1_sq_p, cm.c2_sq_q, c1, c2, t, tmp, prod, tens, n, m);
    var ot_cost: f64 = 0.0;
    var gw_cost: f64 = 0.0;
    for (0..nm) |idx| {
        ot_cost += m_mat[idx] * t[idx];
        gw_cost += tens[idx] * t[idx];
    }
    const lin_loss = one_minus_alpha * ot_cost;
    const quad_loss = alpha * gw_cost;

    return .{
        .allocator = allocator,
        .n = n,
        .m = m,
        .alpha = alpha,
        .fgw_dist = lin_loss + quad_loss,
        .lin_loss = lin_loss,
        .quad_loss = quad_loss,
        .ot_cost = ot_cost,
        .gw_cost = gw_cost,
        .iterations = iterations,
        .converged = converged,
        .frob_err = frob_err,
        .device_used = .cpu,
        .plan = t,
    };
}

/// Apple Metal GPU FP32 Fused Gromov-Wasserstein (symmetric `C1, C2`; supports `pgd` and `ppa`).
/// Keeps GW factorized matmuls, fused FGW gradient assembly, and inner Sinkhorn LSE loops
/// fully on GPU with zero per-step matrix round-trips.
pub fn solveMetalWithCtx(
    allocator: Allocator,
    ctx: *metal.OtContext,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    m_mat: []const f64,
    p: []const f64,
    q: []const f64,
    opts: Options,
) Error!Result {
    if (comptime !metal.enabled) return error.MetalUnavailable;
    try validate(c1, n, c2, m, m_mat, p, q, opts.alpha, opts.eps);

    const nm = n * m;
    const n_u32: u32 = @intCast(n);
    const m_u32: u32 = @intCast(m);
    const alpha_f32: f32 = @floatCast(opts.alpha);
    const inv_eps_f32: f32 = @floatCast(1.0 / opts.eps);
    const ppa_u32: u32 = if (opts.solver == .ppa) 1 else 0;
    const check_every = @max(@as(usize, 1), opts.check_every);
    // FP32 ULP floor: inner Sinkhorn row sums in f32 cannot reliably converge below ~1e-7.
    const eff_inner_tol = @max(@min(opts.inner_tol, opts.tol), 1e-6);
    const tg: usize = 256;

    const pool = metal.AutoreleasePool.push();
    defer pool.pop();

    var diag: metal.Diag = .{};
    const b_c1 = try ctx.dev.bufferUninit(n * n * @sizeOf(f32), &diag);
    defer b_c1.deinit();
    const b_c2 = try ctx.dev.bufferUninit(m * m * @sizeOf(f32), &diag);
    defer b_c2.deinit();
    const b_m = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_m.deinit();
    const b_c1p = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_c1p.deinit();
    const b_c2q = try ctx.dev.bufferUninit(m * @sizeOf(f32), &diag);
    defer b_c2q.deinit();
    const b_t = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_t.deinit();
    const b_log_t = try ctx.dev.bufferUninit(if (ppa_u32 != 0) nm * @sizeOf(f32) else 16, &diag);
    defer b_log_t.deinit();
    const b_tmp = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_tmp.deinit();
    const b_prod = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_prod.deinit();
    const b_tens = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_tens.deinit();
    const b_mr = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_mr.deinit();
    const b_mr_t = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_mr_t.deinit();
    const b_u = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_u.deinit();
    const b_v = try ctx.dev.bufferUninit(m * @sizeOf(f32), &diag);
    defer b_v.deinit();
    const b_log_p = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_log_p.deinit();
    const b_log_q = try ctx.dev.bufferUninit(m * @sizeOf(f32), &diag);
    defer b_log_q.deinit();
    const b_p = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_p.deinit();
    const b_row_err = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_row_err.deinit();
    const b_row_diff = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_row_diff.deinit();

    // Upload inputs once.
    const c1_f = b_c1.slice(f32);
    for (c1, 0..) |val, idx| c1_f[idx] = @floatCast(val);
    const c2_f = b_c2.slice(f32);
    for (c2, 0..) |val, idx| c2_f[idx] = @floatCast(val);
    const m_f = b_m.slice(f32);
    for (m_mat, 0..) |val, idx| m_f[idx] = @floatCast(val);

    const c1p_f = b_c1p.slice(f32);
    for (0..n) |i| {
        var s: f64 = 0.0;
        for (0..n) |k| {
            const v = c1[i * n + k];
            s += v * v * p[k];
        }
        c1p_f[i] = @floatCast(s);
    }
    const c2q_f = b_c2q.slice(f32);
    for (0..m) |j| {
        var s: f64 = 0.0;
        for (0..m) |l| {
            const v = c2[j * m + l];
            s += v * v * q[l];
        }
        c2q_f[j] = @floatCast(s);
    }

    const p_f = b_p.slice(f32);
    const lp_f = b_log_p.slice(f32);
    const u_f = b_u.slice(f32);
    for (p, 0..) |pi, i| {
        p_f[i] = @floatCast(pi);
        lp_f[i] = if (pi > 0.0) @floatCast(@log(pi)) else -std.math.inf(f32);
        u_f[i] = if (pi > 0.0) 0.0 else -std.math.inf(f32);
    }
    const lq_f = b_log_q.slice(f32);
    const v_f = b_v.slice(f32);
    for (q, 0..) |qj, j| {
        lq_f[j] = if (qj > 0.0) @floatCast(@log(qj)) else -std.math.inf(f32);
        v_f[j] = if (qj > 0.0) 0.0 else -std.math.inf(f32);
    }

    const t_f = b_t.slice(f32);
    for (0..n) |i| {
        for (0..m) |j| t_f[i * m + j] = @floatCast(p[i] * q[j]);
    }
    if (ppa_u32 != 0) {
        const lt_f = b_log_t.slice(f32);
        for (0..n) |i| {
            for (0..m) |j| {
                lt_f[i * m + j] = if (std.math.isFinite(lp_f[i]) and std.math.isFinite(lq_f[j]))
                    lp_f[i] + lq_f[j]
                else
                    -std.math.inf(f32);
            }
        }
    }

    var iterations: usize = 0;
    var converged = false;
    var frob_err: f64 = std.math.inf(f64);

    while (iterations < opts.max_iter) {
        for (0..n) |i| u_f[i] = if (p[i] > 0.0) 0.0 else -std.math.inf(f32);
        for (0..m) |j| v_f[j] = if (q[j] > 0.0) 0.0 else -std.math.inf(f32);

        // Phase 1: GW matmuls + FGW gradient combine + transpose Mr (all on GPU).
        {
            const cb = try ctx.dev.commandBuffer(&diag);
            const enc = try cb.encoder(&diag);

            enc.setPipeline(ctx.p_gw_matmul);
            enc.setBuffer(b_c1, 0, 0);
            enc.setBuffer(b_t, 0, 1);
            enc.setBuffer(b_tmp, 0, 2);
            enc.setValue(n_u32, 3);
            enc.setValue(n_u32, 4);
            enc.setValue(m_u32, 5);
            enc.setValue(@as(u32, 0), 6);
            enc.dispatchGroups(
                .{ .width = (m + 15) / 16, .height = (n + 15) / 16, .depth = 1 },
                .{ .width = 16, .height = 16, .depth = 1 },
            );

            enc.setPipeline(ctx.p_gw_matmul);
            enc.setBuffer(b_tmp, 0, 0);
            enc.setBuffer(b_c2, 0, 1);
            enc.setBuffer(b_prod, 0, 2);
            enc.setValue(n_u32, 3);
            enc.setValue(m_u32, 4);
            enc.setValue(m_u32, 5);
            enc.setValue(@as(u32, 1), 6);
            enc.dispatchGroups(
                .{ .width = (m + 15) / 16, .height = (n + 15) / 16, .depth = 1 },
                .{ .width = 16, .height = 16, .depth = 1 },
            );

            enc.setPipeline(ctx.p_fgw_combine);
            enc.setBuffer(b_c1p, 0, 0);
            enc.setBuffer(b_c2q, 0, 1);
            enc.setBuffer(b_prod, 0, 2);
            enc.setBuffer(b_m, 0, 3);
            enc.setBuffer(b_tens, 0, 4);
            enc.setBuffer(b_mr, 0, 5);
            enc.setBuffer(b_log_t, 0, 6);
            enc.setValue(n_u32, 7);
            enc.setValue(m_u32, 8);
            enc.setValue(alpha_f32, 9);
            enc.setValue(inv_eps_f32, 10);
            enc.setValue(ppa_u32, 11);
            enc.dispatchThreads(
                .{ .width = m, .height = n, .depth = 1 },
                .{ .width = 16, .height = 16, .depth = 1 },
            );

            enc.setPipeline(ctx.p_transpose);
            enc.setBuffer(b_mr, 0, 0);
            enc.setBuffer(b_mr_t, 0, 1);
            enc.setValue(n_u32, 2);
            enc.setValue(m_u32, 3);
            enc.dispatchGroups(
                .{ .width = (m + 15) / 16, .height = (n + 15) / 16, .depth = 1 },
                .{ .width = 16, .height = 16, .depth = 1 },
            );

            enc.end();
            cb.commit();
            try cb.wait(&diag);
        }

        // Phase 2: inner Sinkhorn LSE loop fully on GPU.
        var inner_iter: usize = 0;
        while (inner_iter < opts.inner_max_iter) {
            const steps = @min(check_every, opts.inner_max_iter - inner_iter);
            const cb = try ctx.dev.commandBuffer(&diag);
            const enc = try cb.encoder(&diag);

            for (0..steps) |_| {
                enc.setPipeline(ctx.p_row_lse);
                enc.setBuffer(b_mr, 0, 0);
                enc.setBuffer(b_v, 0, 1);
                enc.setBuffer(b_log_p, 0, 2);
                enc.setBuffer(b_u, 0, 3);
                enc.setValue(n_u32, 4);
                enc.setValue(m_u32, 5);
                enc.dispatchGroups(.{ .width = n }, .{ .width = tg });

                enc.setPipeline(ctx.p_col_lse);
                enc.setBuffer(b_mr_t, 0, 0);
                enc.setBuffer(b_u, 0, 1);
                enc.setBuffer(b_log_q, 0, 2);
                enc.setBuffer(b_v, 0, 3);
                enc.setValue(n_u32, 4);
                enc.setValue(m_u32, 5);
                enc.dispatchGroups(.{ .width = m }, .{ .width = tg });
            }

            enc.setPipeline(ctx.p_row_err);
            enc.setBuffer(b_mr, 0, 0);
            enc.setBuffer(b_u, 0, 1);
            enc.setBuffer(b_v, 0, 2);
            enc.setBuffer(b_p, 0, 3);
            enc.setBuffer(b_row_err, 0, 4);
            enc.setValue(n_u32, 5);
            enc.setValue(m_u32, 6);
            enc.dispatchGroups(.{ .width = n }, .{ .width = tg });

            enc.end();
            cb.commit();
            try cb.wait(&diag);

            inner_iter += steps;
            var max_e: f64 = 0.0;
            for (b_row_err.slice(f32)[0..n]) |e| {
                if (e > max_e) max_e = @floatCast(e);
            }
            if (max_e <= eff_inner_tol) break;
        }

        // Phase 3: update T (and log_t for PPA) in place and compute Frobenius delta on GPU.
        {
            const cb = try ctx.dev.commandBuffer(&diag);
            const enc = try cb.encoder(&diag);
            enc.setPipeline(ctx.p_fgw_plan_diff);
            enc.setBuffer(b_mr, 0, 0);
            enc.setBuffer(b_u, 0, 1);
            enc.setBuffer(b_v, 0, 2);
            enc.setBuffer(b_t, 0, 3);
            enc.setBuffer(b_log_t, 0, 4);
            enc.setBuffer(b_row_diff, 0, 5);
            enc.setValue(n_u32, 6);
            enc.setValue(m_u32, 7);
            enc.setValue(ppa_u32, 8);
            enc.dispatchGroups(.{ .width = n }, .{ .width = tg });
            enc.end();
            cb.commit();
            try cb.wait(&diag);
        }

        var diff_sq: f64 = 0.0;
        for (b_row_diff.slice(f32)[0..n]) |d| diff_sq += @floatCast(d);
        frob_err = @sqrt(diff_sq);
        iterations += 1;

        if (frob_err <= opts.tol) {
            converged = true;
            break;
        }
    }

    // Recompute exact GW tensor tens(T) for the final T on GPU.
    {
        const cb = try ctx.dev.commandBuffer(&diag);
        const enc = try cb.encoder(&diag);

        enc.setPipeline(ctx.p_gw_matmul);
        enc.setBuffer(b_c1, 0, 0);
        enc.setBuffer(b_t, 0, 1);
        enc.setBuffer(b_tmp, 0, 2);
        enc.setValue(n_u32, 3);
        enc.setValue(n_u32, 4);
        enc.setValue(m_u32, 5);
        enc.setValue(@as(u32, 0), 6);
        enc.dispatchGroups(
            .{ .width = (m + 15) / 16, .height = (n + 15) / 16, .depth = 1 },
            .{ .width = 16, .height = 16, .depth = 1 },
        );

        enc.setPipeline(ctx.p_gw_matmul);
        enc.setBuffer(b_tmp, 0, 0);
        enc.setBuffer(b_c2, 0, 1);
        enc.setBuffer(b_prod, 0, 2);
        enc.setValue(n_u32, 3);
        enc.setValue(m_u32, 4);
        enc.setValue(m_u32, 5);
        enc.setValue(@as(u32, 1), 6);
        enc.dispatchGroups(
            .{ .width = (m + 15) / 16, .height = (n + 15) / 16, .depth = 1 },
            .{ .width = 16, .height = 16, .depth = 1 },
        );

        enc.setPipeline(ctx.p_fgw_combine);
        enc.setBuffer(b_c1p, 0, 0);
        enc.setBuffer(b_c2q, 0, 1);
        enc.setBuffer(b_prod, 0, 2);
        enc.setBuffer(b_m, 0, 3);
        enc.setBuffer(b_tens, 0, 4);
        enc.setBuffer(b_mr, 0, 5);
        enc.setBuffer(b_log_t, 0, 6);
        enc.setValue(n_u32, 7);
        enc.setValue(m_u32, 8);
        enc.setValue(alpha_f32, 9);
        enc.setValue(inv_eps_f32, 10);
        enc.setValue(@as(u32, 0), 11);
        enc.dispatchThreads(
            .{ .width = m, .height = n, .depth = 1 },
            .{ .width = 16, .height = 16, .depth = 1 },
        );

        enc.end();
        cb.commit();
        try cb.wait(&diag);
    }

    const plan = try allocator.alloc(f64, nm);
    const tens_f = b_tens.slice(f32)[0..nm];
    var ot_cost: f64 = 0.0;
    var gw_cost: f64 = 0.0;
    for (0..nm) |idx| {
        const tv: f64 = @floatCast(t_f[idx]);
        plan[idx] = tv;
        ot_cost += tv * m_mat[idx];
        gw_cost += tv * @as(f64, @floatCast(tens_f[idx]));
    }
    const lin_loss = (1.0 - opts.alpha) * ot_cost;
    const quad_loss = opts.alpha * gw_cost;

    return .{
        .allocator = allocator,
        .n = n,
        .m = m,
        .alpha = opts.alpha,
        .fgw_dist = lin_loss + quad_loss,
        .lin_loss = lin_loss,
        .quad_loss = quad_loss,
        .ot_cost = ot_cost,
        .gw_cost = gw_cost,
        .iterations = iterations,
        .converged = converged,
        .frob_err = frob_err,
        .device_used = .metal,
        .plan = plan,
    };
}

/// NVIDIA CUDA GPU FP32 Fused Gromov-Wasserstein (symmetric `C1, C2`; supports `pgd` and `ppa`).
pub fn solveCudaWithCtx(
    allocator: Allocator,
    ctx: *cuda.OtContext,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    m_mat: []const f64,
    p: []const f64,
    q: []const f64,
    opts: Options,
) Error!Result {
    if (comptime !cuda.enabled) return error.CudaUnavailable;
    try validate(c1, n, c2, m, m_mat, p, q, opts.alpha, opts.eps);

    const nm = n * m;
    const n_u32: u32 = @intCast(n);
    const m_u32: u32 = @intCast(m);
    const alpha_f32: f32 = @floatCast(opts.alpha);
    const inv_eps_f32: f32 = @floatCast(1.0 / opts.eps);
    const ppa_u32: u32 = if (opts.solver == .ppa) 1 else 0;
    const check_every = @max(@as(usize, 1), opts.check_every);
    // FP32 ULP floor: inner Sinkhorn row sums in f32 cannot reliably converge below ~1e-7.
    const eff_inner_tol = @max(@min(opts.inner_tol, opts.tol), 1e-6);

    var diag: cuda.Diag = .{};
    try ctx.makeCurrent(&diag);

    const b_c1 = try ctx.allocBuffer(n * n * @sizeOf(f32), &diag);
    defer b_c1.deinit();
    const b_c2 = try ctx.allocBuffer(m * m * @sizeOf(f32), &diag);
    defer b_c2.deinit();
    const b_m = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_m.deinit();
    const b_c1p = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_c1p.deinit();
    const b_c2q = try ctx.allocBuffer(m * @sizeOf(f32), &diag);
    defer b_c2q.deinit();
    const b_t = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_t.deinit();
    const b_log_t = try ctx.allocBuffer(if (ppa_u32 != 0) nm * @sizeOf(f32) else 16, &diag);
    defer b_log_t.deinit();
    const b_tmp = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_tmp.deinit();
    const b_prod = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_prod.deinit();
    const b_tens = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_tens.deinit();
    const b_mr = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_mr.deinit();
    const b_mr_t = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_mr_t.deinit();
    const b_u = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_u.deinit();
    const b_v = try ctx.allocBuffer(m * @sizeOf(f32), &diag);
    defer b_v.deinit();
    const b_log_p = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_log_p.deinit();
    const b_log_q = try ctx.allocBuffer(m * @sizeOf(f32), &diag);
    defer b_log_q.deinit();
    const b_p = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_p.deinit();
    const b_row_err = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_row_err.deinit();
    const b_row_diff = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_row_diff.deinit();

    const h_c1 = try allocator.alloc(f32, n * n);
    defer allocator.free(h_c1);
    for (c1, 0..) |val, idx| h_c1[idx] = @floatCast(val);

    const h_c2 = try allocator.alloc(f32, m * m);
    defer allocator.free(h_c2);
    for (c2, 0..) |val, idx| h_c2[idx] = @floatCast(val);

    const h_m = try allocator.alloc(f32, nm);
    defer allocator.free(h_m);
    for (m_mat, 0..) |val, idx| h_m[idx] = @floatCast(val);

    const h_c1p = try allocator.alloc(f32, n);
    defer allocator.free(h_c1p);
    for (0..n) |i| {
        var s: f64 = 0.0;
        for (0..n) |k| {
            const v = c1[i * n + k];
            s += v * v * p[k];
        }
        h_c1p[i] = @floatCast(s);
    }

    const h_c2q = try allocator.alloc(f32, m);
    defer allocator.free(h_c2q);
    for (0..m) |j| {
        var s: f64 = 0.0;
        for (0..m) |l| {
            const v = c2[j * m + l];
            s += v * v * q[l];
        }
        h_c2q[j] = @floatCast(s);
    }

    const h_p = try allocator.alloc(f32, n);
    defer allocator.free(h_p);
    const h_lp = try allocator.alloc(f32, n);
    defer allocator.free(h_lp);
    const h_u_init = try allocator.alloc(f32, n);
    defer allocator.free(h_u_init);
    for (p, 0..) |pi, i| {
        h_p[i] = @floatCast(pi);
        h_lp[i] = if (pi > 0.0) @floatCast(@log(pi)) else -std.math.inf(f32);
        h_u_init[i] = if (pi > 0.0) 0.0 else -std.math.inf(f32);
    }

    const h_lq = try allocator.alloc(f32, m);
    defer allocator.free(h_lq);
    const h_v_init = try allocator.alloc(f32, m);
    defer allocator.free(h_v_init);
    for (q, 0..) |qj, j| {
        h_lq[j] = if (qj > 0.0) @floatCast(@log(qj)) else -std.math.inf(f32);
        h_v_init[j] = if (qj > 0.0) 0.0 else -std.math.inf(f32);
    }

    const h_t = try allocator.alloc(f32, nm);
    defer allocator.free(h_t);
    for (0..n) |i| {
        for (0..m) |j| h_t[i * m + j] = @floatCast(p[i] * q[j]);
    }

    try ctx.upload(b_c1, h_c1, &diag);
    try ctx.upload(b_c2, h_c2, &diag);
    try ctx.upload(b_m, h_m, &diag);
    try ctx.upload(b_c1p, h_c1p, &diag);
    try ctx.upload(b_c2q, h_c2q, &diag);
    try ctx.upload(b_p, h_p, &diag);
    try ctx.upload(b_log_p, h_lp, &diag);
    try ctx.upload(b_log_q, h_lq, &diag);
    try ctx.upload(b_t, h_t, &diag);

    if (ppa_u32 != 0) {
        const h_lt = try allocator.alloc(f32, nm);
        defer allocator.free(h_lt);
        for (0..n) |i| {
            for (0..m) |j| {
                h_lt[i * m + j] = if (std.math.isFinite(h_lp[i]) and std.math.isFinite(h_lq[j]))
                    h_lp[i] + h_lq[j]
                else
                    -std.math.inf(f32);
            }
        }
        try ctx.upload(b_log_t, h_lt, &diag);
    }

    const h_row_err = try allocator.alloc(f32, n);
    defer allocator.free(h_row_err);
    const h_row_diff = try allocator.alloc(f32, n);
    defer allocator.free(h_row_diff);

    var iterations: usize = 0;
    var converged = false;
    var frob_err: f64 = std.math.inf(f64);

    while (iterations < opts.max_iter) {
        try ctx.upload(b_u, h_u_init, &diag);
        try ctx.upload(b_v, h_v_init, &diag);

        try ctx.launchGwMatmul(b_c1, b_t, b_tmp, n_u32, n_u32, m_u32, 0, &diag);
        try ctx.launchGwMatmul(b_tmp, b_c2, b_prod, n_u32, m_u32, m_u32, 1, &diag);
        try ctx.launchFgwCombine(b_c1p, b_c2q, b_prod, b_m, b_tens, b_mr, b_log_t, n_u32, m_u32, alpha_f32, inv_eps_f32, ppa_u32, &diag);
        try ctx.launchTranspose(b_mr, b_mr_t, n_u32, m_u32, &diag);

        var inner_iter: usize = 0;
        while (inner_iter < opts.inner_max_iter) {
            const steps = @min(check_every, opts.inner_max_iter - inner_iter);
            for (0..steps) |_| {
                try ctx.launchRowLse(b_mr, b_v, b_log_p, b_u, n_u32, m_u32, &diag);
                try ctx.launchColLse(b_mr_t, b_u, b_log_q, b_v, n_u32, m_u32, &diag);
            }
            try ctx.launchRowErr(b_mr, b_u, b_v, b_p, b_row_err, n_u32, m_u32, &diag);
            try ctx.download(h_row_err, b_row_err, &diag);
            try ctx.sync(&diag);

            inner_iter += steps;
            var max_e: f64 = 0.0;
            for (h_row_err) |e| {
                if (e > max_e) max_e = @floatCast(e);
            }
            if (max_e <= eff_inner_tol) break;
        }

        try ctx.launchFgwPlanDiff(b_mr, b_u, b_v, b_t, b_log_t, b_row_diff, n_u32, m_u32, ppa_u32, &diag);
        try ctx.download(h_row_diff, b_row_diff, &diag);
        try ctx.sync(&diag);

        var diff_sq: f64 = 0.0;
        for (h_row_diff) |d| diff_sq += @floatCast(d);
        frob_err = @sqrt(diff_sq);
        iterations += 1;

        if (frob_err <= opts.tol) {
            converged = true;
            break;
        }
    }

    try ctx.launchGwMatmul(b_c1, b_t, b_tmp, n_u32, n_u32, m_u32, 0, &diag);
    try ctx.launchGwMatmul(b_tmp, b_c2, b_prod, n_u32, m_u32, m_u32, 1, &diag);
    try ctx.launchFgwCombine(b_c1p, b_c2q, b_prod, b_m, b_tens, b_mr, b_log_t, n_u32, m_u32, alpha_f32, inv_eps_f32, 0, &diag);

    const h_tens_out = try allocator.alloc(f32, nm);
    defer allocator.free(h_tens_out);
    try ctx.download(h_t, b_t, &diag);
    try ctx.download(h_tens_out, b_tens, &diag);
    try ctx.sync(&diag);

    const plan = try allocator.alloc(f64, nm);
    var ot_cost: f64 = 0.0;
    var gw_cost: f64 = 0.0;
    for (0..nm) |idx| {
        const tv: f64 = @floatCast(h_t[idx]);
        plan[idx] = tv;
        ot_cost += tv * m_mat[idx];
        gw_cost += tv * @as(f64, @floatCast(h_tens_out[idx]));
    }
    const lin_loss = (1.0 - opts.alpha) * ot_cost;
    const quad_loss = opts.alpha * gw_cost;

    return .{
        .allocator = allocator,
        .n = n,
        .m = m,
        .alpha = opts.alpha,
        .fgw_dist = lin_loss + quad_loss,
        .lin_loss = lin_loss,
        .quad_loss = quad_loss,
        .ot_cost = ot_cost,
        .gw_cost = gw_cost,
        .iterations = iterations,
        .converged = converged,
        .frob_err = frob_err,
        .device_used = .cuda,
        .plan = plan,
    };
}

// ---------------------------------------------------------------------------
// Point-cloud + feature I/O and distance / feature cost matrix builders
// ---------------------------------------------------------------------------

/// Load a 3D point cloud with optional physicochemical feature columns from:
/// - `.npy` (2D float32/float64 C-order array `[N, D]` with `D >= 3`: cols `0..3` = xyz, `3..D` = features)
/// - `.jsonl` / `.ndjson` (array `[x, y, z, f0, ...]` or object `{"x","y","z","features":[...],"weight":...}` or `{"coords":[x,y,z],...}`)
/// - `.csv` / `.tsv` (numeric columns `0..3` = xyz, `3..D` = features; non-numeric header row is auto-skipped)
pub fn loadPointCloud(allocator: Allocator, io: std.Io, path: []const u8) !PointCloud {
    const bytes = try commons.io.file.readFileOnce(allocator, io, path);
    defer allocator.free(bytes);

    if (bytes.len >= 6 and std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) {
        var mat = try ensemble.loadMatrixNpy(allocator, bytes);
        defer mat.deinit();
        return pointCloudFromMatrix(allocator, &mat);
    }
    if (std.mem.endsWith(u8, path, ".jsonl") or std.mem.endsWith(u8, path, ".ndjson")) {
        return loadPointCloudJsonl(allocator, bytes);
    }
    const delim: u8 = if (std.mem.endsWith(u8, path, ".tsv")) '\t' else ',';
    return loadPointCloudCsv(allocator, bytes, delim);
}

fn pointCloudFromMatrix(allocator: Allocator, mat: *const ensemble.Matrix) !PointCloud {
    if (mat.rows == 0 or mat.cols < 3) return error.InvalidPointCloud;
    const n = mat.rows;
    const d = mat.cols - 3;
    const coords = try allocator.alloc(f64, n * 3);
    errdefer allocator.free(coords);
    const features = try allocator.alloc(f64, n * d);
    errdefer allocator.free(features);

    for (0..n) |i| {
        coords[i * 3 + 0] = mat.at(i, 0);
        coords[i * 3 + 1] = mat.at(i, 1);
        coords[i * 3 + 2] = mat.at(i, 2);
        for (0..d) |k| {
            features[i * d + k] = mat.at(i, 3 + k);
        }
    }
    return .{
        .allocator = allocator,
        .n_points = n,
        .n_features = d,
        .coords = coords,
        .features = features,
        .weights = null,
    };
}

pub fn loadPointCloudCsv(allocator: Allocator, bytes: []const u8, delimiter: u8) !PointCloud {
    var it = commons.io.csv.RowIterator.init(allocator, bytes, .{ .delimiter = delimiter });
    defer it.deinit();

    var coords: std.ArrayList(f64) = .empty;
    errdefer coords.deinit(allocator);
    var features: std.ArrayList(f64) = .empty;
    errdefer features.deinit(allocator);

    var n_points: usize = 0;
    var n_cols: ?usize = null;
    var first_non_empty = true;

    while (try it.next()) |fields| {
        if (fields.len == 0) continue;
        if (fields.len == 1 and std.mem.trim(u8, fields[0], " \t\r").len == 0) continue;

        if (first_non_empty) {
            first_non_empty = false;
            // Skip header line if any cell in the first row is not a valid finite float.
            var is_header = false;
            for (fields) |f| {
                const t = std.mem.trim(u8, f, " \t\r");
                _ = commons.io.fast_parse.parseFloat(t) catch {
                    is_header = true;
                    break;
                };
            }
            if (is_header) continue;
        }

        if (fields.len < 3) return error.InvalidPointCloud;
        if (n_cols) |c| {
            if (fields.len != c) return error.InvalidPointCloud;
        } else {
            n_cols = fields.len;
        }

        for (0..3) |c| {
            const t = std.mem.trim(u8, fields[c], " \t\r");
            const v = commons.io.fast_parse.parseFloat(t) catch return error.InvalidPointCloud;
            if (!std.math.isFinite(v)) return error.NonFiniteInput;
            try coords.append(allocator, v);
        }
        for (3..fields.len) |c| {
            const t = std.mem.trim(u8, fields[c], " \t\r");
            const v = commons.io.fast_parse.parseFloat(t) catch return error.InvalidPointCloud;
            if (!std.math.isFinite(v)) return error.NonFiniteInput;
            try features.append(allocator, v);
        }
        n_points += 1;
    }

    if (n_points == 0 or n_cols == null) return error.InvalidPointCloud;
    return .{
        .allocator = allocator,
        .n_points = n_points,
        .n_features = n_cols.? - 3,
        .coords = try coords.toOwnedSlice(allocator),
        .features = try features.toOwnedSlice(allocator),
        .weights = null,
    };
}

fn jsonFloat(val: std.json.Value) !f64 {
    return switch (val) {
        .float => |f| if (std.math.isFinite(f)) f else error.NonFiniteInput,
        .integer => |i| @floatFromInt(i),
        .number_string => |s| commons.io.fast_parse.parseFloat(s) catch error.InvalidPointCloud,
        else => error.InvalidPointCloud,
    };
}

pub fn loadPointCloudJsonl(allocator: Allocator, bytes: []const u8) !PointCloud {
    var it = commons.io.jsonl.LineIterator.init(bytes);

    var coords: std.ArrayList(f64) = .empty;
    errdefer coords.deinit(allocator);
    var features: std.ArrayList(f64) = .empty;
    errdefer features.deinit(allocator);
    var weights: std.ArrayList(f64) = .empty;
    errdefer weights.deinit(allocator);

    var n_points: usize = 0;
    var n_features: ?usize = null;
    var has_weights = false;

    while (try it.nextValue(allocator)) |parsed_const| {
        var parsed = parsed_const;
        defer parsed.deinit();

        switch (parsed.value) {
            .array => |arr| {
                if (arr.items.len < 3) return error.InvalidPointCloud;
                const d = arr.items.len - 3;
                if (n_features) |nf| {
                    if (nf != d) return error.InvalidPointCloud;
                } else {
                    n_features = d;
                }
                for (0..3) |c| try coords.append(allocator, try jsonFloat(arr.items[c]));
                for (3..arr.items.len) |c| try features.append(allocator, try jsonFloat(arr.items[c]));
                if (has_weights) try weights.append(allocator, 1.0);
            },
            .object => |obj| {
                // Coordinates: either {"x","y","z"} or {"coords"/"pos"/"xyz": [x,y,z]}
                if (obj.get("coords") orelse obj.get("pos") orelse obj.get("xyz")) |cv| {
                    if (cv != .array or cv.array.items.len != 3) return error.InvalidPointCloud;
                    for (0..3) |c| try coords.append(allocator, try jsonFloat(cv.array.items[c]));
                } else if (obj.get("x") != null and obj.get("y") != null and obj.get("z") != null) {
                    try coords.append(allocator, try jsonFloat(obj.get("x").?));
                    try coords.append(allocator, try jsonFloat(obj.get("y").?));
                    try coords.append(allocator, try jsonFloat(obj.get("z").?));
                } else {
                    return error.InvalidPointCloud;
                }

                // Features: optional array under "features" or "feat"
                const fv_opt = obj.get("features") orelse obj.get("feat");
                if (fv_opt) |fv| {
                    if (fv != .array) return error.InvalidPointCloud;
                    const d = fv.array.items.len;
                    if (n_features) |nf| {
                        if (nf != d) return error.InvalidPointCloud;
                    } else {
                        n_features = d;
                    }
                    for (fv.array.items) |item| try features.append(allocator, try jsonFloat(item));
                } else {
                    if (n_features) |nf| {
                        if (nf != 0) return error.InvalidPointCloud;
                    } else {
                        n_features = 0;
                    }
                }

                // Optional per-point weight under "weight" or "w"
                if (obj.get("weight") orelse obj.get("w")) |wv| {
                    if (!has_weights and n_points > 0) {
                        for (0..n_points) |_| try weights.append(allocator, 1.0);
                    }
                    has_weights = true;
                    const w = try jsonFloat(wv);
                    if (w < 0.0) return error.InvalidWeights;
                    try weights.append(allocator, w);
                } else if (has_weights) {
                    try weights.append(allocator, 1.0);
                }
            },
            else => return error.InvalidPointCloud,
        }
        n_points += 1;
    }

    if (n_points == 0) return error.InvalidPointCloud;
    const weights_slice: ?[]f64 = if (has_weights) blk: {
        const ws = try weights.toOwnedSlice(allocator);
        var s: f64 = 0.0;
        for (ws) |w| s += w;
        if (s <= 0.0) {
            allocator.free(ws);
            return error.InvalidWeights;
        }
        for (ws) |*w| w.* /= s;
        break :blk ws;
    } else null;

    return .{
        .allocator = allocator,
        .n_points = n_points,
        .n_features = n_features orelse 0,
        .coords = try coords.toOwnedSlice(allocator),
        .features = try features.toOwnedSlice(allocator),
        .weights = weights_slice,
    };
}

/// Build symmetric Euclidean distance matrix `C` (`n x n`) from 3D coordinates `[n * 3]`.
/// When `normalize` is true, divides `C` by its maximum entry (if `> 0`) for scale-invariant comparison.
pub fn buildDistanceMatrix(
    allocator: Allocator,
    coords: []const f64,
    n: usize,
    normalize: bool,
) Allocator.Error![]f64 {
    const out = try allocator.alloc(f64, n * n);
    var max_d: f64 = 0.0;
    for (0..n) |i| {
        out[i * n + i] = 0.0;
        const x1 = coords[i * 3 + 0];
        const y1 = coords[i * 3 + 1];
        const z1 = coords[i * 3 + 2];
        for (i + 1..n) |j| {
            const dx = x1 - coords[j * 3 + 0];
            const dy = y1 - coords[j * 3 + 1];
            const dz = z1 - coords[j * 3 + 2];
            const d = @sqrt(dx * dx + dy * dy + dz * dz);
            out[i * n + j] = d;
            out[j * n + i] = d;
            if (d > max_d) max_d = d;
        }
    }
    if (normalize and max_d > 0.0) {
        const inv = 1.0 / max_d;
        for (out) |*v| v.* *= inv;
    }
    return out;
}

/// Build cross-domain feature cost matrix `M` (`n x m`) from feature arrays
/// `f1` (`[n * dim]`) and `f2` (`[m * dim]`).
pub fn buildFeatureCostMatrix(
    allocator: Allocator,
    f1: []const f64,
    n: usize,
    f2: []const f64,
    m: usize,
    dim: usize,
    metric: FeatureMetric,
    normalize: bool,
) Allocator.Error![]f64 {
    const out = try allocator.alloc(f64, n * m);
    if (dim == 0) {
        @memset(out, 0.0);
        return out;
    }
    var max_v: f64 = 0.0;
    for (0..n) |i| {
        const r1 = f1[i * dim .. (i + 1) * dim];
        for (0..m) |j| {
            const r2 = f2[j * dim .. (j + 1) * dim];
            var sq: f64 = 0.0;
            for (0..dim) |d| {
                const diff = r1[d] - r2[d];
                sq += diff * diff;
            }
            const val = switch (metric) {
                .sqeuclidean => sq,
                .euclidean => @sqrt(sq),
            };
            out[i * m + j] = val;
            if (val > max_v) max_v = val;
        }
    }
    if (normalize and max_v > 0.0) {
        const inv = 1.0 / max_v;
        for (out) |*v| v.* *= inv;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "fgw boundary reductions: alpha=0 equals Sinkhorn OT, alpha=1 equals GW" {
    const alloc = std.testing.allocator;
    const c1 = [_]f64{
        0.0, 0.4, 0.9,
        0.4, 0.0, 0.6,
        0.9, 0.6, 0.0,
    };
    const c2 = [_]f64{
        0.0, 0.5, 0.8, 1.0,
        0.5, 0.0, 0.4, 0.7,
        0.8, 0.4, 0.0, 0.3,
        1.0, 0.7, 0.3, 0.0,
    };
    const m_mat = [_]f64{
        0.1, 0.8, 0.5, 0.9,
        0.7, 0.2, 0.4, 0.6,
        0.9, 0.5, 0.1, 0.3,
    };
    const p = [_]f64{ 0.2, 0.5, 0.3 };
    const q = [_]f64{ 0.1, 0.4, 0.2, 0.3 };

    // alpha = 0.0 -> identical to Sinkhorn OT on M
    var fgw0 = try solveCpu(alloc, &c1, 3, &c2, 4, &m_mat, &p, &q, .{
        .alpha = 0.0,
        .eps = 0.1,
        .tol = 1e-12,
        .max_iter = 500,
    });
    defer fgw0.deinit();

    var ot_ref = try sinkhorn.solveCpu(alloc, &p, &q, &m_mat, .{
        .eps = 0.1,
        .tol = 1e-12,
        .max_iter = 2000,
        .return_plan = true,
    });
    defer ot_ref.deinit();

    try std.testing.expectApproxEqAbs(ot_ref.cost, fgw0.fgw_dist, 1e-13);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), fgw0.quad_loss, 1e-15);
    for (0..12) |i| {
        try std.testing.expectApproxEqAbs(ot_ref.plan.?[i], fgw0.plan[i], 1e-13);
    }

    // alpha = 1.0 -> identical to GW on (C1, C2)
    var fgw1 = try solveCpu(alloc, &c1, 3, &c2, 4, &m_mat, &p, &q, .{
        .alpha = 1.0,
        .eps = 0.2,
        .tol = 1e-11,
        .inner_tol = 1e-11,
        .max_iter = 500,
    });
    defer fgw1.deinit();

    var gw_ref = try gw.solveCpu(alloc, &c1, 3, &c2, 4, &p, &q, .{
        .eps = 0.2,
        .tol = 1e-11,
        .inner_tol = 1e-11,
        .max_iter = 500,
    });
    defer gw_ref.deinit();

    try std.testing.expectApproxEqAbs(gw_ref.gw_dist, fgw1.fgw_dist, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), fgw1.lin_loss, 1e-15);
    for (0..12) |i| {
        try std.testing.expectApproxEqAbs(gw_ref.plan[i], fgw1.plan[i], 1e-12);
    }
}

test "fgw symmetry under swapping (C1, p) <-> (C2, q) with M^T" {
    const alloc = std.testing.allocator;
    const c1 = [_]f64{
        0.0, 0.4, 0.9,
        0.4, 0.0, 0.6,
        0.9, 0.6, 0.0,
    };
    const c2 = [_]f64{
        0.0, 0.5, 0.8, 1.0,
        0.5, 0.0, 0.4, 0.7,
        0.8, 0.4, 0.0, 0.3,
        1.0, 0.7, 0.3, 0.0,
    };
    const m_mat = [_]f64{
        0.1, 0.8, 0.5, 0.9,
        0.7, 0.2, 0.4, 0.6,
        0.9, 0.5, 0.1, 0.3,
    };
    var m_t: [12]f64 = undefined;
    for (0..3) |i| {
        for (0..4) |j| m_t[j * 3 + i] = m_mat[i * 4 + j];
    }
    const p = [_]f64{ 0.2, 0.5, 0.3 };
    const q = [_]f64{ 0.1, 0.4, 0.2, 0.3 };

    var r1 = try solveCpu(alloc, &c1, 3, &c2, 4, &m_mat, &p, &q, .{ .alpha = 0.4, .eps = 0.15, .tol = 1e-12 });
    defer r1.deinit();
    var r2 = try solveCpu(alloc, &c2, 4, &c1, 3, &m_t, &q, &p, .{ .alpha = 0.4, .eps = 0.15, .tol = 1e-12 });
    defer r2.deinit();

    try std.testing.expectApproxEqAbs(r1.fgw_dist, r2.fgw_dist, 1e-11);
    try std.testing.expectApproxEqAbs(r1.lin_loss, r2.lin_loss, 1e-11);
    try std.testing.expectApproxEqAbs(r1.quad_loss, r2.quad_loss, 1e-11);
}

test "fgw validation rejects invalid alpha, non-simplex marginals, and negative costs" {
    const alloc = std.testing.allocator;
    const c = [_]f64{ 0.0, 1.0, 1.0, 0.0 };
    const m = [_]f64{ 0.0, 1.0, 1.0, 0.0 };
    const neg_m = [_]f64{ 0.0, -0.1, 1.0, 0.0 };
    const p = [_]f64{ 0.5, 0.5 };
    const bad_p = [_]f64{ 0.5, 0.7 };

    try std.testing.expectError(error.InvalidAlpha, solveCpu(alloc, &c, 2, &c, 2, &m, &p, &p, .{ .alpha = -0.01 }));
    try std.testing.expectError(error.InvalidAlpha, solveCpu(alloc, &c, 2, &c, 2, &m, &p, &p, .{ .alpha = 1.01 }));
    try std.testing.expectError(error.InvalidWeights, solveCpu(alloc, &c, 2, &c, 2, &m, &bad_p, &p, .{ .alpha = 0.5 }));
    try std.testing.expectError(error.NegativeCost, solveCpu(alloc, &c, 2, &c, 2, &neg_m, &p, &p, .{ .alpha = 0.5 }));
    try std.testing.expectError(error.InvalidEpsilon, solveCpu(alloc, &c, 2, &c, 2, &m, &p, &p, .{ .alpha = 0.5, .eps = 0.0 }));
}

test "fgw PPA and CG solvers converge and produce lower unregularized cost than PGD" {
    const alloc = std.testing.allocator;
    const c1 = [_]f64{
        0.0, 0.4, 0.9,
        0.4, 0.0, 0.6,
        0.9, 0.6, 0.0,
    };
    const c2 = [_]f64{
        0.0, 0.5, 0.8, 1.0,
        0.5, 0.0, 0.4, 0.7,
        0.8, 0.4, 0.0, 0.3,
        1.0, 0.7, 0.3, 0.0,
    };
    const m_mat = [_]f64{
        0.1, 0.8, 0.5, 0.9,
        0.7, 0.2, 0.4, 0.6,
        0.9, 0.5, 0.1, 0.3,
    };
    const p = [_]f64{ 0.2, 0.5, 0.3 };
    const q = [_]f64{ 0.1, 0.4, 0.2, 0.3 };

    var pgd = try solveCpu(alloc, &c1, 3, &c2, 4, &m_mat, &p, &q, .{ .solver = .pgd, .alpha = 0.5, .eps = 0.2, .tol = 1e-10 });
    defer pgd.deinit();
    var ppa = try solveCpu(alloc, &c1, 3, &c2, 4, &m_mat, &p, &q, .{ .solver = .ppa, .alpha = 0.5, .eps = 0.1, .tol = 1e-9, .max_iter = 1000 });
    defer ppa.deinit();
    var cg = try solveCpu(alloc, &c1, 3, &c2, 4, &m_mat, &p, &q, .{ .solver = .cg, .alpha = 0.5, .eps = 0.01, .tol = 1e-9, .max_iter = 200 });
    defer cg.deinit();

    try std.testing.expect(ppa.fgw_dist >= 0.0);
    try std.testing.expect(cg.fgw_dist >= 0.0);
    try std.testing.expect(ppa.fgw_dist <= pgd.fgw_dist + 1e-9);
    try std.testing.expect(cg.fgw_dist <= pgd.fgw_dist + 1e-9);
}

test "fgw Metal GPU matches CPU FP64 across alpha values" {
    if (comptime !metal.enabled) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const n: usize = 32;
    const c1 = try alloc.alloc(f64, n * n);
    defer alloc.free(c1);
    const c2 = try alloc.alloc(f64, n * n);
    defer alloc.free(c2);
    const m_mat = try alloc.alloc(f64, n * n);
    defer alloc.free(m_mat);

    for (0..n) |i| {
        for (0..n) |j| {
            const d: f64 = @floatFromInt(@as(isize, @intCast(i)) - @as(isize, @intCast(j)));
            const nf: f64 = @floatFromInt(n);
            c1[i * n + j] = @abs(d) / nf;
            c2[i * n + j] = @abs(d) * 1.15 / nf;
            m_mat[i * n + j] = (d * d) / (nf * nf);
        }
    }
    const p = try sinkhorn.uniformWeights(alloc, n);
    defer alloc.free(p);

    for ([_]f64{ 0.0, 0.25, 0.5, 0.75, 1.0 }) |alpha| {
        var cpu = try solveCpu(alloc, c1, n, c2, n, m_mat, p, p, .{
            .alpha = alpha,
            .eps = 0.05,
            .tol = 1e-9,
            .max_iter = 200,
        });
        defer cpu.deinit();

        var gpu = solve(alloc, c1, n, c2, n, m_mat, p, p, .{
            .alpha = alpha,
            .eps = 0.05,
            .tol = 1e-5,
            .max_iter = 200,
            .device = .metal,
        }) catch |err| {
            if (err == error.MetalUnavailable) return error.SkipZigTest;
            return err;
        };
        defer gpu.deinit();

        try std.testing.expectApproxEqAbs(cpu.fgw_dist, gpu.fgw_dist, 1e-5);
    }
}

test "loadPointCloudCsv and loadPointCloudJsonl parse coordinates and features" {
    const alloc = std.testing.allocator;
    const csv =
        \\x,y,z,hydro,charge
        \\0.0,0.0,0.0,1.0,-0.5
        \\3.0,4.0,0.0,2.0,0.5
        \\
    ;
    var pc = try loadPointCloudCsv(alloc, csv, ',');
    defer pc.deinit();
    try std.testing.expectEqual(@as(usize, 2), pc.n_points);
    try std.testing.expectEqual(@as(usize, 2), pc.n_features);

    const c_mat = try buildDistanceMatrix(alloc, pc.coords, pc.n_points, false);
    defer alloc.free(c_mat);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), c_mat[1], 1e-12);

    const c_norm = try buildDistanceMatrix(alloc, pc.coords, pc.n_points, true);
    defer alloc.free(c_norm);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), c_norm[1], 1e-12);

    const jsonl_src =
        \\{"x": 0.0, "y": 0.0, "z": 0.0, "features": [1.0, -0.5], "weight": 2.0}
        \\{"coords": [3.0, 4.0, 0.0], "features": [2.0, 0.5], "weight": 6.0}
        \\
    ;
    var pc_j = try loadPointCloudJsonl(alloc, jsonl_src);
    defer pc_j.deinit();
    try std.testing.expectEqual(@as(usize, 2), pc_j.n_points);
    try std.testing.expectEqual(@as(usize, 2), pc_j.n_features);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), pc_j.weights.?[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), pc_j.weights.?[1], 1e-12);
}
