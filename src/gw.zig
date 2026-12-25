//! Entropic Gromov-Wasserstein distance & coupling (Peyré, Cuturi & Solomon
//! 2016, ICML).
//!
//! Uses squared loss `L(a, b) = (a - b)^2`, factorized in `O(n^2 m + n m^2)`
//! per outer iteration via two matrix multiplications:
//!   constC[i,j] = sum_k C1[i,k]^2 * p[k] + sum_l C2[j,l]^2 * q[l]
//!   tens(T)     = constC - 2 * C1 * T * C2^T
//!   grad(T)     = 2 * tens(T)   (note: matches POT `gwggrad` & Prop. 2 correction)
//!   T^{t+1}     = Sinkhorn_eps(p, q, grad(T^t))
//!   gw_dist     = <tens(T), T>
//!
//! Supports symmetric and asymmetric `C1, C2` on CPU FP64, and symmetric `C1, C2`
//! fully on Apple Metal GPU FP32 (keeping matmuls and Sinkhorn iterations on GPU).

const std = @import("std");
const Allocator = std.mem.Allocator;
const sinkhorn = @import("sinkhorn.zig");
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

pub const Error = error{
    NotSquare,
} || sinkhorn.Error;

pub const Options = struct {
    eps: f64 = 0.1,
    max_iter: usize = 500,
    tol: f64 = 1e-9,
    inner_max_iter: usize = 1000,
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
    /// Gromov-Wasserstein squared-loss distortion `<constC - 2 C1 T C2^T, T>`.
    gw_dist: f64,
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

fn isSymmetric(c: []const f64, n: usize, atol: f64) bool {
    for (0..n) |i| {
        for (i + 1..n) |j| {
            if (@abs(c[i * n + j] - c[j * n + i]) > atol) return false;
        }
    }
    return true;
}

fn validate(c1: []const f64, n: usize, c2: []const f64, m: usize, p: []const f64, q: []const f64, eps: f64) Error!void {
    if (n == 0 or m == 0) return error.EmptyInput;
    if (c1.len != n * n or c2.len != m * m) return error.NotSquare;
    if (p.len != n or q.len != m) return error.ShapeMismatch;
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidEpsilon;
    for (p) |w| {
        if (!std.math.isFinite(w) or w < 0.0) return error.InvalidWeights;
    }
    for (q) |w| {
        if (!std.math.isFinite(w) or w < 0.0) return error.InvalidWeights;
    }
    for (c1) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
    }
    for (c2) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteInput;
    }
}

pub fn solve(
    allocator: Allocator,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    p: []const f64,
    q: []const f64,
    opts: Options,
) Error!Result {
    try validate(c1, n, c2, m, p, q, opts.eps);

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
            return solveMetalWithCtx(allocator, ctx, c1, n, c2, m, p, q, opts);
        }
        var diag: metal.Diag = .{};
        var ctx = metal.OtContext.init(&diag) catch |err| {
            if (opts.device == .metal) return err;
            return solveCpu(allocator, c1, n, c2, m, p, q, opts);
        };
        defer ctx.deinit();
        return solveMetalWithCtx(allocator, &ctx, c1, n, c2, m, p, q, opts);
    }

    if (use_cuda) {
        if (opts.cuda_ctx) |ctx| {
            return solveCudaWithCtx(allocator, ctx, c1, n, c2, m, p, q, opts);
        }
        var diag: cuda.Diag = .{};
        var ctx = cuda.OtContext.init(&diag) catch |err| {
            if (opts.device == .cuda) return err;
            return solveCpu(allocator, c1, n, c2, m, p, q, opts);
        };
        defer ctx.deinit();
        return solveCudaWithCtx(allocator, &ctx, c1, n, c2, m, p, q, opts);
    }

    return solveCpu(allocator, c1, n, c2, m, p, q, opts);
}

fn matmul(a: []const f64, b: []const f64, out: []f64, m: usize, k: usize, n: usize, trans_b: bool) void {
    @memset(out, 0.0);
    if (!trans_b) {
        // ikj loop order for cache locality.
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

/// CPU FP64 Entropic Gromov-Wasserstein via Projected Gradient Descent (matching POT).
pub fn solveCpu(
    allocator: Allocator,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    p: []const f64,
    q: []const f64,
    opts: Options,
) Error!Result {
    try validate(c1, n, c2, m, p, q, opts.eps);

    const nm = n * m;
    const sym = isSymmetric(c1, n, 1e-10) and isSymmetric(c2, m, 1e-10);
    const check_every = @max(@as(usize, 1), opts.check_every);

    // Precompute constant terms: c1_sq_p[i] = sum_k C1[i,k]^2 * p[k], c2_sq_q[j] = sum_l C2[j,l]^2 * q[l]
    const c1_sq_p = try allocator.alloc(f64, n);
    defer allocator.free(c1_sq_p);
    for (0..n) |i| {
        var s: f64 = 0.0;
        for (0..n) |k| {
            const v = c1[i * n + k];
            s += v * v * p[k];
        }
        c1_sq_p[i] = s;
    }

    const c2_sq_q = try allocator.alloc(f64, m);
    defer allocator.free(c2_sq_q);
    for (0..m) |j| {
        var s: f64 = 0.0;
        for (0..m) |l| {
            const v = c2[j * m + l];
            s += v * v * q[l];
        }
        c2_sq_q[j] = s;
    }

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

    var iterations: usize = 0;
    var converged = false;
    var frob_err: f64 = std.math.inf(f64);

    while (iterations < opts.max_iter) {
        computeTensor(c1_sq_p, c2_sq_q, c1, c2, t, tmp, prod, tens, n, m);
        if (sym) {
            for (0..nm) |idx| grad[idx] = 2.0 * tens[idx];
        } else {
            computeTensor(c1t_sq_p.?, c2t_sq_q.?, c1_t.?, c2_t.?, t, tmp, prod, tens_t.?, n, m);
            for (0..nm) |idx| grad[idx] = tens[idx] + tens_t.?[idx];
        }

        var inner = try sinkhorn.solveCpu(allocator, p, q, grad, .{
            .eps = opts.eps,
            .max_iter = opts.inner_max_iter,
            .tol = opts.inner_tol,
            .check_every = check_every,
            .return_plan = true,
        });
        defer inner.deinit();

        const t_new = inner.plan.?;
        const check_now = (iterations % check_every == 0) or (iterations + 1 == opts.max_iter);
        if (check_now) {
            var diff_sq: f64 = 0.0;
            for (0..nm) |idx| {
                const d = t_new[idx] - t[idx];
                diff_sq += d * d;
            }
            frob_err = @sqrt(diff_sq);
        }
        @memcpy(t, t_new);
        iterations += 1;

        if (check_now and frob_err <= opts.tol) {
            converged = true;
            break;
        }
    }

    computeTensor(c1_sq_p, c2_sq_q, c1, c2, t, tmp, prod, tens, n, m);
    var gw_dist: f64 = 0.0;
    for (0..nm) |idx| gw_dist += tens[idx] * t[idx];

    return .{
        .allocator = allocator,
        .n = n,
        .m = m,
        .gw_dist = gw_dist,
        .iterations = iterations,
        .converged = converged,
        .frob_err = frob_err,
        .device_used = .cpu,
        .plan = t,
    };
}

/// Apple Metal GPU FP32 Entropic Gromov-Wasserstein (symmetric `C1, C2`).
/// Both GW factorized matmuls (`C1 * T * C2^T`) and inner Sinkhorn LSE loops
/// execute fully on GPU with zero per-step matrix round-trips.
pub fn solveMetalWithCtx(
    allocator: Allocator,
    ctx: *metal.OtContext,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    p: []const f64,
    q: []const f64,
    opts: Options,
) Error!Result {
    if (comptime !metal.enabled) return error.MetalUnavailable;
    try validate(c1, n, c2, m, p, q, opts.eps);

    const nm = n * m;
    const n_u32: u32 = @intCast(n);
    const m_u32: u32 = @intCast(m);
    const inv_eps_f32: f32 = @floatCast(1.0 / opts.eps);
    const check_every = @max(@as(usize, 1), opts.check_every);
    const tg: usize = 256;

    const pool = metal.AutoreleasePool.push();
    defer pool.pop();

    var diag: metal.Diag = .{};
    const b_c1 = try ctx.dev.bufferUninit(n * n * @sizeOf(f32), &diag);
    defer b_c1.deinit();
    const b_c2 = try ctx.dev.bufferUninit(m * m * @sizeOf(f32), &diag);
    defer b_c2.deinit();
    const b_c1p = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_c1p.deinit();
    const b_c2q = try ctx.dev.bufferUninit(m * @sizeOf(f32), &diag);
    defer b_c2q.deinit();
    const b_t = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_t.deinit();
    const b_tmp = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_tmp.deinit();
    const b_prod = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_prod.deinit();
    const b_cost = try ctx.dev.bufferUninit(nm * @sizeOf(f32), &diag);
    defer b_cost.deinit();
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
    const b_row_loss = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_row_loss.deinit();
    const b_row_diff = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_row_diff.deinit();

    // Upload inputs once.
    const c1_f = b_c1.slice(f32);
    for (c1, 0..) |val, idx| c1_f[idx] = @floatCast(val);
    const c2_f = b_c2.slice(f32);
    for (c2, 0..) |val, idx| c2_f[idx] = @floatCast(val);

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

    var iterations: usize = 0;
    var converged = false;
    var frob_err: f64 = std.math.inf(f64);
    var gw_dist: f64 = 0.0;

    while (iterations < opts.max_iter) {
        // Phase 1: GW matmuls + cost combine + Mr transpose + reset u, v (all on GPU).
        for (0..n) |i| u_f[i] = if (p[i] > 0.0) 0.0 else -std.math.inf(f32);
        for (0..m) |j| v_f[j] = if (q[j] > 0.0) 0.0 else -std.math.inf(f32);

        {
            const cb = try ctx.dev.commandBuffer(&diag);
            const enc = try cb.encoder(&diag);

            // tmp = C1 * T  ([n, n] * [n, m])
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

            // prod = tmp * C2^T  ([n, m] * [m, m]^T)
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

            // cost = c1p + c2q - 2*prod; Mr = -(2*cost)/eps
            enc.setPipeline(ctx.p_gw_combine);
            enc.setBuffer(b_c1p, 0, 0);
            enc.setBuffer(b_c2q, 0, 1);
            enc.setBuffer(b_prod, 0, 2);
            enc.setBuffer(b_cost, 0, 3);
            enc.setBuffer(b_mr, 0, 4);
            enc.setValue(n_u32, 5);
            enc.setValue(m_u32, 6);
            enc.setValue(inv_eps_f32, 7);
            enc.dispatchThreads(
                .{ .width = m, .height = n, .depth = 1 },
                .{ .width = 16, .height = 16, .depth = 1 },
            );

            // Mr_T = Mr^T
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
            if (max_e <= opts.inner_tol) break;
        }

        // Phase 3: update T in place and compute Frobenius delta on GPU.
        {
            const cb = try ctx.dev.commandBuffer(&diag);
            const enc = try cb.encoder(&diag);
            enc.setPipeline(ctx.p_gw_plan_diff);
            enc.setBuffer(b_cost, 0, 0);
            enc.setBuffer(b_mr, 0, 1);
            enc.setBuffer(b_u, 0, 2);
            enc.setBuffer(b_v, 0, 3);
            enc.setBuffer(b_t, 0, 4);
            enc.setBuffer(b_row_loss, 0, 5);
            enc.setBuffer(b_row_diff, 0, 6);
            enc.setValue(n_u32, 7);
            enc.setValue(m_u32, 8);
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

    // Recompute exact GW loss <tens(T), T> for the final T.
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

        enc.setPipeline(ctx.p_gw_combine);
        enc.setBuffer(b_c1p, 0, 0);
        enc.setBuffer(b_c2q, 0, 1);
        enc.setBuffer(b_prod, 0, 2);
        enc.setBuffer(b_cost, 0, 3);
        enc.setBuffer(b_mr, 0, 4);
        enc.setValue(n_u32, 5);
        enc.setValue(m_u32, 6);
        enc.setValue(inv_eps_f32, 7);
        enc.dispatchThreads(
            .{ .width = m, .height = n, .depth = 1 },
            .{ .width = 16, .height = 16, .depth = 1 },
        );

        enc.end();
        cb.commit();
        try cb.wait(&diag);
    }

    const plan = try allocator.alloc(f64, nm);
    const cost_f = b_cost.slice(f32)[0..nm];
    gw_dist = 0.0;
    for (0..nm) |idx| {
        const tv: f64 = @floatCast(t_f[idx]);
        plan[idx] = tv;
        gw_dist += tv * @as(f64, @floatCast(cost_f[idx]));
    }

    return .{
        .allocator = allocator,
        .n = n,
        .m = m,
        .gw_dist = gw_dist,
        .iterations = iterations,
        .converged = converged,
        .frob_err = frob_err,
        .device_used = .metal,
        .plan = plan,
    };
}

/// NVIDIA CUDA GPU FP32 Entropic Gromov-Wasserstein (symmetric `C1, C2`).
pub fn solveCudaWithCtx(
    allocator: Allocator,
    ctx: *cuda.OtContext,
    c1: []const f64,
    n: usize,
    c2: []const f64,
    m: usize,
    p: []const f64,
    q: []const f64,
    opts: Options,
) Error!Result {
    if (comptime !cuda.enabled) return error.CudaUnavailable;
    try validate(c1, n, c2, m, p, q, opts.eps);

    const nm = n * m;
    const n_u32: u32 = @intCast(n);
    const m_u32: u32 = @intCast(m);
    const inv_eps_f32: f32 = @floatCast(1.0 / opts.eps);
    const check_every = @max(@as(usize, 1), opts.check_every);

    var diag: cuda.Diag = .{};
    try ctx.makeCurrent(&diag);

    const b_c1 = try ctx.allocBuffer(n * n * @sizeOf(f32), &diag);
    defer b_c1.deinit();
    const b_c2 = try ctx.allocBuffer(m * m * @sizeOf(f32), &diag);
    defer b_c2.deinit();
    const b_c1p = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_c1p.deinit();
    const b_c2q = try ctx.allocBuffer(m * @sizeOf(f32), &diag);
    defer b_c2q.deinit();
    const b_t = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_t.deinit();
    const b_tmp = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_tmp.deinit();
    const b_prod = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_prod.deinit();
    const b_cost = try ctx.allocBuffer(nm * @sizeOf(f32), &diag);
    defer b_cost.deinit();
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
    const b_row_loss = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_row_loss.deinit();
    const b_row_diff = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_row_diff.deinit();

    // Host staging buffers.
    const h_c1 = try allocator.alloc(f32, n * n);
    defer allocator.free(h_c1);
    for (c1, 0..) |val, idx| h_c1[idx] = @floatCast(val);

    const h_c2 = try allocator.alloc(f32, m * m);
    defer allocator.free(h_c2);
    for (c2, 0..) |val, idx| h_c2[idx] = @floatCast(val);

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
    try ctx.upload(b_c1p, h_c1p, &diag);
    try ctx.upload(b_c2q, h_c2q, &diag);
    try ctx.upload(b_p, h_p, &diag);
    try ctx.upload(b_log_p, h_lp, &diag);
    try ctx.upload(b_log_q, h_lq, &diag);
    try ctx.upload(b_t, h_t, &diag);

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
        try ctx.launchGwCombine(b_c1p, b_c2q, b_prod, b_cost, b_mr, n_u32, m_u32, inv_eps_f32, &diag);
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
            if (max_e <= opts.inner_tol) break;
        }

        try ctx.launchGwPlanDiff(b_cost, b_mr, b_u, b_v, b_t, b_row_loss, b_row_diff, n_u32, m_u32, &diag);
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

    // Recompute exact GW loss <tens(T), T> for the final T.
    try ctx.launchGwMatmul(b_c1, b_t, b_tmp, n_u32, n_u32, m_u32, 0, &diag);
    try ctx.launchGwMatmul(b_tmp, b_c2, b_prod, n_u32, m_u32, m_u32, 1, &diag);
    try ctx.launchGwCombine(b_c1p, b_c2q, b_prod, b_cost, b_mr, n_u32, m_u32, inv_eps_f32, &diag);

    const h_cost_out = try allocator.alloc(f32, nm);
    defer allocator.free(h_cost_out);
    try ctx.download(h_t, b_t, &diag);
    try ctx.download(h_cost_out, b_cost, &diag);
    try ctx.sync(&diag);

    const plan = try allocator.alloc(f64, nm);
    var gw_dist: f64 = 0.0;
    for (0..nm) |idx| {
        const tv: f64 = @floatCast(h_t[idx]);
        plan[idx] = tv;
        gw_dist += tv * @as(f64, @floatCast(h_cost_out[idx]));
    }

    return .{
        .allocator = allocator,
        .n = n,
        .m = m,
        .gw_dist = gw_dist,
        .iterations = iterations,
        .converged = converged,
        .frob_err = frob_err,
        .device_used = .cuda,
        .plan = plan,
    };
}

test "gw relabeling invariance on CPU" {
    const alloc = std.testing.allocator;
    const c1 = [_]f64{
        0.0, 1.0, 2.5,
        1.0, 0.0, 1.8,
        2.5, 1.8, 0.0,
    };
    const c2 = [_]f64{
        0.0, 1.2, 2.3, 3.1,
        1.2, 0.0, 1.5, 2.4,
        2.3, 1.5, 0.0, 1.1,
        3.1, 2.4, 1.1, 0.0,
    };
    const p = [_]f64{ 0.2, 0.5, 0.3 };
    const q = [_]f64{ 0.1, 0.4, 0.2, 0.3 };

    var r1 = try solveCpu(alloc, &c1, 3, &c2, 4, &p, &q, .{ .eps = 0.5, .tol = 1e-11, .max_iter = 500 });
    defer r1.deinit();

    // Permute space 1 by [2, 0, 1].
    const perm = [_]usize{ 2, 0, 1 };
    var c1p: [9]f64 = undefined;
    var pp: [3]f64 = undefined;
    for (0..3) |i| {
        pp[i] = p[perm[i]];
        for (0..3) |j| c1p[i * 3 + j] = c1[perm[i] * 3 + perm[j]];
    }

    var r2 = try solveCpu(alloc, &c1p, 3, &c2, 4, &pp, &q, .{ .eps = 0.5, .tol = 1e-11, .max_iter = 500 });
    defer r2.deinit();

    try std.testing.expectApproxEqAbs(r1.gw_dist, r2.gw_dist, 1e-8);
    try std.testing.expect(r1.gw_dist >= 0.0);
}

test "gw Metal GPU matches CPU FP64" {
    if (comptime !metal.enabled) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const n: usize = 32;
    const c1 = try alloc.alloc(f64, n * n);
    defer alloc.free(c1);
    const c2 = try alloc.alloc(f64, n * n);
    defer alloc.free(c2);
    for (0..n) |i| {
        for (0..n) |j| {
            const d: f64 = @floatFromInt(@as(isize, @intCast(i)) - @as(isize, @intCast(j)));
            c1[i * n + j] = @abs(d) / @as(f64, @floatFromInt(n));
            c2[i * n + j] = @abs(d) * 1.15 / @as(f64, @floatFromInt(n));
        }
    }
    const p = try sinkhorn.uniformWeights(alloc, n);
    defer alloc.free(p);

    var cpu = try solveCpu(alloc, c1, n, c2, n, p, p, .{ .eps = 0.05, .tol = 1e-9, .max_iter = 200 });
    defer cpu.deinit();
    var gpu = solve(alloc, c1, n, c2, n, p, p, .{ .eps = 0.05, .tol = 1e-5, .max_iter = 200, .device = .metal }) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer gpu.deinit();

    try std.testing.expectApproxEqAbs(cpu.gw_dist, gpu.gw_dist, 1e-4);
}

test "gw CUDA GPU matches CPU FP64" {
    if (comptime !cuda.enabled) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const n: usize = 32;
    const c1 = try alloc.alloc(f64, n * n);
    defer alloc.free(c1);
    const c2 = try alloc.alloc(f64, n * n);
    defer alloc.free(c2);
    for (0..n) |i| {
        for (0..n) |j| {
            const d: f64 = @floatFromInt(@as(isize, @intCast(i)) - @as(isize, @intCast(j)));
            c1[i * n + j] = @abs(d) / @as(f64, @floatFromInt(n));
            c2[i * n + j] = @abs(d) * 1.15 / @as(f64, @floatFromInt(n));
        }
    }
    const p = try sinkhorn.uniformWeights(alloc, n);
    defer alloc.free(p);

    var cpu = try solveCpu(alloc, c1, n, c2, n, p, p, .{ .eps = 0.05, .tol = 1e-9, .max_iter = 200 });
    defer cpu.deinit();
    var gpu = solve(alloc, c1, n, c2, n, p, p, .{ .eps = 0.05, .tol = 1e-5, .max_iter = 200, .device = .cuda }) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer gpu.deinit();

    try std.testing.expectApproxEqAbs(cpu.gw_dist, gpu.gw_dist, 1e-4);
}
