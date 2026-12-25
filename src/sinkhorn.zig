//! Log-domain stabilized Entropic Sinkhorn-Knopp Optimal Transport and
//! Sinkhorn Divergence.
//!
//! Solves:
//!   T* = argmin_{T >= 0, T 1 = a, T^T 1 = b} <T, C> + eps * KL(T || a b^T)
//! in the log domain (`K = exp(-C / eps)` never materialized directly) to prevent
//! floating-point underflow/overflow at small `eps`.
//!
//! Matches POT's `ot.bregman.sinkhorn_log` convention:
//!   u_i = log(a_i) - logsumexp_j(-C_{ij} / eps + v_j)
//!   v_j = log(b_j) - logsumexp_i(-C_{ij} / eps + u_i)
//!   T_{ij} = exp(u_i + v_j - C_{ij} / eps)
//!
//! Supports both CPU FP64 and Apple Metal GPU FP32 (running iterations on GPU
//! without per-step matrix round-trips).

const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

pub const DeviceMode = enum {
    auto,
    metal,
    cuda,
    cpu,

    pub fn parse(s: []const u8) ?DeviceMode {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "metal")) return .metal;
        if (std.mem.eql(u8, s, "cuda")) return .cuda;
        if (std.mem.eql(u8, s, "cpu")) return .cpu;
        return null;
    }
};

pub const DeviceUsed = enum {
    cpu,
    metal,
    cuda,

    pub fn name(self: DeviceUsed) []const u8 {
        return switch (self) {
            .cpu => "cpu",
            .metal => "metal",
            .cuda => "cuda",
        };
    }
};

/// Crossover threshold (`n_rows * n_cols`) above which `--device auto` selects Metal GPU
/// when a pre-initialized `metal_ctx` is supplied (no shader-compile overhead).
/// Benchmarked on M5 Ultra: CPU FP64 wins at N<=256 (0.19x-0.75x at 10 iters),
/// Metal FP32 wins at N>=384 (3.2x-44.2x warm).
pub var auto_metal_min_elements: usize = 384 * 384;

/// Crossover threshold for single-shot calls without a pre-initialized `metal_ctx`
/// (accounts for ~35-45 ms one-time Metal shader compilation).
/// Benchmarked on M5 Ultra: cold Metal wall-clock overtakes CPU between N=512 and N=1024.
pub var auto_metal_min_elements_cold: usize = 768 * 768;

pub const Error = error{
    EmptyInput,
    ShapeMismatch,
    InvalidEpsilon,
    InvalidWeights,
    NonFiniteInput,
    MetalUnavailable,
    CudaUnavailable,
} || Allocator.Error || metal.Error || cuda.Error;

pub const Options = struct {
    eps: f64 = 0.1,
    max_iter: usize = 1000,
    tol: f64 = 1e-9,
    check_every: usize = 10,
    device: DeviceMode = .auto,
    return_plan: bool = true,
    /// Optional pre-initialized Metal context to amortize shader compilation across calls.
    metal_ctx: ?*metal.OtContext = null,
    /// Optional pre-initialized CUDA context to amortize NVRTC/PTX loading across calls.
    cuda_ctx: ?*cuda.OtContext = null,
};

pub const Result = struct {
    allocator: Allocator,
    n_rows: usize,
    n_cols: usize,
    /// Unregularized transport cost `<T, C> = sum_{i,j} T_{ij} C_{ij}`.
    cost: f64,
    /// Entropic regularized primal objective `<T, C> + eps * sum T_{ij} (log T_{ij} - 1)`.
    reg_cost: f64,
    /// Regularized OT cost with KL penalty `<T, C> + eps * KL(T || a b^T)` (used for Sinkhorn divergence).
    kl_cost: f64,
    /// Dual objective `eps * (<u, a> + <v, b>)`.
    dual_cost: f64,
    iterations: usize,
    converged: bool,
    marginal_err: f64,
    device_used: DeviceUsed,
    plan: ?[]f64,
    u: []f64,
    v: []f64,

    pub fn deinit(self: *Result) void {
        if (self.plan) |p| self.allocator.free(p);
        self.allocator.free(self.u);
        self.allocator.free(self.v);
        self.* = undefined;
    }
};

pub const DivergenceResult = struct {
    /// Debiased Sinkhorn divergence using `<T, C>`:
    ///   `S_eps(a, b) = OT_eps(a, b) - 0.5 * OT_eps(a, a) - 0.5 * OT_eps(b, b)`.
    divergence: f64,
    /// Feydy et al. (2019) debiased Sinkhorn divergence using `<T, C> + eps * KL(T || a b^T)`
    /// (guaranteed non-negative and zero on diagonal for PSD kernels).
    divergence_kl: f64,
    ot_ab: f64,
    ot_aa: f64,
    ot_bb: f64,
    ot_kl_ab: f64,
    ot_kl_aa: f64,
    ot_kl_bb: f64,
    iter_ab: usize,
    iter_aa: usize,
    iter_bb: usize,
    converged: bool,
    device_used: DeviceUsed,
};

fn validateInputs(a: []const f64, b: []const f64, cost: []const f64, eps: f64) Error!void {
    if (a.len == 0 or b.len == 0) return error.EmptyInput;
    if (cost.len != a.len * b.len) return error.ShapeMismatch;
    if (!std.math.isFinite(eps) or eps <= 0.0) return error.InvalidEpsilon;
    var sum_a: f64 = 0.0;
    for (a) |w| {
        if (!std.math.isFinite(w) or w < 0.0) return error.InvalidWeights;
        sum_a += w;
    }
    var sum_b: f64 = 0.0;
    for (b) |w| {
        if (!std.math.isFinite(w) or w < 0.0) return error.InvalidWeights;
        sum_b += w;
    }
    if (sum_a <= 0.0 or sum_b <= 0.0) return error.InvalidWeights;
    for (cost) |c| {
        if (!std.math.isFinite(c)) return error.NonFiniteInput;
    }
}

pub fn solve(
    allocator: Allocator,
    a: []const f64,
    b: []const f64,
    cost: []const f64,
    opts: Options,
) Error!Result {
    try validateInputs(a, b, cost, opts.eps);

    const n = a.len;
    const m = b.len;
    const use_metal: bool = switch (opts.device) {
        .cpu, .cuda => false,
        .metal => blk: {
            if (comptime !metal.enabled) return error.MetalUnavailable;
            break :blk true;
        },
        .auto => (comptime metal.enabled) and (n * m >= (if (opts.metal_ctx != null) auto_metal_min_elements else auto_metal_min_elements_cold)),
    };

    const use_cuda: bool = switch (opts.device) {
        .cpu, .metal => false,
        .cuda => blk: {
            if (comptime !cuda.enabled) return error.CudaUnavailable;
            break :blk true;
        },
        .auto => !use_metal and (comptime cuda.enabled) and (n * m >= (if (opts.cuda_ctx != null) auto_metal_min_elements else auto_metal_min_elements_cold)),
    };

    if (use_metal) {
        if (opts.metal_ctx) |ctx| {
            return solveMetalWithCtx(allocator, ctx, a, b, cost, opts);
        }
        var diag: metal.Diag = .{};
        var ctx = metal.OtContext.init(&diag) catch |err| {
            if (opts.device == .metal) return err;
            return solveCpu(allocator, a, b, cost, opts);
        };
        defer ctx.deinit();
        return solveMetalWithCtx(allocator, &ctx, a, b, cost, opts);
    }

    if (use_cuda) {
        if (opts.cuda_ctx) |ctx| {
            return solveCudaWithCtx(allocator, ctx, a, b, cost, opts);
        }
        var diag: cuda.Diag = .{};
        var ctx = cuda.OtContext.init(&diag) catch |err| {
            if (opts.device == .cuda) return err;
            return solveCpu(allocator, a, b, cost, opts);
        };
        defer ctx.deinit();
        return solveCudaWithCtx(allocator, &ctx, a, b, cost, opts);
    }

    return solveCpu(allocator, a, b, cost, opts);
}

/// CPU FP64 log-domain stabilized Sinkhorn-Knopp.
pub fn solveCpu(
    allocator: Allocator,
    a: []const f64,
    b: []const f64,
    cost: []const f64,
    opts: Options,
) Error!Result {
    try validateInputs(a, b, cost, opts.eps);
    const n = a.len;
    const m = b.len;
    const eps = opts.eps;
    const inv_eps = 1.0 / eps;
    const check_every = @max(@as(usize, 1), opts.check_every);

    const u = try allocator.alloc(f64, n);
    errdefer allocator.free(u);
    const v = try allocator.alloc(f64, m);
    errdefer allocator.free(v);
    @memset(u, 0.0);
    @memset(v, 0.0);

    const log_a = try allocator.alloc(f64, n);
    defer allocator.free(log_a);
    const log_b = try allocator.alloc(f64, m);
    defer allocator.free(log_b);
    for (a, 0..) |ai, i| {
        log_a[i] = if (ai > 0.0) @log(ai) else -std.math.inf(f64);
        if (ai == 0.0) u[i] = -std.math.inf(f64);
    }
    for (b, 0..) |bj, j| {
        log_b[j] = if (bj > 0.0) @log(bj) else -std.math.inf(f64);
        if (bj == 0.0) v[j] = -std.math.inf(f64);
    }

    const mr = try allocator.alloc(f64, n * m);
    defer allocator.free(mr);
    for (cost, 0..) |c, idx| mr[idx] = -c * inv_eps;

    var iterations: usize = 0;
    var converged = false;
    var marginal_err: f64 = std.math.inf(f64);

    while (iterations < opts.max_iter) {
        // Row update: u[i] = log(a[i]) - logsumexp_j(Mr[i,j] + v[j])
        for (0..n) |i| {
            const la = log_a[i];
            if (!std.math.isFinite(la)) {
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
            u[i] = la - (max_val + @log(sum_exp));
        }

        // Column update: v[j] = log(b[j]) - logsumexp_i(Mr[i,j] + u[i])
        for (0..m) |j| {
            const lb = log_b[j];
            if (!std.math.isFinite(lb)) {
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
            v[j] = lb - (max_val + @log(sum_exp));
        }

        iterations += 1;

        if (iterations % check_every == 0 or iterations == opts.max_iter) {
            marginal_err = rowMarginalErrorCpu(mr, u, v, a, n, m);
            if (marginal_err <= opts.tol) {
                converged = true;
                break;
            }
        }
    }

    const plan: ?[]f64 = if (opts.return_plan) try allocator.alloc(f64, n * m) else null;
    errdefer if (plan) |p| allocator.free(p);

    var ot_cost: f64 = 0.0;
    var ent_sum: f64 = 0.0;
    var kl_sum: f64 = 0.0;
    for (0..n) |i| {
        const ui = u[i];
        const ai = a[i];
        for (0..m) |j| {
            const idx = i * m + j;
            const vj = v[j];
            const bj = b[j];
            const log_t = if (std.math.isFinite(ui) and std.math.isFinite(vj))
                mr[idx] + ui + vj
            else
                -std.math.inf(f64);
            const t = if (std.math.isFinite(log_t)) @exp(log_t) else 0.0;
            if (plan) |p| p[idx] = t;
            ot_cost += t * cost[idx];
            if (t > 0.0) {
                ent_sum += t * (log_t - 1.0);
                if (ai > 0.0 and bj > 0.0) {
                    kl_sum += t * (log_t - log_a[i] - log_b[j]);
                }
            }
        }
    }

    var dual_cost: f64 = 0.0;
    for (0..n) |i| {
        if (a[i] > 0.0 and std.math.isFinite(u[i])) dual_cost += a[i] * u[i];
    }
    for (0..m) |j| {
        if (b[j] > 0.0 and std.math.isFinite(v[j])) dual_cost += b[j] * v[j];
    }
    dual_cost *= eps;

    return .{
        .allocator = allocator,
        .n_rows = n,
        .n_cols = m,
        .cost = ot_cost,
        .reg_cost = ot_cost + eps * ent_sum,
        .kl_cost = ot_cost + eps * kl_sum,
        .dual_cost = dual_cost,
        .iterations = iterations,
        .converged = converged,
        .marginal_err = marginal_err,
        .device_used = .cpu,
        .plan = plan,
        .u = u,
        .v = v,
    };
}

fn rowMarginalErrorCpu(mr: []const f64, u: []const f64, v: []const f64, a: []const f64, n: usize, m: usize) f64 {
    var max_err: f64 = 0.0;
    for (0..n) |i| {
        const ui = u[i];
        const ai = a[i];
        if (ai <= 0.0 or !std.math.isFinite(ui)) {
            if (ai > max_err) max_err = ai;
            continue;
        }
        var s: f64 = 0.0;
        const row = mr[i * m .. (i + 1) * m];
        for (0..m) |j| {
            const vj = v[j];
            if (!std.math.isFinite(vj)) continue;
            s += @exp(row[j] + ui + vj);
        }
        const e = @abs(s - ai);
        if (e > max_err) max_err = e;
    }
    return max_err;
}

/// Apple Metal GPU FP32 log-domain stabilized Sinkhorn-Knopp.
/// Encodes `check_every` row/column LSE steps back-to-back in a single command
/// buffer with zero host-device matrix round-trips per iteration.
pub fn solveMetalWithCtx(
    allocator: Allocator,
    ctx: *metal.OtContext,
    a: []const f64,
    b: []const f64,
    cost: []const f64,
    opts: Options,
) Error!Result {
    if (comptime !metal.enabled) return error.MetalUnavailable;
    try validateInputs(a, b, cost, opts.eps);

    const n = a.len;
    const m = b.len;
    const nm = n * m;
    const eps: f64 = opts.eps;
    const inv_eps_f32: f32 = @floatCast(1.0 / eps);
    const check_every = @max(@as(usize, 1), opts.check_every);
    const tg: usize = 256;

    const pool = metal.AutoreleasePool.push();
    defer pool.pop();

    var diag: metal.Diag = .{};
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
    const b_log_a = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_log_a.deinit();
    const b_log_b = try ctx.dev.bufferUninit(m * @sizeOf(f32), &diag);
    defer b_log_b.deinit();
    const b_a = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_a.deinit();
    const b_row_err = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_row_err.deinit();
    const b_row_cost = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_row_cost.deinit();
    const b_row_ent = try ctx.dev.bufferUninit(n * @sizeOf(f32), &diag);
    defer b_row_ent.deinit();
    const plan_bytes = if (opts.return_plan) nm * @sizeOf(f32) else 16;
    const b_plan = try ctx.dev.bufferUninit(plan_bytes, &diag);
    defer b_plan.deinit();

    // Upload inputs once.
    const c_f = b_cost.slice(f32);
    for (cost, 0..) |val, idx| c_f[idx] = @floatCast(val);
    const u_f = b_u.slice(f32);
    const a_f = b_a.slice(f32);
    const la_f = b_log_a.slice(f32);
    for (a, 0..) |ai, i| {
        a_f[i] = @floatCast(ai);
        if (ai > 0.0) {
            la_f[i] = @floatCast(@log(ai));
            u_f[i] = 0.0;
        } else {
            la_f[i] = -std.math.inf(f32);
            u_f[i] = -std.math.inf(f32);
        }
    }
    const v_f = b_v.slice(f32);
    const lb_f = b_log_b.slice(f32);
    for (b, 0..) |bj, j| {
        if (bj > 0.0) {
            lb_f[j] = @floatCast(@log(bj));
            v_f[j] = 0.0;
        } else {
            lb_f[j] = -std.math.inf(f32);
            v_f[j] = -std.math.inf(f32);
        }
    }

    const n_u32: u32 = @intCast(n);
    const m_u32: u32 = @intCast(m);
    const nm_u32: u32 = @intCast(nm);

    // Precompute Mr = -C / eps and Mr_T = Mr^T on GPU in one command buffer.
    {
        const cb = try ctx.dev.commandBuffer(&diag);
        const enc = try cb.encoder(&diag);

        enc.setPipeline(ctx.p_scale_neg_inv_eps);
        enc.setBuffer(b_cost, 0, 0);
        enc.setBuffer(b_mr, 0, 1);
        enc.setValue(inv_eps_f32, 2);
        enc.setValue(nm_u32, 3);
        enc.dispatchThreads(.{ .width = nm }, .{ .width = 256 });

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

    // Main Sinkhorn loop: batch `check_every` iterations inside a single command buffer.
    var iterations: usize = 0;
    var converged = false;
    var marginal_err: f64 = std.math.inf(f64);

    while (iterations < opts.max_iter) {
        const steps = @min(check_every, opts.max_iter - iterations);
        const cb = try ctx.dev.commandBuffer(&diag);
        const enc = try cb.encoder(&diag);

        for (0..steps) |_| {
            enc.setPipeline(ctx.p_row_lse);
            enc.setBuffer(b_mr, 0, 0);
            enc.setBuffer(b_v, 0, 1);
            enc.setBuffer(b_log_a, 0, 2);
            enc.setBuffer(b_u, 0, 3);
            enc.setValue(n_u32, 4);
            enc.setValue(m_u32, 5);
            enc.dispatchGroups(.{ .width = n }, .{ .width = tg });

            enc.setPipeline(ctx.p_col_lse);
            enc.setBuffer(b_mr_t, 0, 0);
            enc.setBuffer(b_u, 0, 1);
            enc.setBuffer(b_log_b, 0, 2);
            enc.setBuffer(b_v, 0, 3);
            enc.setValue(n_u32, 4);
            enc.setValue(m_u32, 5);
            enc.dispatchGroups(.{ .width = m }, .{ .width = tg });
        }

        enc.setPipeline(ctx.p_row_err);
        enc.setBuffer(b_mr, 0, 0);
        enc.setBuffer(b_u, 0, 1);
        enc.setBuffer(b_v, 0, 2);
        enc.setBuffer(b_a, 0, 3);
        enc.setBuffer(b_row_err, 0, 4);
        enc.setValue(n_u32, 5);
        enc.setValue(m_u32, 6);
        enc.dispatchGroups(.{ .width = n }, .{ .width = tg });

        enc.end();
        cb.commit();
        try cb.wait(&diag);

        iterations += steps;
        const err_slice = b_row_err.slice(f32)[0..n];
        var max_e: f64 = 0.0;
        for (err_slice) |e| {
            if (e > max_e) max_e = @floatCast(e);
        }
        marginal_err = max_e;
        if (marginal_err <= opts.tol) {
            converged = true;
            break;
        }
    }

    // Final cost (and optional plan) pass on GPU.
    {
        const write_plan_u32: u32 = if (opts.return_plan) 1 else 0;
        const cb = try ctx.dev.commandBuffer(&diag);
        const enc = try cb.encoder(&diag);
        enc.setPipeline(ctx.p_plan_cost);
        enc.setBuffer(b_cost, 0, 0);
        enc.setBuffer(b_mr, 0, 1);
        enc.setBuffer(b_u, 0, 2);
        enc.setBuffer(b_v, 0, 3);
        enc.setBuffer(b_plan, 0, 4);
        enc.setBuffer(b_row_cost, 0, 5);
        enc.setBuffer(b_row_ent, 0, 6);
        enc.setValue(n_u32, 7);
        enc.setValue(m_u32, 8);
        enc.setValue(write_plan_u32, 9);
        enc.dispatchGroups(.{ .width = n }, .{ .width = tg });
        enc.end();
        cb.commit();
        try cb.wait(&diag);
    }

    var ot_cost: f64 = 0.0;
    var ent_sum: f64 = 0.0;
    const rc = b_row_cost.slice(f32)[0..n];
    const re = b_row_ent.slice(f32)[0..n];
    for (0..n) |i| {
        ot_cost += @floatCast(rc[i]);
        ent_sum += @floatCast(re[i]);
    }

    const u = try allocator.alloc(f64, n);
    errdefer allocator.free(u);
    const v = try allocator.alloc(f64, m);
    errdefer allocator.free(v);
    for (0..n) |i| u[i] = @floatCast(u_f[i]);
    for (0..m) |j| v[j] = @floatCast(v_f[j]);

    var dual_cost: f64 = 0.0;
    for (0..n) |i| {
        if (a[i] > 0.0 and std.math.isFinite(u[i])) dual_cost += a[i] * u[i];
    }
    for (0..m) |j| {
        if (b[j] > 0.0 and std.math.isFinite(v[j])) dual_cost += b[j] * v[j];
    }
    dual_cost *= eps;

    // KL(T || a b^T) = sum_{i,j} T_{ij} (log T_{ij} - log a_i - log b_j) = (ent_sum + 1) - sum a_i log a_i - sum b_j log b_j
    // Using dual identity directly for numerical consistency with marginal mass:
    var sum_a_loga: f64 = 0.0;
    var sum_b_logb: f64 = 0.0;
    for (a) |ai| {
        if (ai > 0.0) sum_a_loga += ai * @log(ai);
    }
    for (b) |bj| {
        if (bj > 0.0) sum_b_logb += bj * @log(bj);
    }
    const kl_sum = (ent_sum + 1.0) - sum_a_loga - sum_b_logb;

    const plan: ?[]f64 = if (opts.return_plan) blk: {
        const p = try allocator.alloc(f64, nm);
        const pf = b_plan.slice(f32)[0..nm];
        for (0..nm) |idx| p[idx] = @floatCast(pf[idx]);
        break :blk p;
    } else null;

    return .{
        .allocator = allocator,
        .n_rows = n,
        .n_cols = m,
        .cost = ot_cost,
        .reg_cost = ot_cost + eps * ent_sum,
        .kl_cost = ot_cost + eps * kl_sum,
        .dual_cost = dual_cost,
        .iterations = iterations,
        .converged = converged,
        .marginal_err = marginal_err,
        .device_used = .metal,
        .plan = plan,
        .u = u,
        .v = v,
    };
}

/// NVIDIA CUDA GPU FP32 log-domain stabilized Sinkhorn-Knopp.
/// Keeps all matrices and dual potentials resident in VRAM across `check_every`
/// iterations, downloading only the `n`-element row error vector per check.
pub fn solveCudaWithCtx(
    allocator: Allocator,
    ctx: *cuda.OtContext,
    a: []const f64,
    b: []const f64,
    cost: []const f64,
    opts: Options,
) Error!Result {
    if (comptime !cuda.enabled) return error.CudaUnavailable;
    try validateInputs(a, b, cost, opts.eps);

    const n = a.len;
    const m = b.len;
    const nm = n * m;
    const eps: f64 = opts.eps;
    const inv_eps_f32: f32 = @floatCast(1.0 / eps);
    const check_every = @max(@as(usize, 1), opts.check_every);

    var diag: cuda.Diag = .{};
    try ctx.makeCurrent(&diag);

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
    const b_log_a = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_log_a.deinit();
    const b_log_b = try ctx.allocBuffer(m * @sizeOf(f32), &diag);
    defer b_log_b.deinit();
    const b_a = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_a.deinit();
    const b_row_err = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_row_err.deinit();
    const b_row_cost = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_row_cost.deinit();
    const b_row_ent = try ctx.allocBuffer(n * @sizeOf(f32), &diag);
    defer b_row_ent.deinit();
    const plan_bytes = if (opts.return_plan) nm * @sizeOf(f32) else 16;
    const b_plan = try ctx.allocBuffer(plan_bytes, &diag);
    defer b_plan.deinit();

    // Host staging buffers for upload/download.
    const h_cost = try allocator.alloc(f32, nm);
    defer allocator.free(h_cost);
    for (cost, 0..) |val, idx| h_cost[idx] = @floatCast(val);

    const h_u = try allocator.alloc(f32, n);
    defer allocator.free(h_u);
    const h_a = try allocator.alloc(f32, n);
    defer allocator.free(h_a);
    const h_la = try allocator.alloc(f32, n);
    defer allocator.free(h_la);
    for (a, 0..) |ai, i| {
        h_a[i] = @floatCast(ai);
        if (ai > 0.0) {
            h_la[i] = @floatCast(@log(ai));
            h_u[i] = 0.0;
        } else {
            h_la[i] = -std.math.inf(f32);
            h_u[i] = -std.math.inf(f32);
        }
    }

    const h_v = try allocator.alloc(f32, m);
    defer allocator.free(h_v);
    const h_lb = try allocator.alloc(f32, m);
    defer allocator.free(h_lb);
    for (b, 0..) |bj, j| {
        if (bj > 0.0) {
            h_lb[j] = @floatCast(@log(bj));
            h_v[j] = 0.0;
        } else {
            h_lb[j] = -std.math.inf(f32);
            h_v[j] = -std.math.inf(f32);
        }
    }

    try ctx.upload(b_cost, h_cost, &diag);
    try ctx.upload(b_u, h_u, &diag);
    try ctx.upload(b_a, h_a, &diag);
    try ctx.upload(b_log_a, h_la, &diag);
    try ctx.upload(b_v, h_v, &diag);
    try ctx.upload(b_log_b, h_lb, &diag);

    const n_u32: u32 = @intCast(n);
    const m_u32: u32 = @intCast(m);
    const nm_u32: u32 = @intCast(nm);

    try ctx.launchScaleNegInvEps(b_cost, b_mr, inv_eps_f32, nm_u32, &diag);
    try ctx.launchTranspose(b_mr, b_mr_t, n_u32, m_u32, &diag);

    const h_row_err = try allocator.alloc(f32, n);
    defer allocator.free(h_row_err);

    var iterations: usize = 0;
    var converged = false;
    var marginal_err: f64 = std.math.inf(f64);

    while (iterations < opts.max_iter) {
        const steps = @min(check_every, opts.max_iter - iterations);
        for (0..steps) |_| {
            try ctx.launchRowLse(b_mr, b_v, b_log_a, b_u, n_u32, m_u32, &diag);
            try ctx.launchColLse(b_mr_t, b_u, b_log_b, b_v, n_u32, m_u32, &diag);
        }
        try ctx.launchRowErr(b_mr, b_u, b_v, b_a, b_row_err, n_u32, m_u32, &diag);
        try ctx.download(h_row_err, b_row_err, &diag);
        try ctx.sync(&diag);

        iterations += steps;
        var max_e: f64 = 0.0;
        for (h_row_err) |e| {
            if (e > max_e) max_e = @floatCast(e);
        }
        marginal_err = max_e;
        if (marginal_err <= opts.tol) {
            converged = true;
            break;
        }
    }

    const write_plan_u32: u32 = if (opts.return_plan) 1 else 0;
    try ctx.launchPlanCost(b_cost, b_mr, b_u, b_v, b_plan, b_row_cost, b_row_ent, n_u32, m_u32, write_plan_u32, &diag);

    const h_rc = try allocator.alloc(f32, n);
    defer allocator.free(h_rc);
    const h_re = try allocator.alloc(f32, n);
    defer allocator.free(h_re);
    try ctx.download(h_rc, b_row_cost, &diag);
    try ctx.download(h_re, b_row_ent, &diag);
    try ctx.download(h_u, b_u, &diag);
    try ctx.download(h_v, b_v, &diag);

    const h_plan_f32: ?[]f32 = if (opts.return_plan) try allocator.alloc(f32, nm) else null;
    defer if (h_plan_f32) |pf| allocator.free(pf);
    if (h_plan_f32) |pf| try ctx.download(pf, b_plan, &diag);

    try ctx.sync(&diag);

    var ot_cost: f64 = 0.0;
    var ent_sum: f64 = 0.0;
    for (0..n) |i| {
        ot_cost += @floatCast(h_rc[i]);
        ent_sum += @floatCast(h_re[i]);
    }

    const u = try allocator.alloc(f64, n);
    errdefer allocator.free(u);
    const v = try allocator.alloc(f64, m);
    errdefer allocator.free(v);
    for (0..n) |i| u[i] = @floatCast(h_u[i]);
    for (0..m) |j| v[j] = @floatCast(h_v[j]);

    var dual_cost: f64 = 0.0;
    for (0..n) |i| {
        if (a[i] > 0.0 and std.math.isFinite(u[i])) dual_cost += a[i] * u[i];
    }
    for (0..m) |j| {
        if (b[j] > 0.0 and std.math.isFinite(v[j])) dual_cost += b[j] * v[j];
    }
    dual_cost *= eps;

    var sum_a_loga: f64 = 0.0;
    var sum_b_logb: f64 = 0.0;
    for (a) |ai| {
        if (ai > 0.0) sum_a_loga += ai * @log(ai);
    }
    for (b) |bj| {
        if (bj > 0.0) sum_b_logb += bj * @log(bj);
    }
    const kl_sum = (ent_sum + 1.0) - sum_a_loga - sum_b_logb;

    const plan: ?[]f64 = if (h_plan_f32) |pf| blk: {
        const p = try allocator.alloc(f64, nm);
        for (0..nm) |idx| p[idx] = @floatCast(pf[idx]);
        break :blk p;
    } else null;

    return .{
        .allocator = allocator,
        .n_rows = n,
        .n_cols = m,
        .cost = ot_cost,
        .reg_cost = ot_cost + eps * ent_sum,
        .kl_cost = ot_cost + eps * kl_sum,
        .dual_cost = dual_cost,
        .iterations = iterations,
        .converged = converged,
        .marginal_err = marginal_err,
        .device_used = .cuda,
        .plan = plan,
        .u = u,
        .v = v,
    };
}

/// Debiased Sinkhorn divergence:
///   `S_eps(a, b) = OT_eps(a, b) - 0.5 * OT_eps(a, a) - 0.5 * OT_eps(b, b)`.
pub fn divergence(
    allocator: Allocator,
    a: []const f64,
    b: []const f64,
    c_ab: []const f64,
    c_aa: []const f64,
    c_bb: []const f64,
    opts: Options,
) Error!DivergenceResult {
    var local_opts = opts;
    local_opts.return_plan = false;

    var r_ab = try solve(allocator, a, b, c_ab, local_opts);
    defer r_ab.deinit();
    var r_aa = try solve(allocator, a, a, c_aa, local_opts);
    defer r_aa.deinit();
    var r_bb = try solve(allocator, b, b, c_bb, local_opts);
    defer r_bb.deinit();

    return .{
        .divergence = r_ab.cost - 0.5 * r_aa.cost - 0.5 * r_bb.cost,
        .divergence_kl = r_ab.kl_cost - 0.5 * r_aa.kl_cost - 0.5 * r_bb.kl_cost,
        .ot_ab = r_ab.cost,
        .ot_aa = r_aa.cost,
        .ot_bb = r_bb.cost,
        .ot_kl_ab = r_ab.kl_cost,
        .ot_kl_aa = r_aa.kl_cost,
        .ot_kl_bb = r_bb.kl_cost,
        .iter_ab = r_ab.iterations,
        .iter_aa = r_aa.iterations,
        .iter_bb = r_bb.iterations,
        .converged = r_ab.converged and r_aa.converged and r_bb.converged,
        .device_used = r_ab.device_used,
    };
}

pub fn uniformWeights(allocator: Allocator, n: usize) Allocator.Error![]f64 {
    const w = try allocator.alloc(f64, n);
    const val = 1.0 / @as(f64, @floatFromInt(n));
    @memset(w, val);
    return w;
}

test "sinkhorn CPU satisfies marginals, non-negativity, and handles tiny eps" {
    const alloc = std.testing.allocator;
    const a = [_]f64{ 0.2, 0.5, 0.3 };
    const b = [_]f64{ 0.4, 0.6 };
    const cost = [_]f64{
        0.0, 1.0,
        2.0, 0.5,
        1.5, 3.0,
    };

    var res = try solveCpu(alloc, &a, &b, &cost, .{ .eps = 0.01, .tol = 1e-12, .max_iter = 5000 });
    defer res.deinit();

    try std.testing.expect(res.converged);
    try std.testing.expect(res.cost >= 0.0);
    const p = res.plan.?;
    for (p) |t| try std.testing.expect(t >= 0.0);

    for (0..3) |i| {
        var s: f64 = 0.0;
        for (0..2) |j| s += p[i * 2 + j];
        try std.testing.expectApproxEqAbs(a[i], s, 1e-10);
    }
    for (0..2) |j| {
        var s: f64 = 0.0;
        for (0..3) |i| s += p[i * 2 + j];
        try std.testing.expectApproxEqAbs(b[j], s, 1e-10);
    }
}

test "sinkhorn divergence is symmetric and zero on diagonal" {
    const alloc = std.testing.allocator;
    const a = [_]f64{ 0.3, 0.7 };
    const b = [_]f64{ 0.6, 0.4 };
    const c = [_]f64{ 0.0, 1.0, 1.0, 0.0 };

    const d_self = try divergence(alloc, &a, &a, &c, &c, &c, .{ .eps = 0.2, .tol = 1e-12, .device = .cpu });
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), d_self.divergence, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), d_self.divergence_kl, 1e-12);

    const d_ab = try divergence(alloc, &a, &b, &c, &c, &c, .{ .eps = 0.2, .tol = 1e-12, .device = .cpu });
    const d_ba = try divergence(alloc, &b, &a, &c, &c, &c, .{ .eps = 0.2, .tol = 1e-12, .device = .cpu });
    try std.testing.expectApproxEqAbs(d_ab.divergence, d_ba.divergence, 1e-12);
    try std.testing.expectApproxEqAbs(d_ab.divergence_kl, d_ba.divergence_kl, 1e-12);
    try std.testing.expect(d_ab.divergence_kl >= -1e-12);
}

test "sinkhorn Metal GPU matches CPU FP64" {
    if (comptime !metal.enabled) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const n: usize = 64;
    const a = try uniformWeights(alloc, n);
    defer alloc.free(a);
    const b = try uniformWeights(alloc, n);
    defer alloc.free(b);
    const cost = try alloc.alloc(f64, n * n);
    defer alloc.free(cost);
    for (0..n) |i| {
        for (0..n) |j| {
            const dx: f64 = @floatFromInt(@as(isize, @intCast(i)) - @as(isize, @intCast(j)));
            cost[i * n + j] = (dx * dx) / @as(f64, @floatFromInt(n * n));
        }
    }

    var cpu = try solveCpu(alloc, a, b, cost, .{ .eps = 0.05, .tol = 1e-9, .max_iter = 2000 });
    defer cpu.deinit();
    var gpu = solve(alloc, a, b, cost, .{ .eps = 0.05, .tol = 1e-5, .max_iter = 2000, .device = .metal }) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer gpu.deinit();

    try std.testing.expectApproxEqAbs(cpu.cost, gpu.cost, 1e-4);
}

test "sinkhorn CUDA GPU matches CPU FP64" {
    if (comptime !cuda.enabled) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const n: usize = 64;
    const a = try uniformWeights(alloc, n);
    defer alloc.free(a);
    const b = try uniformWeights(alloc, n);
    defer alloc.free(b);
    const cost = try alloc.alloc(f64, n * n);
    defer alloc.free(cost);
    for (0..n) |i| {
        for (0..n) |j| {
            const dx: f64 = @floatFromInt(@as(isize, @intCast(i)) - @as(isize, @intCast(j)));
            cost[i * n + j] = (dx * dx) / @as(f64, @floatFromInt(n * n));
        }
    }

    var cpu = try solveCpu(alloc, a, b, cost, .{ .eps = 0.05, .tol = 1e-9, .max_iter = 2000 });
    defer cpu.deinit();
    var gpu = solve(alloc, a, b, cost, .{ .eps = 0.05, .tol = 1e-5, .max_iter = 2000, .device = .cuda }) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        return err;
    };
    defer gpu.deinit();

    try std.testing.expectApproxEqAbs(cpu.cost, gpu.cost, 1e-4);
}
