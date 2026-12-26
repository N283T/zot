// Adapted from zfold/src/metal.zig (N283T/zfold), stripped of CUDA paths.
//! Self-contained Apple Metal compute layer via Objective-C runtime (`dlopen` +
//! `objc_msgSend`). Requires no Xcode SDK, no `metal` CLI tool, and no extra
//! link flags beyond libSystem: MSL shaders are compiled from source at runtime
//! via `newLibraryWithSource:options:error:`.
//!
//! On non-Apple platforms (Linux/x86_64/etc.), `enabled` is `false` and all GPU
//! calls return `error.MetalUnavailable` cleanly with zero dynamic-link risk.

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

pub const shader_source: [:0]const u8 = @embedFile("shaders/ot.metal");

pub const Error = error{
    MetalUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

pub const Diag = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn set(self: *Diag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..];
        self.len = s.len;
    }

    pub fn message(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }
};

pub const Size = extern struct {
    width: usize = 1,
    height: usize = 1,
    depth: usize = 1,
};

pub const Id = *anyopaque;
pub const Sel = *anyopaque;

const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0);

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true }) orelse return null;
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    return .{
        .msg_send = std.c.dlsym(objc, "objc_msgSend") orelse return null,
        .sel_register = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null)),
        .get_class = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_getClass") orelse return null)),
        .pool_push = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPush") orelse return null)),
        .pool_pop = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPop") orelse return null)),
        .create_device = @ptrCast(@alignCast(std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice") orelse return null)),
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

pub inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(rt().msg_send));
}

pub fn sel(comptime name: [:0]const u8) Sel {
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = rt().sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}

pub fn class(comptime name: [:0]const u8) ?Id {
    return rt().get_class(name.ptr);
}

pub fn release(obj: Id) void {
    if (comptime !enabled) return;
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}

fn nsText(s: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const obj = s orelse return "";
    const p = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(obj, sel("UTF8String")) orelse return "";
    return std.mem.span(p);
}

fn nsString(text: [*:0]const u8) ?Id {
    if (comptime !enabled) return null;
    const cls = class("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(cls, sel("stringWithUTF8String:"), text);
}

fn errorText(err: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const e = err orelse return "no error object";
    return nsText(send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription")));
}

pub const AutoreleasePool = struct {
    token: ?*anyopaque,

    pub fn push() AutoreleasePool {
        if (comptime !enabled) return .{ .token = null };
        if (runtime_once.load(.acquire) != 2) return .{ .token = null };
        return .{ .token = rt().pool_push() };
    }

    pub fn pop(self: AutoreleasePool) void {
        if (comptime !enabled) return;
        if (self.token) |tok| rt().pool_pop(tok);
    }
};

pub const Buffer = struct {
    obj: ?Id = null,
    ptr: [*]u8,
    len: usize,

    pub fn deinit(self: Buffer) void {
        if (self.obj) |o| {
            if (comptime enabled) release(o);
        }
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0 .. self.len / @sizeOf(T)];
    }

    pub fn bytes(self: Buffer) []u8 {
        return self.ptr[0..self.len];
    }
};

pub const Pipeline = struct {
    obj: ?Id = null,
    max_threads: usize = 0,
    simd_width: usize = 0,

    pub fn deinit(self: Pipeline) void {
        if (self.obj) |o| {
            if (comptime enabled) release(o);
        }
    }
};

pub const Device = struct {
    obj: ?Id = null,
    queue: ?Id = null,
    library: ?Id = null,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    max_buffer: usize = 0,
    working_set: usize = 0,

    pub fn open(source: [:0]const u8, diag: *Diag) Error!Device {
        if (comptime !enabled) {
            diag.set("Metal requires Apple silicon macOS (aarch64-macos)", .{});
            return error.MetalUnavailable;
        }
        if (load() == null) {
            diag.set("cannot load Metal.framework or libobjc", .{});
            return error.MetalUnavailable;
        }
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const dev = rt().create_device() orelse {
            diag.set("MTLCreateSystemDefaultDevice returned nil", .{});
            return error.MetalUnavailable;
        };
        errdefer release(dev);

        var self: Device = .{
            .obj = dev,
            .queue = null,
            .library = null,
            .max_buffer = send(fn (Id, Sel) callconv(.c) usize)(dev, sel("maxBufferLength")),
            .working_set = @intCast(send(fn (Id, Sel) callconv(.c) u64)(dev, sel("recommendedMaxWorkingSetSize"))),
        };
        const dev_name = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        self.name_len = @min(dev_name.len, self.name_buf.len);
        @memcpy(self.name_buf[0..self.name_len], dev_name[0..self.name_len]);

        const queue = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse {
            diag.set("cannot create Metal command queue", .{});
            return error.MetalUnavailable;
        };
        self.queue = queue;
        errdefer release(queue);

        const opts_cls = class("MTLCompileOptions") orelse return error.MetalUnavailable;
        const opts = send(fn (Id, Sel) callconv(.c) ?Id)(send(fn (Id, Sel) callconv(.c) ?Id)(opts_cls, sel("alloc")).?, sel("init")) orelse return error.MetalUnavailable;
        defer release(opts);
        // Disable fast-math so exp/log/reductions match FP64 references accurately.
        send(fn (Id, Sel, bool) callconv(.c) void)(opts, sel("setFastMathEnabled:"), false);

        const src = nsString(source.ptr) orelse {
            diag.set("cannot construct NSString for shader source", .{});
            return error.ShaderCompileFailed;
        };
        var err: ?Id = null;
        self.library = send(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(dev, sel("newLibraryWithSource:options:error:"), src, opts, &err) orelse {
            diag.set("Metal shader compile failed: {s}", .{errorText(err)});
            return error.ShaderCompileFailed;
        };
        return self;
    }

    pub fn deinit(self: *Device) void {
        if (comptime !enabled) return;
        if (self.library) |lib| release(lib);
        if (self.queue) |q| release(q);
        if (self.obj) |o| release(o);
        self.* = undefined;
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn pipeline(self: *Device, comptime kernel: [:0]const u8, diag: *Diag) Error!Pipeline {
        if (comptime !enabled) return error.MetalUnavailable;
        const pool = AutoreleasePool.push();
        defer pool.pop();
        const fname = nsString(kernel.ptr) orelse return error.PipelineFailed;
        const func = send(fn (Id, Sel, Id) callconv(.c) ?Id)(self.library.?, sel("newFunctionWithName:"), fname) orelse {
            diag.set("Metal kernel '{s}' not found", .{kernel});
            return error.PipelineFailed;
        };
        defer release(func);
        var err: ?Id = null;
        const p = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(self.obj.?, sel("newComputePipelineStateWithFunction:error:"), func, &err) orelse {
            diag.set("cannot create pipeline '{s}': {s}", .{ kernel, errorText(err) });
            return error.PipelineFailed;
        };
        return .{
            .obj = p,
            .max_threads = send(fn (Id, Sel) callconv(.c) usize)(p, sel("maxTotalThreadsPerThreadgroup")),
            .simd_width = send(fn (Id, Sel) callconv(.c) usize)(p, sel("threadExecutionWidth")),
        };
    }

    pub fn bufferUninit(self: *Device, len: usize, diag: *Diag) Error!Buffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const n = @max(len, 16);
        if (n > self.max_buffer) {
            diag.set("buffer of {d} bytes exceeds maxBufferLength ({d})", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        // MTLResourceStorageModeShared = 0 (CPU+GPU unified memory on Apple Silicon).
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.obj.?, sel("newBufferWithLength:options:"), n, 0) orelse {
            diag.set("cannot allocate Metal buffer of {d} bytes", .{n});
            return error.GpuOutOfMemory;
        };
        const p = send(fn (Id, Sel) callconv(.c) ?[*]u8)(obj, sel("contents")) orelse {
            release(obj);
            return error.GpuOutOfMemory;
        };
        return .{ .obj = obj, .ptr = p, .len = n };
    }

    pub fn buffer(self: *Device, len: usize, diag: *Diag) Error!Buffer {
        const b = try self.bufferUninit(len, diag);
        @memset(b.ptr[0..b.len], 0);
        return b;
    }

    pub fn commandBuffer(self: *Device, diag: *Diag) Error!CommandBuffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue.?, sel("commandBufferWithUnretainedReferences")) orelse {
            diag.set("cannot create Metal command buffer", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = cb };
    }
};

pub const CommandBuffer = struct {
    obj: ?Id = null,

    pub const Status = enum(usize) { not_enqueued = 0, enqueued = 1, committed = 2, scheduled = 3, completed = 4, @"error" = 5, _ };

    pub fn encoder(self: CommandBuffer, diag: *Diag) Error!Encoder {
        const o = self.obj orelse return .{ .obj = null };
        if (comptime !enabled) return .{ .obj = null };
        const e = send(fn (Id, Sel) callconv(.c) ?Id)(o, sel("computeCommandEncoder")) orelse {
            diag.set("cannot create Metal compute encoder", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = e };
    }

    pub fn commit(self: CommandBuffer) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("commit"));
    }

    pub fn status(self: CommandBuffer) Status {
        const o = self.obj orelse return .completed;
        if (comptime !enabled) return .completed;
        return @fromBackingInt(@intCast(send(fn (Id, Sel) callconv(.c) usize)(o, sel("status"))));
    }

    pub fn wait(self: CommandBuffer, diag: *Diag) Error!void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("waitUntilCompleted"));
        const st = self.status();
        if (st == .completed) return;
        const err = send(fn (Id, Sel) callconv(.c) ?Id)(o, sel("error"));
        const code: isize = if (err) |e| send(fn (Id, Sel) callconv(.c) isize)(e, sel("code")) else 0;
        diag.set("Metal command buffer failed (status {d}, code {d}: {s})", .{ @backingInt(st), code, errorText(err) });
        return error.GpuCommandFailed;
    }
};

pub const Encoder = struct {
    obj: ?Id = null,

    pub fn setPipeline(self: *const Encoder, p: Pipeline) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Id) callconv(.c) void)(o, sel("setComputePipelineState:"), p.obj.?);
    }

    pub fn setBuffer(self: *const Encoder, b: Buffer, offset: usize, index: usize) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        std.debug.assert(offset <= b.len);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(o, sel("setBuffer:offset:atIndex:"), b.obj.?, offset, index);
    }

    pub fn setBytes(self: *const Encoder, raw: []const u8, index: usize) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        std.debug.assert(raw.len <= 4096);
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(o, sel("setBytes:length:atIndex:"), raw.ptr, raw.len, index);
    }

    pub fn setValue(self: *const Encoder, val: anytype, index: usize) void {
        self.setBytes(std.mem.asBytes(&val), index);
    }

    pub fn dispatchGroups(self: *const Encoder, groups: Size, threads: Size) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(o, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
    }

    pub fn dispatchThreads(self: *const Encoder, n: Size, threads: Size) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(o, sel("dispatchThreads:threadsPerThreadgroup:"), n, threads);
    }

    pub fn end(self: *const Encoder) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("endEncoding"));
    }
};

/// Cached Metal device and compiled OT compute pipelines.
pub const OtContext = struct {
    dev: Device,
    p_row_lse: Pipeline,
    p_col_lse: Pipeline,
    p_row_err: Pipeline,
    p_plan_cost: Pipeline,
    p_scale_neg_inv_eps: Pipeline,
    p_transpose: Pipeline,
    p_gw_matmul: Pipeline,
    p_gw_combine: Pipeline,
    p_gw_plan_diff: Pipeline,
    p_fgw_combine: Pipeline,
    p_fgw_plan_diff: Pipeline,
    p_pairwise_dist_sq: Pipeline,

    pub fn init(diag: *Diag) Error!OtContext {
        var dev = try Device.open(shader_source, diag);
        errdefer dev.deinit();

        const p_row_lse = try dev.pipeline("sinkhorn_row_lse", diag);
        errdefer p_row_lse.deinit();
        const p_col_lse = try dev.pipeline("sinkhorn_col_lse", diag);
        errdefer p_col_lse.deinit();
        const p_row_err = try dev.pipeline("sinkhorn_row_err", diag);
        errdefer p_row_err.deinit();
        const p_plan_cost = try dev.pipeline("sinkhorn_plan_cost", diag);
        errdefer p_plan_cost.deinit();
        const p_scale_neg_inv_eps = try dev.pipeline("scale_neg_inv_eps", diag);
        errdefer p_scale_neg_inv_eps.deinit();
        const p_transpose = try dev.pipeline("transpose_f32", diag);
        errdefer p_transpose.deinit();
        const p_gw_matmul = try dev.pipeline("gw_cost_matmul", diag);
        errdefer p_gw_matmul.deinit();
        const p_gw_combine = try dev.pipeline("gw_cost_combine", diag);
        errdefer p_gw_combine.deinit();
        const p_gw_plan_diff = try dev.pipeline("gw_plan_and_diff", diag);
        errdefer p_gw_plan_diff.deinit();
        const p_fgw_combine = try dev.pipeline("fgw_cost_combine", diag);
        errdefer p_fgw_combine.deinit();
        const p_fgw_plan_diff = try dev.pipeline("fgw_plan_and_diff", diag);
        errdefer p_fgw_plan_diff.deinit();
        const p_pairwise_dist_sq = try dev.pipeline("pairwise_dist_sq", diag);
        errdefer p_pairwise_dist_sq.deinit();

        return .{
            .dev = dev,
            .p_row_lse = p_row_lse,
            .p_col_lse = p_col_lse,
            .p_row_err = p_row_err,
            .p_plan_cost = p_plan_cost,
            .p_scale_neg_inv_eps = p_scale_neg_inv_eps,
            .p_transpose = p_transpose,
            .p_gw_matmul = p_gw_matmul,
            .p_gw_combine = p_gw_combine,
            .p_gw_plan_diff = p_gw_plan_diff,
            .p_fgw_combine = p_fgw_combine,
            .p_fgw_plan_diff = p_fgw_plan_diff,
            .p_pairwise_dist_sq = p_pairwise_dist_sq,
        };
    }

    pub fn deinit(self: *OtContext) void {
        self.p_pairwise_dist_sq.deinit();
        self.p_fgw_plan_diff.deinit();
        self.p_fgw_combine.deinit();
        self.p_gw_plan_diff.deinit();
        self.p_gw_combine.deinit();
        self.p_gw_matmul.deinit();
        self.p_transpose.deinit();
        self.p_scale_neg_inv_eps.deinit();
        self.p_plan_cost.deinit();
        self.p_row_err.deinit();
        self.p_col_lse.deinit();
        self.p_row_lse.deinit();
        self.dev.deinit();
        self.* = undefined;
    }

    pub fn deviceName(self: *const OtContext) []const u8 {
        return self.dev.name();
    }

    /// Compute pairwise squared Euclidean distances on Metal GPU.
    /// `x`: `[n, dim]` row-major f64, `y`: `[m, dim]` row-major f64, `out`: `[n, m]` row-major f64.
    pub fn pairwiseDistSq(
        self: *OtContext,
        x: []const f64,
        y: []const f64,
        n: usize,
        m: usize,
        dim: usize,
        out: []f64,
        diag: *Diag,
    ) Error!void {
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const bx = try self.dev.bufferUninit(n * dim * @sizeOf(f32), diag);
        defer bx.deinit();
        const by = try self.dev.bufferUninit(m * dim * @sizeOf(f32), diag);
        defer by.deinit();
        const bd = try self.dev.bufferUninit(n * m * @sizeOf(f32), diag);
        defer bd.deinit();

        const xf = bx.slice(f32);
        for (x, 0..) |v, i| xf[i] = @floatCast(v);
        const yf = by.slice(f32);
        for (y, 0..) |v, i| yf[i] = @floatCast(v);

        const cb = try self.dev.commandBuffer(diag);
        const enc = try cb.encoder(diag);
        enc.setPipeline(self.p_pairwise_dist_sq);
        enc.setBuffer(bx, 0, 0);
        enc.setBuffer(by, 0, 1);
        enc.setBuffer(bd, 0, 2);
        enc.setValue(@as(u32, @intCast(n)), 3);
        enc.setValue(@as(u32, @intCast(m)), 4);
        enc.setValue(@as(u32, @intCast(dim)), 5);
        enc.dispatchThreads(.{ .width = m, .height = n, .depth = 1 }, .{ .width = 16, .height = 16, .depth = 1 });
        enc.end();
        cb.commit();
        try cb.wait(diag);

        const df = bd.slice(f32);
        for (0..n * m) |i| out[i] = @floatCast(df[i]);
    }
};

pub fn isAvailable() bool {
    if (comptime !enabled) return false;
    var diag: Diag = .{};
    var dev = Device.open(shader_source, &diag) catch return false;
    dev.deinit();
    return true;
}

test "Metal OtContext compiles all OT kernels and runs pairwiseDistSq" {
    if (comptime !enabled) return error.SkipZigTest;
    var diag: Diag = .{};
    var ctx = OtContext.init(&diag) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();

    const x = [_]f64{ 0.0, 0.0, 0.0, 1.0, 0.0, 0.0 };
    const y = [_]f64{ 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0 };
    var d: [6]f64 = undefined;
    try ctx.pairwiseDistSq(&x, &y, 2, 3, 3, &d, &diag);

    try std.testing.expectApproxEqAbs(@as(f64, 1.0), d[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), d[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), d[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), d[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), d[4], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), d[5], 1e-5);
}
