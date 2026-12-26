// Adapted from zprop/src/cuda.zig and zafdb/src/cuda.zig (N283T).
//! Self-contained NVIDIA CUDA compute layer via Driver API + NVRTC (`dlopen` at
//! run time). Requires no CUDA SDK, no `nvcc`, and links only libc on GNU Linux:
//! CUDA kernels are compiled to PTX from source via NVRTC with an on-disk PTX
//! cache and executed using pure device VRAM allocations (`cuMemAlloc`).
//!
//! On non-GNU-Linux platforms (`comptime !enabled`), `enabled` is `false` and
//! all GPU calls return `error.CudaUnavailable` cleanly.

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal.zig");

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

pub const shader_source: [:0]const u8 = if (enabled) @embedFile("shaders/ot.cu") else "";

pub const Diag = metal.Diag;

pub const Error = error{
    CudaUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
const CUfunction = *anyopaque;
const CUstream = *anyopaque;
const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const Runtime = struct {
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemcpyHtoDAsync: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoHAsync: *const fn (*anyopaque, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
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

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadNow() ?Runtime {
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemcpyHtoDAsync = sym(@FieldType(Runtime, "cuMemcpyHtoDAsync"), cu, "cuMemcpyHtoDAsync_v2") orelse return null,
        .cuMemcpyDtoHAsync = sym(@FieldType(Runtime, "cuMemcpyDtoHAsync"), cu, "cuMemcpyDtoHAsync_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

pub const Buffer = struct {
    ptr: CUdeviceptr = 0,
    len: usize = 0,

    pub fn deinit(self: Buffer) void {
        if (comptime !enabled) return;
        if (self.ptr != 0) _ = rt().cuMemFree(self.ptr);
    }
};

pub const OtContext = struct {
    dev: CUdevice = 0,
    cu_ctx: ?CUcontext = null,
    module: ?CUmodule = null,
    stream: ?CUstream = null,
    fn_row_lse: ?CUfunction = null,
    fn_col_lse: ?CUfunction = null,
    fn_row_err: ?CUfunction = null,
    fn_plan_cost: ?CUfunction = null,
    fn_scale_neg_inv_eps: ?CUfunction = null,
    fn_transpose: ?CUfunction = null,
    fn_gw_matmul: ?CUfunction = null,
    fn_gw_combine: ?CUfunction = null,
    fn_gw_plan_diff: ?CUfunction = null,
    fn_fgw_combine: ?CUfunction = null,
    fn_fgw_plan_diff: ?CUfunction = null,
    fn_pairwise_dist_sq: ?CUfunction = null,
    cc_major: c_int = 0,
    cc_minor: c_int = 0,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn init(diag: *Diag) Error!OtContext {
        if (comptime !enabled) {
            diag.set("CUDA requires GNU Linux (linux-gnu)", .{});
            return error.CudaUnavailable;
        }
        const r = load() orelse {
            diag.set("cannot load libcuda.so.1 or libnvrtc.so", .{});
            return error.CudaUnavailable;
        };
        var res = r.cuInit(0);
        if (res != CU_SUCCESS) {
            diag.set("cuInit failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var count: c_int = 0;
        res = r.cuDeviceGetCount(&count);
        if (res != CU_SUCCESS or count <= 0) {
            diag.set("no CUDA device found (count={d})", .{count});
            return error.CudaUnavailable;
        }
        var dev: CUdevice = 0;
        res = r.cuDeviceGet(&dev, 0);
        if (res != CU_SUCCESS) {
            diag.set("cuDeviceGet(0) failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var cu_ctx: ?CUcontext = null;
        res = r.cuDevicePrimaryCtxRetain(&cu_ctx, dev);
        if (res != CU_SUCCESS or cu_ctx == null) {
            diag.set("cuDevicePrimaryCtxRetain failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);

        res = r.cuCtxSetCurrent(cu_ctx);
        if (res != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }

        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const gpa = std.heap.smp_allocator;
        const ptx = try compilePtx(r, gpa, shader_source, cc_major, cc_minor, diag);
        defer gpa.free(ptx);

        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        res = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (res != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            diag.set("CUDA PTX load failed ({s}): {s}", .{ cuErrText(res), std.mem.sliceTo(err_log[0..log_len], 0) });
            return error.ShaderCompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);

        var stream: ?CUstream = null;
        res = r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
        if (res != CU_SUCCESS or stream == null) {
            diag.set("cuStreamCreate failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuStreamDestroy(stream.?);

        var self: OtContext = .{
            .dev = dev,
            .cu_ctx = cu_ctx,
            .module = module,
            .stream = stream,
            .fn_row_lse = try getFunc(r, module.?, "sinkhorn_row_lse", diag),
            .fn_col_lse = try getFunc(r, module.?, "sinkhorn_col_lse", diag),
            .fn_row_err = try getFunc(r, module.?, "sinkhorn_row_err", diag),
            .fn_plan_cost = try getFunc(r, module.?, "sinkhorn_plan_cost", diag),
            .fn_scale_neg_inv_eps = try getFunc(r, module.?, "scale_neg_inv_eps", diag),
            .fn_transpose = try getFunc(r, module.?, "transpose_f32", diag),
            .fn_gw_matmul = try getFunc(r, module.?, "gw_cost_matmul", diag),
            .fn_gw_combine = try getFunc(r, module.?, "gw_cost_combine", diag),
            .fn_gw_plan_diff = try getFunc(r, module.?, "gw_plan_and_diff", diag),
            .fn_fgw_combine = try getFunc(r, module.?, "fgw_cost_combine", diag),
            .fn_fgw_plan_diff = try getFunc(r, module.?, "fgw_plan_and_diff", diag),
            .fn_pairwise_dist_sq = try getFunc(r, module.?, "pairwise_dist_sq", diag),
            .cc_major = cc_major,
            .cc_minor = cc_minor,
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const label = std.fmt.bufPrint(&self.name_buf, "{s} (CUDA sm_{d}{d})", .{ gpu_name, cc_major, cc_minor }) catch gpu_name;
        self.name_len = label.len;
        return self;
    }

    fn getFunc(r: *const Runtime, module: CUmodule, name: [:0]const u8, diag: *Diag) Error!CUfunction {
        var f: ?CUfunction = null;
        const res = r.cuModuleGetFunction(&f, module, name.ptr);
        if (res != CU_SUCCESS or f == null) {
            diag.set("CUDA kernel '{s}' not found: {s}", .{ name, cuErrText(res) });
            return error.PipelineFailed;
        }
        return f.?;
    }

    pub fn deinit(self: *OtContext) void {
        if (comptime !enabled) return;
        const r = rt();
        if (self.stream) |s| {
            _ = r.cuStreamSynchronize(s);
            _ = r.cuStreamDestroy(s);
        }
        if (self.module) |m| _ = r.cuModuleUnload(m);
        if (self.cu_ctx != null) _ = r.cuDevicePrimaryCtxRelease(self.dev);
        self.* = undefined;
    }

    pub fn deviceName(self: *const OtContext) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn makeCurrent(self: *const OtContext, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const res = rt().cuCtxSetCurrent(self.cu_ctx);
        if (res != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn allocBuffer(self: *const OtContext, len: usize, diag: *Diag) Error!Buffer {
        _ = self;
        if (comptime !enabled) return error.CudaUnavailable;
        const n = @max(len, 16);
        var ptr: CUdeviceptr = 0;
        const res = rt().cuMemAlloc(&ptr, n);
        if (res != CU_SUCCESS) {
            diag.set("cuMemAlloc({d} bytes) failed: {s}", .{ n, cuErrText(res) });
            return error.GpuOutOfMemory;
        }
        return .{ .ptr = ptr, .len = n };
    }

    pub fn upload(self: *const OtContext, dst: Buffer, src: []const f32, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (src.len == 0) return;
        const res = rt().cuMemcpyHtoDAsync(dst.ptr, src.ptr, src.len * @sizeOf(f32), self.stream.?);
        if (res != CU_SUCCESS) {
            diag.set("cuMemcpyHtoDAsync failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn download(self: *const OtContext, dst: []f32, src: Buffer, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (dst.len == 0) return;
        const res = rt().cuMemcpyDtoHAsync(dst.ptr, src.ptr, dst.len * @sizeOf(f32), self.stream.?);
        if (res != CU_SUCCESS) {
            diag.set("cuMemcpyDtoHAsync failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn sync(self: *const OtContext, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const res = rt().cuStreamSynchronize(self.stream.?);
        if (res != CU_SUCCESS) {
            diag.set("cuStreamSynchronize failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    fn launch(
        self: *const OtContext,
        func: CUfunction,
        gx: c_uint,
        gy: c_uint,
        bx: c_uint,
        by: c_uint,
        args: []?*anyopaque,
        diag: *Diag,
    ) Error!void {
        const res = rt().cuLaunchKernel(func, gx, gy, 1, bx, by, 1, 0, self.stream.?, args.ptr, null);
        if (res != CU_SUCCESS) {
            diag.set("cuLaunchKernel failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn launchScaleNegInvEps(self: *const OtContext, c_buf: Buffer, mr_buf: Buffer, inv_eps: f32, total: u32, diag: *Diag) Error!void {
        var p_c = c_buf.ptr;
        var p_mr = mr_buf.ptr;
        var ie = inv_eps;
        var tot = total;
        var args = [_]?*anyopaque{ &p_c, &p_mr, &ie, &tot };
        const gx: c_uint = @intCast((@as(usize, total) + 255) / 256);
        try self.launch(self.fn_scale_neg_inv_eps.?, gx, 1, 256, 1, &args, diag);
    }

    pub fn launchTranspose(self: *const OtContext, in_buf: Buffer, out_buf: Buffer, n_rows: u32, n_cols: u32, diag: *Diag) Error!void {
        var p_in = in_buf.ptr;
        var p_out = out_buf.ptr;
        var nr = n_rows;
        var nc = n_cols;
        var args = [_]?*anyopaque{ &p_in, &p_out, &nr, &nc };
        const gx: c_uint = @intCast((@as(usize, n_cols) + 15) / 16);
        const gy: c_uint = @intCast((@as(usize, n_rows) + 15) / 16);
        try self.launch(self.fn_transpose.?, gx, gy, 16, 16, &args, diag);
    }

    pub fn launchRowLse(self: *const OtContext, mr_buf: Buffer, v_buf: Buffer, log_a_buf: Buffer, u_buf: Buffer, n_rows: u32, n_cols: u32, diag: *Diag) Error!void {
        var p_mr = mr_buf.ptr;
        var p_v = v_buf.ptr;
        var p_la = log_a_buf.ptr;
        var p_u = u_buf.ptr;
        var nr = n_rows;
        var nc = n_cols;
        var args = [_]?*anyopaque{ &p_mr, &p_v, &p_la, &p_u, &nr, &nc };
        try self.launch(self.fn_row_lse.?, n_rows, 1, 256, 1, &args, diag);
    }

    pub fn launchColLse(self: *const OtContext, mr_t_buf: Buffer, u_buf: Buffer, log_b_buf: Buffer, v_buf: Buffer, n_rows: u32, n_cols: u32, diag: *Diag) Error!void {
        var p_mrt = mr_t_buf.ptr;
        var p_u = u_buf.ptr;
        var p_lb = log_b_buf.ptr;
        var p_v = v_buf.ptr;
        var nr = n_rows;
        var nc = n_cols;
        var args = [_]?*anyopaque{ &p_mrt, &p_u, &p_lb, &p_v, &nr, &nc };
        try self.launch(self.fn_col_lse.?, n_cols, 1, 256, 1, &args, diag);
    }

    pub fn launchRowErr(self: *const OtContext, mr_buf: Buffer, u_buf: Buffer, v_buf: Buffer, a_buf: Buffer, row_err_buf: Buffer, n_rows: u32, n_cols: u32, diag: *Diag) Error!void {
        var p_mr = mr_buf.ptr;
        var p_u = u_buf.ptr;
        var p_v = v_buf.ptr;
        var p_a = a_buf.ptr;
        var p_re = row_err_buf.ptr;
        var nr = n_rows;
        var nc = n_cols;
        var args = [_]?*anyopaque{ &p_mr, &p_u, &p_v, &p_a, &p_re, &nr, &nc };
        try self.launch(self.fn_row_err.?, n_rows, 1, 256, 1, &args, diag);
    }

    pub fn launchPlanCost(
        self: *const OtContext,
        c_buf: Buffer,
        mr_buf: Buffer,
        u_buf: Buffer,
        v_buf: Buffer,
        t_buf: Buffer,
        row_cost_buf: Buffer,
        row_ent_buf: Buffer,
        n_rows: u32,
        n_cols: u32,
        write_plan: u32,
        diag: *Diag,
    ) Error!void {
        var p_c = c_buf.ptr;
        var p_mr = mr_buf.ptr;
        var p_u = u_buf.ptr;
        var p_v = v_buf.ptr;
        var p_t = t_buf.ptr;
        var p_rc = row_cost_buf.ptr;
        var p_re = row_ent_buf.ptr;
        var nr = n_rows;
        var nc = n_cols;
        var wp = write_plan;
        var args = [_]?*anyopaque{ &p_c, &p_mr, &p_u, &p_v, &p_t, &p_rc, &p_re, &nr, &nc, &wp };
        try self.launch(self.fn_plan_cost.?, n_rows, 1, 256, 1, &args, diag);
    }

    pub fn launchGwMatmul(self: *const OtContext, a_buf: Buffer, b_buf: Buffer, out_buf: Buffer, m: u32, k: u32, n: u32, trans_b: u32, diag: *Diag) Error!void {
        var p_a = a_buf.ptr;
        var p_b = b_buf.ptr;
        var p_out = out_buf.ptr;
        var mv = m;
        var kv = k;
        var nv = n;
        var tb = trans_b;
        var args = [_]?*anyopaque{ &p_a, &p_b, &p_out, &mv, &kv, &nv, &tb };
        const gx: c_uint = @intCast((@as(usize, n) + 15) / 16);
        const gy: c_uint = @intCast((@as(usize, m) + 15) / 16);
        try self.launch(self.fn_gw_matmul.?, gx, gy, 16, 16, &args, diag);
    }

    pub fn launchGwCombine(self: *const OtContext, c1p_buf: Buffer, c2q_buf: Buffer, prod_buf: Buffer, cost_buf: Buffer, mr_buf: Buffer, n: u32, m: u32, inv_eps: f32, diag: *Diag) Error!void {
        var p_c1p = c1p_buf.ptr;
        var p_c2q = c2q_buf.ptr;
        var p_prod = prod_buf.ptr;
        var p_cost = cost_buf.ptr;
        var p_mr = mr_buf.ptr;
        var nv = n;
        var mv = m;
        var ie = inv_eps;
        var args = [_]?*anyopaque{ &p_c1p, &p_c2q, &p_prod, &p_cost, &p_mr, &nv, &mv, &ie };
        const gx: c_uint = @intCast((@as(usize, m) + 15) / 16);
        const gy: c_uint = @intCast((@as(usize, n) + 15) / 16);
        try self.launch(self.fn_gw_combine.?, gx, gy, 16, 16, &args, diag);
    }

    pub fn launchGwPlanDiff(
        self: *const OtContext,
        cost_buf: Buffer,
        mr_buf: Buffer,
        u_buf: Buffer,
        v_buf: Buffer,
        t_buf: Buffer,
        row_loss_buf: Buffer,
        row_diff_buf: Buffer,
        n_rows: u32,
        n_cols: u32,
        diag: *Diag,
    ) Error!void {
        var p_cost = cost_buf.ptr;
        var p_mr = mr_buf.ptr;
        var p_u = u_buf.ptr;
        var p_v = v_buf.ptr;
        var p_t = t_buf.ptr;
        var p_rl = row_loss_buf.ptr;
        var p_rd = row_diff_buf.ptr;
        var nr = n_rows;
        var nc = n_cols;
        var args = [_]?*anyopaque{ &p_cost, &p_mr, &p_u, &p_v, &p_t, &p_rl, &p_rd, &nr, &nc };
        try self.launch(self.fn_gw_plan_diff.?, n_rows, 1, 256, 1, &args, diag);
    }

    pub fn launchFgwCombine(
        self: *const OtContext,
        c1p_buf: Buffer,
        c2q_buf: Buffer,
        prod_buf: Buffer,
        m_buf: Buffer,
        gw_tens_buf: Buffer,
        mr_buf: Buffer,
        prev_log_t_buf: Buffer,
        n: u32,
        m: u32,
        alpha: f32,
        inv_eps: f32,
        ppa_mode: u32,
        diag: *Diag,
    ) Error!void {
        var p_c1p = c1p_buf.ptr;
        var p_c2q = c2q_buf.ptr;
        var p_prod = prod_buf.ptr;
        var p_m = m_buf.ptr;
        var p_tens = gw_tens_buf.ptr;
        var p_mr = mr_buf.ptr;
        var p_plt = prev_log_t_buf.ptr;
        var nv = n;
        var mv = m;
        var av = alpha;
        var ie = inv_eps;
        var pm = ppa_mode;
        var args = [_]?*anyopaque{ &p_c1p, &p_c2q, &p_prod, &p_m, &p_tens, &p_mr, &p_plt, &nv, &mv, &av, &ie, &pm };
        const gx: c_uint = @intCast((@as(usize, m) + 15) / 16);
        const gy: c_uint = @intCast((@as(usize, n) + 15) / 16);
        try self.launch(self.fn_fgw_combine.?, gx, gy, 16, 16, &args, diag);
    }

    pub fn launchFgwPlanDiff(
        self: *const OtContext,
        mr_buf: Buffer,
        u_buf: Buffer,
        v_buf: Buffer,
        t_buf: Buffer,
        log_t_buf: Buffer,
        row_diff_buf: Buffer,
        n_rows: u32,
        n_cols: u32,
        write_log_t: u32,
        diag: *Diag,
    ) Error!void {
        var p_mr = mr_buf.ptr;
        var p_u = u_buf.ptr;
        var p_v = v_buf.ptr;
        var p_t = t_buf.ptr;
        var p_lt = log_t_buf.ptr;
        var p_rd = row_diff_buf.ptr;
        var nr = n_rows;
        var nc = n_cols;
        var wlt = write_log_t;
        var args = [_]?*anyopaque{ &p_mr, &p_u, &p_v, &p_t, &p_lt, &p_rd, &nr, &nc, &wlt };
        try self.launch(self.fn_fgw_plan_diff.?, n_rows, 1, 256, 1, &args, diag);
    }

    /// Compute pairwise squared Euclidean distances on CUDA GPU.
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
        if (comptime !enabled) return error.CudaUnavailable;
        try self.makeCurrent(diag);
        const gpa = std.heap.smp_allocator;

        const hx = gpa.alloc(f32, n * dim) catch return error.GpuOutOfMemory;
        defer gpa.free(hx);
        const hy = gpa.alloc(f32, m * dim) catch return error.GpuOutOfMemory;
        defer gpa.free(hy);
        const hd = gpa.alloc(f32, n * m) catch return error.GpuOutOfMemory;
        defer gpa.free(hd);

        for (x, 0..) |v, i| hx[i] = @floatCast(v);
        for (y, 0..) |v, i| hy[i] = @floatCast(v);

        const bx = try self.allocBuffer(n * dim * @sizeOf(f32), diag);
        defer bx.deinit();
        const by = try self.allocBuffer(m * dim * @sizeOf(f32), diag);
        defer by.deinit();
        const bd = try self.allocBuffer(n * m * @sizeOf(f32), diag);
        defer bd.deinit();

        try self.upload(bx, hx, diag);
        try self.upload(by, hy, diag);

        var p_x = bx.ptr;
        var p_y = by.ptr;
        var p_d = bd.ptr;
        var nv: u32 = @intCast(n);
        var mv: u32 = @intCast(m);
        var dv: u32 = @intCast(dim);
        var args = [_]?*anyopaque{ &p_x, &p_y, &p_d, &nv, &mv, &dv };
        const gx: c_uint = @intCast((m + 15) / 16);
        const gy: c_uint = @intCast((n + 15) / 16);
        try self.launch(self.fn_pairwise_dist_sq.?, gx, gy, 16, 16, &args, diag);

        try self.download(hd, bd, diag);
        try self.sync(diag);
        for (0..n * m) |i| out[i] = @floatCast(hd[i]);
    }
};

pub fn isAvailable() bool {
    if (comptime !enabled) return false;
    var diag: Diag = .{};
    var ctx = OtContext.init(&diag) catch return false;
    ctx.deinit();
    return true;
}

fn compilePtx(r: *const Runtime, gpa: std.mem.Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int, diag: *Diag) Error![:0]u8 {
    var nvrtc_maj: c_int = 0;
    var nvrtc_min: c_int = 0;
    if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);

    var cache_dir_buf: [512]u8 = undefined;
    var cache_path_buf: [640]u8 = undefined;
    var cache_dir: ?[:0]const u8 = null;
    var cache_path: ?[:0]const u8 = null;

    var hasher = std.hash.Wyhash.init(0);
    hasher.update(source);
    hasher.update(std.mem.asBytes(&cc_major));
    hasher.update(std.mem.asBytes(&cc_minor));
    hasher.update(std.mem.asBytes(&nvrtc_maj));
    hasher.update(std.mem.asBytes(&nvrtc_min));
    const h = hasher.final();

    const dir_slice: ?[]const u8 = blk: {
        if (std.c.getenv("XDG_CACHE_HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zot\x00", .{s}) catch null;
        }
        if (std.c.getenv("HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zot\x00", .{s}) catch null;
        }
        break :blk null;
    };
    if (dir_slice) |ds| {
        cache_dir = ds[0 .. ds.len - 1 :0];
        if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
            cache_path = ps[0 .. ps.len - 1 :0];
            if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
        } else |_| {}
    }

    var arch_buf: [48]u8 = @splat(0);
    const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
    const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
    const attempts = [_][1][*:0]const u8{ .{arch_flag}, .{"--gpu-architecture=compute_80"} };
    for (attempts, 0..) |flags, idx| {
        var prog: ?nvrtcProgram = null;
        if (r.nvrtcCreateProgram(&prog, source.ptr, "ot.cu", 0, null, null) != NVRTC_SUCCESS or prog == null) {
            diag.set("nvrtcCreateProgram failed", .{});
            return error.ShaderCompileFailed;
        }
        defer _ = r.nvrtcDestroyProgram(&prog);

        var fp = [_][*:0]const u8{flags[0]};
        const comp = r.nvrtcCompileProgram(prog.?, 1, &fp);
        if (comp != NVRTC_SUCCESS) {
            if (idx == 0 and comp == 5) continue;
            var log_sz: usize = 0;
            _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
            const lb = gpa.alloc(u8, @max(log_sz, 1)) catch return error.ShaderCompileFailed;
            defer gpa.free(lb);
            if (log_sz > 0) _ = r.nvrtcGetProgramLog(prog.?, lb.ptr);
            diag.set("CUDA NVRTC compile failed: {s}", .{if (log_sz > 0) std.mem.sliceTo(lb[0..log_sz], 0) else std.mem.span(r.nvrtcGetErrorString(comp))});
            return error.ShaderCompileFailed;
        }

        var ptx_sz: usize = 0;
        if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) {
            diag.set("nvrtcGetPTXSize failed", .{});
            return error.ShaderCompileFailed;
        }
        const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch return error.GpuOutOfMemory;
        errdefer gpa.free(ptx);
        if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) {
            diag.set("nvrtcGetPTX failed", .{});
            return error.ShaderCompileFailed;
        }
        if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
        return ptx;
    }
    unreachable;
}

fn readCachedPtx(gpa: std.mem.Allocator, path: [:0]const u8) ?[:0]u8 {
    const S = struct {
        extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
        extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
        extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
    };
    const fd = S.open(path.ptr, 0);
    if (fd < 0) return null;
    defer _ = S.close(fd);
    const end = S.lseek(fd, 0, 2);
    if (end <= 0 or end > 16 * 1024 * 1024) return null;
    if (S.lseek(fd, 0, 0) != 0) return null;
    const sz: usize = @intCast(end);
    const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
    var off: usize = 0;
    while (off < sz) {
        const n = S.read(fd, buf.ptr + off, sz - off);
        if (n <= 0) {
            gpa.free(buf);
            return null;
        }
        off += @intCast(n);
    }
    return buf;
}

fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
    const S = struct {
        extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
        extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
        extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
        extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
        extern "c" fn unlink(p: [*:0]const u8) c_int;
        extern "c" fn getpid() c_int;
    };
    var parent_buf: [512]u8 = undefined;
    if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
        if (slash < parent_buf.len) {
            @memcpy(parent_buf[0..slash], dir[0..slash]);
            parent_buf[slash] = 0;
            _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
        }
    };
    _ = S.mkdir(dir.ptr, 0o755);
    var tmp_buf: [700]u8 = undefined;
    const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
    const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
    const fd = S.open(tmp_z.ptr, 577, 0o644);
    if (fd < 0) return;
    var off: usize = 0;
    var ok = true;
    while (off < ptx.len) {
        const n = S.write(fd, ptx.ptr + off, ptx.len - off);
        if (n <= 0) {
            ok = false;
            break;
        }
        off += @intCast(n);
    }
    _ = S.close(fd);
    if (ok) {
        if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
    } else {
        _ = S.unlink(tmp_z.ptr);
    }
}

test "CUDA OtContext compiles all OT kernels and runs pairwiseDistSq" {
    if (comptime !enabled) return error.SkipZigTest;
    var diag: Diag = .{};
    var ctx = OtContext.init(&diag) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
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
