//! Conformational ensemble & matrix I/O built on `zbiokit-commons`.
//!
//! Supported inputs:
//! - Multi-model `.pdb` (optionally compressed `.gz`, `.zst`, `.lz4`)
//! - Multi-model `.cif` / `.mmcif` (optionally compressed)
//! - `.xtc` and `.dcd` MD trajectories (with optional PDB/mmCIF topology for C-alpha selection)
//! - 2D/1D `.npy` (little-endian float32/float64 C-order) and `.csv`/`.tsv` numeric matrices/vectors
//!
//! Cost matrix metrics for conformational ensembles:
//! - `rmsd`: pairwise proper-rotation Kabsch C-alpha RMSD (`zbiokit_commons.geom.kabsch`)
//! - `dmat`: Euclidean distance between internal C-alpha pairwise distance vectors (rigid-invariant)
//! - `euclidean`: pairwise Euclidean distance between flattened coordinate vectors (supports Metal GPU for sq dist)

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const metal = @import("metal.zig");
const cuda = @import("cuda.zig");

const Vec3 = commons.geom.Vec3;

pub const Error = error{
    UnsupportedFormat,
    EmptyEnsemble,
    InconsistentAtomCount,
    AtomCountMismatch,
    InvalidMatrix,
    UnsupportedDType,
    FortranOrderUnsupported,
    TopologyRequired,
    InvalidNumber,
    EmptyMatrix,
} || Allocator.Error;

pub const Metric = enum {
    rmsd,
    dmat,
    euclidean,

    pub fn parse(s: []const u8) ?Metric {
        if (std.mem.eql(u8, s, "rmsd")) return .rmsd;
        if (std.mem.eql(u8, s, "dmat")) return .dmat;
        if (std.mem.eql(u8, s, "euclidean")) return .euclidean;
        return null;
    }

    pub fn name(self: Metric) []const u8 {
        return switch (self) {
            .rmsd => "rmsd",
            .dmat => "dmat",
            .euclidean => "euclidean",
        };
    }
};

pub const Matrix = struct {
    allocator: Allocator,
    rows: usize,
    cols: usize,
    data: []f64,

    pub fn deinit(self: *Matrix) void {
        self.allocator.free(self.data);
        self.* = undefined;
    }

    pub fn at(self: *const Matrix, r: usize, c: usize) f64 {
        return self.data[r * self.cols + c];
    }
};

pub const Ensemble = struct {
    allocator: Allocator,
    n_frames: usize,
    n_atoms: usize,
    /// Flat array of length `n_frames * n_atoms` (`frame * n_atoms + atom`).
    coords: []Vec3,

    pub fn deinit(self: *Ensemble) void {
        self.allocator.free(self.coords);
        self.* = undefined;
    }

    pub fn frame(self: *const Ensemble, idx: usize) []const Vec3 {
        return self.coords[idx * self.n_atoms .. (idx + 1) * self.n_atoms];
    }
};

pub const LoadOptions = struct {
    chain: ?[]const u8 = null,
    topology_path: ?[]const u8 = null,
    stride: usize = 1,
    max_frames: usize = 0,
    max_bytes: usize = 512 * 1024 * 1024,
};

fn shouldKeepAlt(alt: u8) bool {
    return alt == 0 or alt == ' ' or alt == 'A' or alt == 'a' or alt == '1';
}

pub fn loadEnsemble(allocator: Allocator, io: std.Io, path: []const u8, opts: LoadOptions) !Ensemble {
    const det = commons.io.format.fromPath(path);
    return switch (det.format) {
        .pdb, .pqr => blk: {
            const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, path, opts.max_bytes);
            defer allocator.free(raw);
            break :blk loadPdbEnsemble(allocator, raw, opts);
        },
        .mmcif => blk: {
            const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, path, opts.max_bytes);
            defer allocator.free(raw);
            break :blk loadCifEnsemble(allocator, raw, opts);
        },
        .xtc => loadXtcEnsemble(allocator, io, path, opts),
        .dcd => loadDcdEnsemble(allocator, io, path, opts),
        else => error.UnsupportedFormat,
    };
}

pub fn loadPdbEnsemble(allocator: Allocator, source: []const u8, opts: LoadOptions) !Ensemble {
    const stride = @max(@as(usize, 1), opts.stride);
    var frames_coords: std.ArrayList(Vec3) = .empty;
    errdefer frames_coords.deinit(allocator);
    var cur_frame: std.ArrayList(Vec3) = .empty;
    defer cur_frame.deinit(allocator);

    var n_atoms: ?usize = null;
    var n_frames: usize = 0;
    var raw_frame_idx: usize = 0;
    var cur_model: ?i32 = null;

    var it = commons.io.pdb.RecordIterator.init(source);
    while (try it.next()) |rec| {
        switch (rec) {
            .model => |m| {
                if (cur_frame.items.len > 0) {
                    try flushFrame(allocator, &frames_coords, &cur_frame, &n_atoms, &n_frames, &raw_frame_idx, stride, opts.max_frames);
                    if (opts.max_frames > 0 and n_frames >= opts.max_frames) break;
                }
                cur_model = m;
            },
            .endmdl => {
                if (cur_frame.items.len > 0) {
                    try flushFrame(allocator, &frames_coords, &cur_frame, &n_atoms, &n_frames, &raw_frame_idx, stride, opts.max_frames);
                    if (opts.max_frames > 0 and n_frames >= opts.max_frames) break;
                }
                cur_model = null;
            },
            .atom => |a| {
                if (a.is_hetatm) continue;
                if (!std.mem.eql(u8, a.name, "CA")) continue;
                if (!shouldKeepAlt(a.alt_loc)) continue;
                if (opts.chain) |ch| {
                    if (ch.len != 1 or a.chain_id != ch[0]) continue;
                }
                try cur_frame.append(allocator, Vec3.init(a.x, a.y, a.z));
            },
            else => {},
        }
    }
    if (cur_frame.items.len > 0 and (opts.max_frames == 0 or n_frames < opts.max_frames)) {
        try flushFrame(allocator, &frames_coords, &cur_frame, &n_atoms, &n_frames, &raw_frame_idx, stride, opts.max_frames);
    }

    if (n_frames == 0 or n_atoms == null or n_atoms.? == 0) return error.EmptyEnsemble;
    return .{
        .allocator = allocator,
        .n_frames = n_frames,
        .n_atoms = n_atoms.?,
        .coords = try frames_coords.toOwnedSlice(allocator),
    };
}

pub fn loadCifEnsemble(allocator: Allocator, source: []const u8, opts: LoadOptions) !Ensemble {
    const stride = @max(@as(usize, 1), opts.stride);
    var site_list = try commons.io.cif_parser.parseAtomSites(allocator, source, .{
        .include_hetatm = false,
        .first_model_only = false,
        .prefer_auth = true,
    });
    defer site_list.deinit();

    var frames_coords: std.ArrayList(Vec3) = .empty;
    errdefer frames_coords.deinit(allocator);
    var cur_frame: std.ArrayList(Vec3) = .empty;
    defer cur_frame.deinit(allocator);

    var n_atoms: ?usize = null;
    var n_frames: usize = 0;
    var raw_frame_idx: usize = 0;
    var cur_model: ?i32 = null;

    for (site_list.atoms) |a| {
        if (cur_model) |cm| {
            if (a.model_num != cm) {
                if (cur_frame.items.len > 0) {
                    try flushFrame(allocator, &frames_coords, &cur_frame, &n_atoms, &n_frames, &raw_frame_idx, stride, opts.max_frames);
                    if (opts.max_frames > 0 and n_frames >= opts.max_frames) break;
                }
                cur_model = a.model_num;
            }
        } else {
            cur_model = a.model_num;
        }
        if (!std.mem.eql(u8, a.atom_name, "CA")) continue;
        if (!shouldKeepAlt(a.alt_id)) continue;
        if (opts.chain) |ch| {
            if (!std.mem.eql(u8, a.chain_id, ch) and !std.mem.eql(u8, a.auth_chain_id, ch)) continue;
        }
        try cur_frame.append(allocator, Vec3.init(a.x, a.y, a.z));
    }
    if (cur_frame.items.len > 0 and (opts.max_frames == 0 or n_frames < opts.max_frames)) {
        try flushFrame(allocator, &frames_coords, &cur_frame, &n_atoms, &n_frames, &raw_frame_idx, stride, opts.max_frames);
    }

    if (n_frames == 0 or n_atoms == null or n_atoms.? == 0) return error.EmptyEnsemble;
    return .{
        .allocator = allocator,
        .n_frames = n_frames,
        .n_atoms = n_atoms.?,
        .coords = try frames_coords.toOwnedSlice(allocator),
    };
}

fn loadCaIndicesFromTopology(allocator: Allocator, io: std.Io, path: []const u8, chain: ?[]const u8, max_bytes: usize) ![]usize {
    const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, path, max_bytes);
    defer allocator.free(raw);
    const det = commons.io.format.fromPath(path);

    var indices: std.ArrayList(usize) = .empty;
    errdefer indices.deinit(allocator);

    switch (det.format) {
        .pdb, .pqr => {
            var it = commons.io.pdb.RecordIterator.init(raw);
            var idx: usize = 0;
            var first_model: ?i32 = null;
            while (try it.next()) |rec| {
                if (rec == .atom) {
                    const a = rec.atom;
                    if (first_model == null) first_model = a.model_num;
                    if (a.model_num != first_model.?) break;
                    if (!a.is_hetatm and std.mem.eql(u8, a.name, "CA") and shouldKeepAlt(a.alt_loc)) {
                        if (chain) |ch| {
                            if (ch.len != 1 or a.chain_id != ch[0]) {
                                idx += 1;
                                continue;
                            }
                        }
                        try indices.append(allocator, idx);
                    }
                    idx += 1;
                }
            }
        },
        .mmcif => {
            var site_list = try commons.io.cif_parser.parseAtomSites(allocator, raw, .{
                .include_hetatm = true,
                .first_model_only = true,
                .prefer_auth = true,
            });
            defer site_list.deinit();
            for (site_list.atoms, 0..) |a, idx| {
                if (!a.is_hetatm and std.mem.eql(u8, a.atom_name, "CA") and shouldKeepAlt(a.alt_id)) {
                    if (chain) |ch| {
                        if (!std.mem.eql(u8, a.chain_id, ch) and !std.mem.eql(u8, a.auth_chain_id, ch)) continue;
                    }
                    try indices.append(allocator, idx);
                }
            }
        },
        else => return error.UnsupportedFormat,
    }
    if (indices.items.len == 0) return error.EmptyEnsemble;
    return indices.toOwnedSlice(allocator);
}

fn loadXtcEnsemble(allocator: Allocator, io: std.Io, path: []const u8, opts: LoadOptions) !Ensemble {
    const stride = @max(@as(usize, 1), opts.stride);
    const ca_idx: ?[]usize = if (opts.topology_path) |tp|
        try loadCaIndicesFromTopology(allocator, io, tp, opts.chain, opts.max_bytes)
    else
        null;
    defer if (ca_idx) |ci| allocator.free(ci);

    var reader = try commons.io.traj.xtc.XtcReader.open(io, allocator, path);
    defer reader.deinit();

    var frames_coords: std.ArrayList(Vec3) = .empty;
    errdefer frames_coords.deinit(allocator);
    var n_atoms: usize = 0;
    var n_frames: usize = 0;
    var raw_idx: usize = 0;

    while (try reader.next()) |f| {
        defer raw_idx += 1;
        if (raw_idx % stride != 0) continue;
        if (ca_idx) |indices| {
            if (n_frames == 0) n_atoms = indices.len;
            for (indices) |ai| {
                if (ai >= f.x.len) return error.InconsistentAtomCount;
                try frames_coords.append(allocator, Vec3.init(f.x[ai], f.y[ai], f.z[ai]));
            }
        } else {
            if (n_frames == 0) n_atoms = f.x.len;
            if (f.x.len != n_atoms) return error.InconsistentAtomCount;
            for (0..f.x.len) |i| {
                try frames_coords.append(allocator, Vec3.init(f.x[i], f.y[i], f.z[i]));
            }
        }
        n_frames += 1;
        if (opts.max_frames > 0 and n_frames >= opts.max_frames) break;
    }

    if (n_frames == 0 or n_atoms == 0) return error.EmptyEnsemble;
    return .{
        .allocator = allocator,
        .n_frames = n_frames,
        .n_atoms = n_atoms,
        .coords = try frames_coords.toOwnedSlice(allocator),
    };
}

fn loadDcdEnsemble(allocator: Allocator, io: std.Io, path: []const u8, opts: LoadOptions) !Ensemble {
    const stride = @max(@as(usize, 1), opts.stride);
    const ca_idx: ?[]usize = if (opts.topology_path) |tp|
        try loadCaIndicesFromTopology(allocator, io, tp, opts.chain, opts.max_bytes)
    else
        null;
    defer if (ca_idx) |ci| allocator.free(ci);

    var reader = try commons.io.traj.dcd.DcdReader.open(io, allocator, path);
    defer reader.deinit();

    var frames_coords: std.ArrayList(Vec3) = .empty;
    errdefer frames_coords.deinit(allocator);
    var n_atoms: usize = 0;
    var n_frames: usize = 0;
    var raw_idx: usize = 0;

    while (try reader.next()) |f| {
        defer raw_idx += 1;
        if (raw_idx % stride != 0) continue;
        if (ca_idx) |indices| {
            if (n_frames == 0) n_atoms = indices.len;
            for (indices) |ai| {
                if (ai >= f.x.len) return error.InconsistentAtomCount;
                try frames_coords.append(allocator, Vec3.init(f.x[ai], f.y[ai], f.z[ai]));
            }
        } else {
            if (n_frames == 0) n_atoms = f.x.len;
            if (f.x.len != n_atoms) return error.InconsistentAtomCount;
            for (0..f.x.len) |i| {
                try frames_coords.append(allocator, Vec3.init(f.x[i], f.y[i], f.z[i]));
            }
        }
        n_frames += 1;
        if (opts.max_frames > 0 and n_frames >= opts.max_frames) break;
    }

    if (n_frames == 0 or n_atoms == 0) return error.EmptyEnsemble;
    return .{
        .allocator = allocator,
        .n_frames = n_frames,
        .n_atoms = n_atoms,
        .coords = try frames_coords.toOwnedSlice(allocator),
    };
}

fn flushFrame(
    allocator: Allocator,
    frames_coords: *std.ArrayList(Vec3),
    cur_frame: *std.ArrayList(Vec3),
    n_atoms: *?usize,
    n_frames: *usize,
    raw_frame_idx: *usize,
    stride: usize,
    max_frames: usize,
) !void {
    defer cur_frame.clearRetainingCapacity();
    defer raw_frame_idx.* += 1;
    if (n_atoms.*) |expected| {
        if (cur_frame.items.len != expected) return error.InconsistentAtomCount;
    } else {
        n_atoms.* = cur_frame.items.len;
    }
    if (raw_frame_idx.* % stride != 0) return;
    if (max_frames > 0 and n_frames.* >= max_frames) return;
    try frames_coords.appendSlice(allocator, cur_frame.items);
    n_frames.* += 1;
}

/// Compute pairwise cost matrix (`ens_a.n_frames x ens_b.n_frames`) between two ensembles.
pub fn pairwiseCost(
    allocator: Allocator,
    ens_a: *const Ensemble,
    ens_b: *const Ensemble,
    metric: Metric,
    metal_ctx: ?*metal.OtContext,
) !Matrix {
    return pairwiseCostWithCuda(allocator, ens_a, ens_b, metric, metal_ctx, null);
}

pub fn pairwiseCostWithCuda(
    allocator: Allocator,
    ens_a: *const Ensemble,
    ens_b: *const Ensemble,
    metric: Metric,
    metal_ctx: ?*metal.OtContext,
    cuda_ctx: ?*cuda.OtContext,
) !Matrix {
    if (ens_a.n_atoms != ens_b.n_atoms) return error.AtomCountMismatch;
    const n = ens_a.n_frames;
    const m = ens_b.n_frames;
    const k = ens_a.n_atoms;
    const same_ens = ens_a == ens_b;

    const data = try allocator.alloc(f64, n * m);
    errdefer allocator.free(data);

    switch (metric) {
        .rmsd => {
            if (same_ens) {
                for (0..n) |i| {
                    data[i * m + i] = 0.0;
                    const fi = ens_a.frame(i);
                    for (i + 1..m) |j| {
                        const fit = try commons.geom.kabsch(fi, ens_b.frame(j));
                        data[i * m + j] = fit.rmsd;
                        data[j * m + i] = fit.rmsd;
                    }
                }
            } else {
                for (0..n) |i| {
                    const fi = ens_a.frame(i);
                    for (0..m) |j| {
                        const fit = try commons.geom.kabsch(fi, ens_b.frame(j));
                        data[i * m + j] = fit.rmsd;
                    }
                }
            }
        },
        .dmat => {
            // Pairwise Euclidean distance between upper-triangle internal C-alpha distance vectors.
            const p_len = k * (k - 1) / 2;
            const va = try buildDistVectors(allocator, ens_a, p_len);
            defer allocator.free(va);
            const vb = if (same_ens) va else try buildDistVectors(allocator, ens_b, p_len);
            defer if (!same_ens) allocator.free(vb);

            if (metal_ctx) |ctx| {
                var diag: metal.Diag = .{};
                ctx.pairwiseDistSq(va, vb, n, m, p_len, data, &diag) catch {
                    computePairwiseDistSqCpu(va, vb, n, m, p_len, data);
                };
            } else if (cuda_ctx) |ctx| {
                var diag: cuda.Diag = .{};
                ctx.pairwiseDistSq(va, vb, n, m, p_len, data, &diag) catch {
                    computePairwiseDistSqCpu(va, vb, n, m, p_len, data);
                };
            } else {
                computePairwiseDistSqCpu(va, vb, n, m, p_len, data);
            }
            const scale = if (p_len > 0) 1.0 / @as(f64, @floatFromInt(p_len)) else 1.0;
            for (data) |*v| v.* = @sqrt(@max(0.0, v.* * scale));
        },
        .euclidean => {
            const dim = k * 3;
            const xa = try flattenCoords(allocator, ens_a);
            defer allocator.free(xa);
            const xb = if (same_ens) xa else try flattenCoords(allocator, ens_b);
            defer if (!same_ens) allocator.free(xb);

            if (metal_ctx) |ctx| {
                var diag: metal.Diag = .{};
                ctx.pairwiseDistSq(xa, xb, n, m, dim, data, &diag) catch {
                    computePairwiseDistSqCpu(xa, xb, n, m, dim, data);
                };
            } else if (cuda_ctx) |ctx| {
                var diag: cuda.Diag = .{};
                ctx.pairwiseDistSq(xa, xb, n, m, dim, data, &diag) catch {
                    computePairwiseDistSqCpu(xa, xb, n, m, dim, data);
                };
            } else {
                computePairwiseDistSqCpu(xa, xb, n, m, dim, data);
            }
            for (data) |*v| v.* = @sqrt(@max(0.0, v.*));
        },
    }

    return .{ .allocator = allocator, .rows = n, .cols = m, .data = data };
}

fn flattenCoords(allocator: Allocator, ens: *const Ensemble) ![]f64 {
    const out = try allocator.alloc(f64, ens.n_frames * ens.n_atoms * 3);
    for (ens.coords, 0..) |p, i| {
        out[i * 3 + 0] = p.x;
        out[i * 3 + 1] = p.y;
        out[i * 3 + 2] = p.z;
    }
    return out;
}

fn buildDistVectors(allocator: Allocator, ens: *const Ensemble, p_len: usize) ![]f64 {
    const out = try allocator.alloc(f64, ens.n_frames * p_len);
    const k = ens.n_atoms;
    for (0..ens.n_frames) |f| {
        const pts = ens.frame(f);
        var col: usize = 0;
        for (0..k) |i| {
            for (i + 1..k) |j| {
                out[f * p_len + col] = pts[i].dist(pts[j]);
                col += 1;
            }
        }
    }
    return out;
}

fn computePairwiseDistSqCpu(x: []const f64, y: []const f64, n: usize, m: usize, dim: usize, out: []f64) void {
    for (0..n) |i| {
        const xi = x[i * dim .. (i + 1) * dim];
        for (0..m) |j| {
            const yj = y[j * dim .. (j + 1) * dim];
            var acc: f64 = 0.0;
            for (0..dim) |d| {
                const diff = xi[d] - yj[d];
                acc += diff * diff;
            }
            out[i * m + j] = acc;
        }
    }
}

/// Load a 2D numeric matrix from `.npy` (float32/float64 C-order) or `.csv`/`.tsv`.
pub fn loadMatrix(allocator: Allocator, io: std.Io, path: []const u8) !Matrix {
    const bytes = try commons.io.file.readFileOnce(allocator, io, path);
    defer allocator.free(bytes);

    if (bytes.len >= 6 and std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) {
        return loadMatrixNpy(allocator, bytes);
    }
    const delim: u8 = if (std.mem.endsWith(u8, path, ".tsv")) '\t' else ',';
    return loadMatrixCsv(allocator, bytes, delim);
}

pub fn loadMatrixNpy(allocator: Allocator, bytes: []const u8) !Matrix {
    const view = try commons.io.ml.npy.parse(bytes);
    if (view.fortran_order) return error.FortranOrderUnsupported;
    if (view.ndim != 2) return error.InvalidMatrix;
    const rows = view.shape[0];
    const cols = view.shape[1];
    const total = rows * cols;
    if (total == 0) return error.EmptyMatrix;

    const data = try allocator.alloc(f64, total);
    errdefer allocator.free(data);

    if (std.mem.eql(u8, view.descr, "<f8") or std.mem.eql(u8, view.descr, "=f8")) {
        if (view.data.len < total * 8) return error.InvalidMatrix;
        for (0..total) |i| {
            const raw = std.mem.readInt(u64, view.data[i * 8 ..][0..8], .little);
            data[i] = @bitCast(raw);
        }
    } else if (std.mem.eql(u8, view.descr, "<f4") or std.mem.eql(u8, view.descr, "=f4")) {
        if (view.data.len < total * 4) return error.InvalidMatrix;
        for (0..total) |i| {
            const raw = std.mem.readInt(u32, view.data[i * 4 ..][0..4], .little);
            const f: f32 = @bitCast(raw);
            data[i] = @floatCast(f);
        }
    } else {
        return error.UnsupportedDType;
    }

    return .{ .allocator = allocator, .rows = rows, .cols = cols, .data = data };
}

pub fn loadMatrixCsv(allocator: Allocator, bytes: []const u8, delimiter: u8) !Matrix {
    var it = commons.io.csv.RowIterator.init(allocator, bytes, .{ .delimiter = delimiter });
    defer it.deinit();

    var values: std.ArrayList(f64) = .empty;
    errdefer values.deinit(allocator);
    var rows: usize = 0;
    var cols: ?usize = null;

    while (try it.next()) |fields| {
        if (fields.len == 0) continue;
        if (fields.len == 1 and std.mem.trim(u8, fields[0], " \t\r").len == 0) continue;
        if (cols) |c| {
            if (fields.len != c) return error.InvalidMatrix;
        } else {
            cols = fields.len;
        }
        for (fields) |f| {
            const t = std.mem.trim(u8, f, " \t\r");
            const v = commons.io.fast_parse.parseFloat(t) catch return error.InvalidNumber;
            try values.append(allocator, v);
        }
        rows += 1;
    }

    if (rows == 0 or cols == null or cols.? == 0) return error.EmptyMatrix;
    return .{
        .allocator = allocator,
        .rows = rows,
        .cols = cols.?,
        .data = try values.toOwnedSlice(allocator),
    };
}

/// Load a 1D weight vector from `.npy` (float32/float64) or `.csv`/`.tsv`.
pub fn loadVector(allocator: Allocator, io: std.Io, path: []const u8) ![]f64 {
    const bytes = try commons.io.file.readFileOnce(allocator, io, path);
    defer allocator.free(bytes);

    if (bytes.len >= 6 and std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) {
        const view = try commons.io.ml.npy.parse(bytes);
        if (view.ndim != 1) return error.InvalidMatrix;
        const n = view.shape[0];
        if (n == 0) return error.EmptyMatrix;
        const data = try allocator.alloc(f64, n);
        errdefer allocator.free(data);
        if (std.mem.eql(u8, view.descr, "<f8") or std.mem.eql(u8, view.descr, "=f8")) {
            if (view.data.len < n * 8) return error.InvalidMatrix;
            for (0..n) |i| data[i] = @bitCast(std.mem.readInt(u64, view.data[i * 8 ..][0..8], .little));
        } else if (std.mem.eql(u8, view.descr, "<f4") or std.mem.eql(u8, view.descr, "=f4")) {
            if (view.data.len < n * 4) return error.InvalidMatrix;
            for (0..n) |i| {
                const f: f32 = @bitCast(std.mem.readInt(u32, view.data[i * 4 ..][0..4], .little));
                data[i] = @floatCast(f);
            }
        } else return error.UnsupportedDType;
        return data;
    }

    const delim: u8 = if (std.mem.endsWith(u8, path, ".tsv")) '\t' else ',';
    var mat = try loadMatrixCsv(allocator, bytes, delim);
    defer mat.deinit();
    if (mat.rows != 1 and mat.cols != 1) return error.InvalidMatrix;
    return allocator.dupe(f64, mat.data);
}

pub fn writeMatrixNpy(w: *std.Io.Writer, data: []const f64, rows: usize, cols: usize) !void {
    const shape = [_]usize{ rows, cols };
    try commons.io.ml.npy.writeRaw(w, "<f8", &shape, std.mem.sliceAsBytes(data));
}

pub fn writeMatrixCsv(w: *std.Io.Writer, data: []const f64, rows: usize, cols: usize) !void {
    for (0..rows) |i| {
        for (0..cols) |j| {
            if (j > 0) try w.writeByte(',');
            try w.print("{d:.10}", .{data[i * cols + j]});
        }
        try w.writeByte('\n');
    }
}

test "loadMatrixCsv and pairwise RMSD on multi-model PDB" {
    const alloc = std.testing.allocator;
    const csv_data = "0.0,1.5\n1.5,0.0\n";
    var mat = try loadMatrixCsv(alloc, csv_data, ',');
    defer mat.deinit();
    try std.testing.expectEqual(@as(usize, 2), mat.rows);
    try std.testing.expectEqual(@as(usize, 2), mat.cols);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), mat.at(0, 1), 1e-12);

    const pdb_data =
        \\MODEL        1
        \\ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
        \\ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00  0.00           C
        \\ATOM      3  CA  VAL A   3       3.800   3.800   0.000  1.00  0.00           C
        \\ENDMDL
        \\MODEL        2
        \\ATOM      1  CA  ALA A   1      10.000   0.000   0.000  1.00  0.00           C
        \\ATOM      2  CA  GLY A   2      10.000   3.800   0.000  1.00  0.00           C
        \\ATOM      3  CA  VAL A   3       6.200   3.800   0.000  1.00  0.00           C
        \\ENDMDL
        \\
    ;
    var ens = try loadPdbEnsemble(alloc, pdb_data, .{});
    defer ens.deinit();
    try std.testing.expectEqual(@as(usize, 2), ens.n_frames);
    try std.testing.expectEqual(@as(usize, 3), ens.n_atoms);

    // Model 2 is a pure 90-deg rotation + translation of Model 1 -> Kabsch RMSD == 0.
    var rmsd_mat = try pairwiseCost(alloc, &ens, &ens, .rmsd, null);
    defer rmsd_mat.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), rmsd_mat.at(0, 1), 1e-9);

    var dmat = try pairwiseCost(alloc, &ens, &ens, .dmat, null);
    defer dmat.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), dmat.at(0, 1), 1e-9);
}
