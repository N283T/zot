const std = @import("std");
const build_options = @import("build_options");
const zot = @import("zot");
const commons = @import("zbiokit_commons");

const jsonl = commons.io.jsonl;
const sinkhorn = zot.sinkhorn;
const gw = zot.gw;
const fgw = zot.fgw;
const ensemble = zot.ensemble;
const metal = zot.metal;
const cuda = zot.cuda;

const usage_text =
    \\zot {s} — entropic Sinkhorn Optimal Transport, Gromov-Wasserstein & Fused GW metrics
    \\
    \\USAGE:
    \\  zot <command> [OPTIONS]
    \\
    \\COMMANDS:
    \\  sinkhorn <cost>                 Log-domain Sinkhorn-Knopp OT (or divergence with --divergence)
    \\  gw <c1> <c2>                    Entropic Gromov-Wasserstein (squared loss, O(n^2 m + n m^2))
    \\  fgw [OPTIONS]                   Fused Gromov-Wasserstein (matrices, point clouds, or --pairs batch)
    \\  ensemble <ens1> <ens2>          Compare two conformational ensembles (PDB/mmCIF/XTC/DCD)
    \\  version                         Print version
    \\  help                            Print this help message
    \\
    \\SUPPORTED INPUTS:
    \\  Matrices / weights: .npy (f32/f64 C-order), .csv, .tsv
    \\  Point clouds:       .csv, .tsv, .npy ([N, D>=3]), .jsonl (cols 0..2 = xyz, cols 3.. = features)
    \\  Ensembles:          multi-model .pdb/.cif/.mmcif (optionally .gz/.zst/.lz4), .xtc, .dcd
    \\
    \\OPTIONS:
    \\  --device auto|cuda|metal|cpu    Compute backend (default: auto)
    \\  --eps F, --reg F                Entropic regularization strength > 0 (default: 0.1)
    \\  --alpha F                       FGW trade-off in [0, 1] (0=feature OT, 1=structural GW; default: 0.5)
    \\  --solver pgd|ppa|cg             FGW solver: entropic PGD, proximal PPA, or Frank-Wolfe CG (default: pgd)
    \\  --c1 PATH                       FGW source intra-domain cost matrix (.npy/.csv/.tsv)
    \\  --c2 PATH                       FGW target intra-domain cost matrix (.npy/.csv/.tsv)
    \\  --m PATH                        FGW cross-domain feature cost matrix (.npy/.csv/.tsv)
    \\  --p1 PATH                       FGW source point cloud + features (.csv/.tsv/.npy/.jsonl)
    \\  --p2 PATH                       FGW target point cloud + features (.csv/.tsv/.npy/.jsonl)
    \\  --pairs PATH                    FGW batch JSONL manifest (each line: p1/p2 or c1/c2/m)
    \\  --normalize-dist                Scale C1 and C2 by max distance for scale-invariant comparison
    \\  --normalize-feat                Scale feature cost matrix M by max entry
    \\  --feat-metric sqeuclidean|euclidean  Point-cloud feature cost metric (default: sqeuclidean)
    \\  --max-iter N                    Maximum outer iterations (default: 1000 sinkhorn, 500 gw/fgw)
    \\  --inner-max-iter N              Maximum inner Sinkhorn iterations for gw/fgw (default: 2000)
    \\  --tol F                         Convergence tolerance (default: 1e-9)
    \\  --check-every N                 Iterations per convergence check (default: 10)
    \\  --divergence                    Compute debiased Sinkhorn divergence S_eps(mu, nu)
    \\  --a PATH                        Source weights vector (.npy/.csv/.tsv; default: uniform)
    \\  --b PATH                        Target weights vector (.npy/.csv/.tsv; default: uniform)
    \\  --c-aa PATH                     Intra-source cost matrix for Sinkhorn divergence
    \\  --c-bb PATH                     Intra-target cost matrix for Sinkhorn divergence
    \\  --top1 PATH                     Topology PDB/mmCIF for ensemble 1 (.xtc/.dcd C-alpha selection)
    \\  --top2 PATH                     Topology PDB/mmCIF for ensemble 2 (.xtc/.dcd C-alpha selection)
    \\  --chain ID                      Filter to a single chain ID (ensemble mode)
    \\  --metric rmsd|dmat|euclidean    Ensemble pairwise cost metric (default: rmsd)
    \\  --mode sinkhorn|gw|both         Ensemble comparison method (default: sinkhorn)
    \\  --stride N                      Frame stride for ensemble inputs (default: 1)
    \\  --max-frames N                  Maximum frames per ensemble (0=all)
    \\  --emit-plan PATH                Write optimal transport plan to PATH (.npy or .csv)
    \\  --json                          Emit machine-readable JSON (JSONL for --pairs)
    \\  --out PATH                      Write output to PATH instead of stdout
    \\  -h, --help                      Show help
    \\  -V, --version                   Show version
    \\
;

const Command = enum {
    sinkhorn,
    gw,
    fgw,
    ensemble,
    version,
    help,
};

const EnsembleMode = enum {
    sinkhorn,
    gw,
    both,

    fn parse(s: []const u8) ?EnsembleMode {
        if (std.mem.eql(u8, s, "sinkhorn")) return .sinkhorn;
        if (std.mem.eql(u8, s, "gw")) return .gw;
        if (std.mem.eql(u8, s, "both")) return .both;
        return null;
    }
};

const CliConfig = struct {
    cmd: Command = .help,
    input1: ?[]const u8 = null,
    input2: ?[]const u8 = null,
    input3: ?[]const u8 = null,
    device: sinkhorn.DeviceMode = .auto,
    eps: f64 = 0.1,
    alpha: f64 = 0.5,
    solver: fgw.Solver = .pgd,
    c1_path: ?[]const u8 = null,
    c2_path: ?[]const u8 = null,
    m_path: ?[]const u8 = null,
    p1_path: ?[]const u8 = null,
    p2_path: ?[]const u8 = null,
    pairs_path: ?[]const u8 = null,
    normalize_dist: bool = false,
    normalize_feat: bool = false,
    feat_metric: fgw.FeatureMetric = .sqeuclidean,
    max_iter: ?usize = null,
    inner_max_iter: usize = 2000,
    tol: f64 = 1e-9,
    check_every: usize = 10,
    divergence: bool = false,
    a_path: ?[]const u8 = null,
    b_path: ?[]const u8 = null,
    c_aa_path: ?[]const u8 = null,
    c_bb_path: ?[]const u8 = null,
    top1_path: ?[]const u8 = null,
    top2_path: ?[]const u8 = null,
    chain: ?[]const u8 = null,
    metric: ensemble.Metric = .rmsd,
    ens_mode: EnsembleMode = .sinkhorn,
    stride: usize = 1,
    max_frames: usize = 0,
    emit_plan_path: ?[]const u8 = null,
    json: bool = false,
    out_path: ?[]const u8 = null,
};

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("Error: " ++ fmt ++ "\n", args);
    std.process.exit(2);
}

fn parseArgs(args: []const []const u8) CliConfig {
    if (args.len < 2) return .{ .cmd = .help };

    var cfg: CliConfig = .{};
    const first = args[1];
    if (std.mem.eql(u8, first, "sinkhorn")) {
        cfg.cmd = .sinkhorn;
    } else if (std.mem.eql(u8, first, "gw")) {
        cfg.cmd = .gw;
    } else if (std.mem.eql(u8, first, "fgw")) {
        cfg.cmd = .fgw;
    } else if (std.mem.eql(u8, first, "ensemble")) {
        cfg.cmd = .ensemble;
    } else if (std.mem.eql(u8, first, "version") or std.mem.eql(u8, first, "-V") or std.mem.eql(u8, first, "--version")) {
        return .{ .cmd = .version };
    } else if (std.mem.eql(u8, first, "help") or std.mem.eql(u8, first, "-h") or std.mem.eql(u8, first, "--help")) {
        return .{ .cmd = .help };
    } else {
        fail("unknown command '{s}' (run 'zot help')", .{first});
    }

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const nextVal = struct {
            fn get(list: []const []const u8, idx: *usize, flag: []const u8) []const u8 {
                idx.* += 1;
                if (idx.* >= list.len) fail("{s} requires a value", .{flag});
                return list[idx.*];
            }
        }.get;

        if (std.mem.eql(u8, a, "--device")) {
            const v = nextVal(args, &i, "--device");
            cfg.device = sinkhorn.DeviceMode.parse(v) orelse fail("invalid --device '{s}' (expected auto|cuda|metal|cpu)", .{v});
        } else if (std.mem.eql(u8, a, "--eps") or std.mem.eql(u8, a, "--reg")) {
            const v = nextVal(args, &i, a);
            cfg.eps = std.fmt.parseFloat(f64, v) catch fail("invalid {s} '{s}'", .{ a, v });
        } else if (std.mem.eql(u8, a, "--alpha")) {
            const v = nextVal(args, &i, "--alpha");
            cfg.alpha = std.fmt.parseFloat(f64, v) catch fail("invalid --alpha '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--solver")) {
            const v = nextVal(args, &i, "--solver");
            cfg.solver = fgw.Solver.parse(v) orelse fail("invalid --solver '{s}' (expected pgd|ppa|cg)", .{v});
        } else if (std.mem.eql(u8, a, "--c1")) {
            cfg.c1_path = nextVal(args, &i, "--c1");
        } else if (std.mem.eql(u8, a, "--c2")) {
            cfg.c2_path = nextVal(args, &i, "--c2");
        } else if (std.mem.eql(u8, a, "--m")) {
            cfg.m_path = nextVal(args, &i, "--m");
        } else if (std.mem.eql(u8, a, "--p1")) {
            cfg.p1_path = nextVal(args, &i, "--p1");
        } else if (std.mem.eql(u8, a, "--p2")) {
            cfg.p2_path = nextVal(args, &i, "--p2");
        } else if (std.mem.eql(u8, a, "--pairs")) {
            cfg.pairs_path = nextVal(args, &i, "--pairs");
        } else if (std.mem.eql(u8, a, "--normalize-dist")) {
            cfg.normalize_dist = true;
        } else if (std.mem.eql(u8, a, "--normalize-feat")) {
            cfg.normalize_feat = true;
        } else if (std.mem.eql(u8, a, "--feat-metric")) {
            const v = nextVal(args, &i, "--feat-metric");
            cfg.feat_metric = fgw.FeatureMetric.parse(v) orelse fail("invalid --feat-metric '{s}' (expected sqeuclidean|euclidean)", .{v});
        } else if (std.mem.eql(u8, a, "--max-iter")) {
            const v = nextVal(args, &i, "--max-iter");
            cfg.max_iter = std.fmt.parseInt(usize, v, 10) catch fail("invalid --max-iter '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--inner-max-iter")) {
            const v = nextVal(args, &i, "--inner-max-iter");
            cfg.inner_max_iter = std.fmt.parseInt(usize, v, 10) catch fail("invalid --inner-max-iter '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--tol")) {
            const v = nextVal(args, &i, "--tol");
            cfg.tol = std.fmt.parseFloat(f64, v) catch fail("invalid --tol '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--check-every")) {
            const v = nextVal(args, &i, "--check-every");
            cfg.check_every = std.fmt.parseInt(usize, v, 10) catch fail("invalid --check-every '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--divergence")) {
            cfg.divergence = true;
        } else if (std.mem.eql(u8, a, "--a")) {
            cfg.a_path = nextVal(args, &i, "--a");
        } else if (std.mem.eql(u8, a, "--b")) {
            cfg.b_path = nextVal(args, &i, "--b");
        } else if (std.mem.eql(u8, a, "--c-aa")) {
            cfg.c_aa_path = nextVal(args, &i, "--c-aa");
        } else if (std.mem.eql(u8, a, "--c-bb")) {
            cfg.c_bb_path = nextVal(args, &i, "--c-bb");
        } else if (std.mem.eql(u8, a, "--top1")) {
            cfg.top1_path = nextVal(args, &i, "--top1");
        } else if (std.mem.eql(u8, a, "--top2")) {
            cfg.top2_path = nextVal(args, &i, "--top2");
        } else if (std.mem.eql(u8, a, "--chain")) {
            cfg.chain = nextVal(args, &i, "--chain");
        } else if (std.mem.eql(u8, a, "--metric")) {
            const v = nextVal(args, &i, "--metric");
            cfg.metric = ensemble.Metric.parse(v) orelse fail("invalid --metric '{s}' (expected rmsd|dmat|euclidean)", .{v});
        } else if (std.mem.eql(u8, a, "--mode")) {
            const v = nextVal(args, &i, "--mode");
            cfg.ens_mode = EnsembleMode.parse(v) orelse fail("invalid --mode '{s}' (expected sinkhorn|gw|both)", .{v});
        } else if (std.mem.eql(u8, a, "--stride")) {
            const v = nextVal(args, &i, "--stride");
            cfg.stride = std.fmt.parseInt(usize, v, 10) catch fail("invalid --stride '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--max-frames")) {
            const v = nextVal(args, &i, "--max-frames");
            cfg.max_frames = std.fmt.parseInt(usize, v, 10) catch fail("invalid --max-frames '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--emit-plan")) {
            cfg.emit_plan_path = nextVal(args, &i, "--emit-plan");
        } else if (std.mem.eql(u8, a, "--json")) {
            cfg.json = true;
        } else if (std.mem.eql(u8, a, "--out")) {
            cfg.out_path = nextVal(args, &i, "--out");
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            return .{ .cmd = .help };
        } else if (std.mem.eql(u8, a, "-V") or std.mem.eql(u8, a, "--version")) {
            return .{ .cmd = .version };
        } else if (std.mem.startsWith(u8, a, "-")) {
            fail("unknown flag '{s}'", .{a});
        } else if (cfg.input1 == null) {
            cfg.input1 = a;
        } else if (cfg.input2 == null) {
            cfg.input2 = a;
        } else if (cfg.input3 == null) {
            cfg.input3 = a;
        } else {
            fail("unexpected positional argument '{s}'", .{a});
        }
    }
    return cfg;
}

fn writeOutput(io: std.Io, path: ?[]const u8, data: []const u8) !void {
    if (path) |p| {
        const f = try std.Io.Dir.cwd().createFile(io, p, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, data);
    } else {
        var buf: [4096]u8 = undefined;
        var stdout = std.Io.File.stdout().writer(io, &buf);
        try stdout.interface.writeAll(data);
        try stdout.interface.flush();
    }
}

fn writePlanFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, plan: []const f64, rows: usize, cols: usize) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    if (std.mem.endsWith(u8, path, ".npy")) {
        try ensemble.writeMatrixNpy(&out.writer, plan, rows, cols);
    } else {
        try ensemble.writeMatrixCsv(&out.writer, plan, rows, cols);
    }
    try writeOutput(io, path, out.written());
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Timestamp.now(io, .awake).nanoseconds;
}

fn elapsedMs(start: i96, end: i96) f64 {
    return @as(f64, @floatFromInt(end - start)) / 1.0e6;
}

fn runSinkhorn(allocator: std.mem.Allocator, io: std.Io, cfg: CliConfig) !void {
    const cost_path = cfg.input1 orelse fail("sinkhorn requires a cost matrix path", .{});
    var cost_mat = ensemble.loadMatrix(allocator, io, cost_path) catch |err| {
        fail("loading cost matrix '{s}': {s}", .{ cost_path, @errorName(err) });
    };
    defer cost_mat.deinit();

    const a = if (cfg.a_path) |p|
        ensemble.loadVector(allocator, io, p) catch |err| fail("loading --a '{s}': {s}", .{ p, @errorName(err) })
    else
        try sinkhorn.uniformWeights(allocator, cost_mat.rows);
    defer allocator.free(a);

    const b = if (cfg.b_path) |p|
        ensemble.loadVector(allocator, io, p) catch |err| fail("loading --b '{s}': {s}", .{ p, @errorName(err) })
    else
        try sinkhorn.uniformWeights(allocator, cost_mat.cols);
    defer allocator.free(b);

    const max_iter = cfg.max_iter orelse 1000;

    var metal_ctx_opt: ?metal.OtContext = null;
    defer if (metal_ctx_opt) |*c| c.deinit();
    var cuda_ctx_opt: ?cuda.OtContext = null;
    defer if (cuda_ctx_opt) |*c| c.deinit();
    if (cfg.device == .metal) {
        var diag: metal.Diag = .{};
        metal_ctx_opt = metal.OtContext.init(&diag) catch |err| {
            fail("Metal initialization failed ({s}): {s}", .{ @errorName(err), diag.message() });
        };
    } else if (cfg.device == .cuda) {
        var diag: cuda.Diag = .{};
        cuda_ctx_opt = cuda.OtContext.init(&diag) catch |err| {
            fail("CUDA initialization failed ({s}): {s}", .{ @errorName(err), diag.message() });
        };
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    if (cfg.divergence) {
        var c_aa_owned: ?ensemble.Matrix = null;
        var c_bb_owned: ?ensemble.Matrix = null;
        defer if (c_aa_owned) |*m| m.deinit();
        defer if (c_bb_owned) |*m| m.deinit();

        const c_aa_slice: []const f64 = if (cfg.c_aa_path) |p| blk: {
            c_aa_owned = ensemble.loadMatrix(allocator, io, p) catch |err| fail("loading --c-aa '{s}': {s}", .{ p, @errorName(err) });
            break :blk c_aa_owned.?.data;
        } else if (cost_mat.rows == cost_mat.cols)
            cost_mat.data
        else
            fail("--divergence on rectangular cost matrix requires --c-aa and --c-bb", .{});

        const c_bb_slice: []const f64 = if (cfg.c_bb_path) |p| blk: {
            c_bb_owned = ensemble.loadMatrix(allocator, io, p) catch |err| fail("loading --c-bb '{s}': {s}", .{ p, @errorName(err) });
            break :blk c_bb_owned.?.data;
        } else if (cost_mat.rows == cost_mat.cols)
            cost_mat.data
        else
            fail("--divergence on rectangular cost matrix requires --c-aa and --c-bb", .{});

        const t0 = nowNs(io);
        const div = sinkhorn.divergence(allocator, a, b, cost_mat.data, c_aa_slice, c_bb_slice, .{
            .eps = cfg.eps,
            .max_iter = max_iter,
            .tol = cfg.tol,
            .check_every = cfg.check_every,
            .device = cfg.device,
            .metal_ctx = if (metal_ctx_opt) |*c| c else null,
            .cuda_ctx = if (cuda_ctx_opt) |*c| c else null,
        }) catch |err| fail("sinkhorn divergence failed: {s}", .{@errorName(err)});
        const ms = elapsedMs(t0, nowNs(io));

        if (cfg.json) {
            var jw = jsonl.JsonWriter.init(w);
            try jw.beginObject();
            try jw.fieldString("command", "sinkhorn_divergence");
            try jw.fieldString("device", div.device_used.name());
            try jw.fieldInt("n_rows", cost_mat.rows);
            try jw.fieldInt("n_cols", cost_mat.cols);
            try jw.fieldFloat("eps", cfg.eps);
            try jw.fieldFloat("divergence", div.divergence);
            try jw.fieldFloat("divergence_kl", div.divergence_kl);
            try jw.fieldFloat("ot_ab", div.ot_ab);
            try jw.fieldFloat("ot_aa", div.ot_aa);
            try jw.fieldFloat("ot_bb", div.ot_bb);
            try jw.fieldFloat("ot_kl_ab", div.ot_kl_ab);
            try jw.fieldFloat("ot_kl_aa", div.ot_kl_aa);
            try jw.fieldFloat("ot_kl_bb", div.ot_kl_bb);
            try jw.fieldInt("iter_ab", div.iter_ab);
            try jw.fieldInt("iter_aa", div.iter_aa);
            try jw.fieldInt("iter_bb", div.iter_bb);
            try jw.fieldBool("converged", div.converged);
            try jw.fieldFloat("elapsed_ms", ms);
            try jw.endObject();
            try w.writeByte('\n');
        } else {
            try w.print(
                "zot sinkhorn --divergence | {d}x{d} | device={s} | eps={d} | S_eps={d:.10} | S_eps_kl={d:.10} | converged={any} | time={d:.2} ms\n",
                .{ cost_mat.rows, cost_mat.cols, div.device_used.name(), cfg.eps, div.divergence, div.divergence_kl, div.converged, ms },
            );
        }
    } else {
        const t0 = nowNs(io);
        var res = sinkhorn.solve(allocator, a, b, cost_mat.data, .{
            .eps = cfg.eps,
            .max_iter = max_iter,
            .tol = cfg.tol,
            .check_every = cfg.check_every,
            .device = cfg.device,
            .return_plan = cfg.emit_plan_path != null,
            .metal_ctx = if (metal_ctx_opt) |*c| c else null,
            .cuda_ctx = if (cuda_ctx_opt) |*c| c else null,
        }) catch |err| fail("sinkhorn failed: {s}", .{@errorName(err)});
        defer res.deinit();
        const ms = elapsedMs(t0, nowNs(io));

        if (cfg.emit_plan_path) |pp| {
            try writePlanFile(allocator, io, pp, res.plan.?, res.n_rows, res.n_cols);
        }

        if (cfg.json) {
            var jw = jsonl.JsonWriter.init(w);
            try jw.beginObject();
            try jw.fieldString("command", "sinkhorn");
            try jw.fieldString("device", res.device_used.name());
            try jw.fieldInt("n_rows", res.n_rows);
            try jw.fieldInt("n_cols", res.n_cols);
            try jw.fieldFloat("eps", cfg.eps);
            try jw.fieldFloat("cost", res.cost);
            try jw.fieldFloat("reg_cost", res.reg_cost);
            try jw.fieldFloat("kl_cost", res.kl_cost);
            try jw.fieldFloat("dual_cost", res.dual_cost);
            try jw.fieldInt("iterations", res.iterations);
            try jw.fieldBool("converged", res.converged);
            try jw.fieldFloat("marginal_err", res.marginal_err);
            try jw.fieldFloat("elapsed_ms", ms);
            try jw.endObject();
            try w.writeByte('\n');
        } else {
            try w.print(
                "zot sinkhorn | {d}x{d} | device={s} | eps={d} | cost={d:.10} | kl_cost={d:.10} | iter={d} | err={e:.3} | converged={any} | time={d:.2} ms\n",
                .{ res.n_rows, res.n_cols, res.device_used.name(), cfg.eps, res.cost, res.kl_cost, res.iterations, res.marginal_err, res.converged, ms },
            );
        }
    }

    try writeOutput(io, cfg.out_path, out.written());
}

fn runGw(allocator: std.mem.Allocator, io: std.Io, cfg: CliConfig) !void {
    const p1 = cfg.input1 orelse fail("gw requires two square cost/distance matrix paths", .{});
    const p2 = cfg.input2 orelse fail("gw requires two square cost/distance matrix paths", .{});

    var c1 = ensemble.loadMatrix(allocator, io, p1) catch |err| fail("loading '{s}': {s}", .{ p1, @errorName(err) });
    defer c1.deinit();
    var c2 = ensemble.loadMatrix(allocator, io, p2) catch |err| fail("loading '{s}': {s}", .{ p2, @errorName(err) });
    defer c2.deinit();

    if (c1.rows != c1.cols) fail("matrix '{s}' is not square ({d}x{d})", .{ p1, c1.rows, c1.cols });
    if (c2.rows != c2.cols) fail("matrix '{s}' is not square ({d}x{d})", .{ p2, c2.rows, c2.cols });

    const p = if (cfg.a_path) |ap|
        ensemble.loadVector(allocator, io, ap) catch |err| fail("loading --a '{s}': {s}", .{ ap, @errorName(err) })
    else
        try sinkhorn.uniformWeights(allocator, c1.rows);
    defer allocator.free(p);

    const q = if (cfg.b_path) |bp|
        ensemble.loadVector(allocator, io, bp) catch |err| fail("loading --b '{s}': {s}", .{ bp, @errorName(err) })
    else
        try sinkhorn.uniformWeights(allocator, c2.rows);
    defer allocator.free(q);

    const max_iter = cfg.max_iter orelse 500;

    var metal_ctx_opt: ?metal.OtContext = null;
    defer if (metal_ctx_opt) |*c| c.deinit();
    var cuda_ctx_opt: ?cuda.OtContext = null;
    defer if (cuda_ctx_opt) |*c| c.deinit();
    if (cfg.device == .metal) {
        var diag: metal.Diag = .{};
        metal_ctx_opt = metal.OtContext.init(&diag) catch |err| {
            fail("Metal initialization failed ({s}): {s}", .{ @errorName(err), diag.message() });
        };
    } else if (cfg.device == .cuda) {
        var diag: cuda.Diag = .{};
        cuda_ctx_opt = cuda.OtContext.init(&diag) catch |err| {
            fail("CUDA initialization failed ({s}): {s}", .{ @errorName(err), diag.message() });
        };
    }

    const t0 = nowNs(io);
    var res = gw.solve(allocator, c1.data, c1.rows, c2.data, c2.rows, p, q, .{
        .eps = cfg.eps,
        .max_iter = max_iter,
        .tol = cfg.tol,
        .check_every = cfg.check_every,
        .device = cfg.device,
        .metal_ctx = if (metal_ctx_opt) |*c| c else null,
        .cuda_ctx = if (cuda_ctx_opt) |*c| c else null,
    }) catch |err| fail("gw failed: {s}", .{@errorName(err)});
    defer res.deinit();
    const ms = elapsedMs(t0, nowNs(io));

    if (cfg.emit_plan_path) |pp| {
        try writePlanFile(allocator, io, pp, res.plan, res.n, res.m);
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    if (cfg.json) {
        var jw = jsonl.JsonWriter.init(w);
        try jw.beginObject();
        try jw.fieldString("command", "gw");
        try jw.fieldString("device", res.device_used.name());
        try jw.fieldInt("n", res.n);
        try jw.fieldInt("m", res.m);
        try jw.fieldFloat("eps", cfg.eps);
        try jw.fieldFloat("gw_dist", res.gw_dist);
        try jw.fieldInt("iterations", res.iterations);
        try jw.fieldBool("converged", res.converged);
        try jw.fieldFloat("frob_err", res.frob_err);
        try jw.fieldFloat("elapsed_ms", ms);
        try jw.endObject();
        try w.writeByte('\n');
    } else {
        try w.print(
            "zot gw | {d}x{d} | device={s} | eps={d} | gw_dist={d:.10} | iter={d} | err={e:.3} | converged={any} | time={d:.2} ms\n",
            .{ res.n, res.m, res.device_used.name(), cfg.eps, res.gw_dist, res.iterations, res.frob_err, res.converged, ms },
        );
    }

    try writeOutput(io, cfg.out_path, out.written());
}

const CachedCloud = struct {
    cloud: fgw.PointCloud,
    dist: []f64,
    allocator: std.mem.Allocator,

    fn deinit(self: *CachedCloud) void {
        self.cloud.deinit();
        self.allocator.free(self.dist);
        self.* = undefined;
    }
};

fn getOrLoadCloud(
    cache: *std.StringHashMap(*CachedCloud),
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    normalize_dist: bool,
) !*const CachedCloud {
    if (cache.get(path)) |ptr| return ptr;
    var cloud = fgw.loadPointCloud(allocator, io, path) catch |err| {
        fail("loading point cloud '{s}': {s}", .{ path, @errorName(err) });
    };
    errdefer cloud.deinit();
    const dist = try fgw.buildDistanceMatrix(allocator, cloud.coords, cloud.n_points, normalize_dist);
    errdefer allocator.free(dist);
    const entry = try allocator.create(CachedCloud);
    errdefer allocator.destroy(entry);
    entry.* = .{ .cloud = cloud, .dist = dist, .allocator = allocator };
    const key = try allocator.dupe(u8, path);
    errdefer allocator.free(key);
    try cache.put(key, entry);
    return entry;
}

fn runFgwPairs(
    allocator: std.mem.Allocator,
    io: std.Io,
    cfg: CliConfig,
    mctx: ?*metal.OtContext,
    cctx: ?*cuda.OtContext,
) !void {
    const pairs_path = cfg.pairs_path.?;
    const raw = commons.io.file.readFileOnce(allocator, io, pairs_path) catch |err| {
        fail("reading --pairs '{s}': {s}", .{ pairs_path, @errorName(err) });
    };
    defer allocator.free(raw);

    const PairRow = struct {
        id: ?[]const u8 = null,
        pair_id: ?[]const u8 = null,
        label: ?i64 = null,
        p1: ?[]const u8 = null,
        p2: ?[]const u8 = null,
        c1: ?[]const u8 = null,
        c2: ?[]const u8 = null,
        m: ?[]const u8 = null,
        a: ?[]const u8 = null,
        b: ?[]const u8 = null,
        alpha: ?f64 = null,
        reg: ?f64 = null,
        eps: ?f64 = null,
    };

    var cloud_cache = std.StringHashMap(*CachedCloud).init(allocator);
    defer {
        var cit = cloud_cache.iterator();
        while (cit.next()) |entry| {
            allocator.free(entry.key_ptr.*);
            entry.value_ptr.*.deinit();
            allocator.destroy(entry.value_ptr.*);
        }
        cloud_cache.deinit();
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    const max_iter = cfg.max_iter orelse 500;
    var it = jsonl.LineIterator.init(raw);
    var pair_idx: usize = 0;

    while (try it.nextTyped(PairRow, allocator)) |parsed_const| {
        var parsed = parsed_const;
        defer parsed.deinit();
        const row = parsed.value;
        const alpha = row.alpha orelse cfg.alpha;
        const eps = row.reg orelse row.eps orelse cfg.eps;

        var owned_c1: ?ensemble.Matrix = null;
        defer if (owned_c1) |*m| m.deinit();
        var owned_c2: ?ensemble.Matrix = null;
        defer if (owned_c2) |*m| m.deinit();
        var owned_m_mat: ?ensemble.Matrix = null;
        defer if (owned_m_mat) |*m| m.deinit();
        var owned_m_slice: ?[]f64 = null;
        defer if (owned_m_slice) |s| allocator.free(s);
        var owned_p: ?[]f64 = null;
        defer if (owned_p) |s| allocator.free(s);
        var owned_q: ?[]f64 = null;
        defer if (owned_q) |s| allocator.free(s);

        var c1_slice: []const f64 = undefined;
        var c2_slice: []const f64 = undefined;
        var m_slice: []const f64 = undefined;
        var p_slice: []const f64 = undefined;
        var q_slice: []const f64 = undefined;
        var n_val: usize = 0;
        var m_val: usize = 0;

        if (row.p1 != null and row.p2 != null) {
            const pc1 = try getOrLoadCloud(&cloud_cache, allocator, io, row.p1.?, cfg.normalize_dist);
            const pc2 = try getOrLoadCloud(&cloud_cache, allocator, io, row.p2.?, cfg.normalize_dist);
            n_val = pc1.cloud.n_points;
            m_val = pc2.cloud.n_points;
            c1_slice = pc1.dist;
            c2_slice = pc2.dist;

            if (row.m) |mp| {
                owned_m_mat = ensemble.loadMatrix(allocator, io, mp) catch |err| fail("loading m '{s}': {s}", .{ mp, @errorName(err) });
                if (owned_m_mat.?.rows != n_val or owned_m_mat.?.cols != m_val) {
                    fail("pair #{d}: feature matrix '{s}' shape ({d}x{d}) does not match ({d}x{d})", .{ pair_idx, mp, owned_m_mat.?.rows, owned_m_mat.?.cols, n_val, m_val });
                }
                if (cfg.normalize_feat) scaleByMax(owned_m_mat.?.data);
                m_slice = owned_m_mat.?.data;
            } else {
                if (pc1.cloud.n_features != pc2.cloud.n_features) {
                    fail("pair #{d}: feature dim mismatch ({d} vs {d})", .{ pair_idx, pc1.cloud.n_features, pc2.cloud.n_features });
                }
                owned_m_slice = try fgw.buildFeatureCostMatrix(
                    allocator,
                    pc1.cloud.features,
                    n_val,
                    pc2.cloud.features,
                    m_val,
                    pc1.cloud.n_features,
                    cfg.feat_metric,
                    cfg.normalize_feat,
                );
                m_slice = owned_m_slice.?;
            }

            if (row.a) |ap| {
                owned_p = ensemble.loadVector(allocator, io, ap) catch |err| fail("loading a '{s}': {s}", .{ ap, @errorName(err) });
                p_slice = owned_p.?;
            } else if (pc1.cloud.weights) |ws| {
                p_slice = ws;
            } else {
                owned_p = try sinkhorn.uniformWeights(allocator, n_val);
                p_slice = owned_p.?;
            }

            if (row.b) |bp| {
                owned_q = ensemble.loadVector(allocator, io, bp) catch |err| fail("loading b '{s}': {s}", .{ bp, @errorName(err) });
                q_slice = owned_q.?;
            } else if (pc2.cloud.weights) |ws| {
                q_slice = ws;
            } else {
                owned_q = try sinkhorn.uniformWeights(allocator, m_val);
                q_slice = owned_q.?;
            }
        } else if (row.c1 != null and row.c2 != null and row.m != null) {
            owned_c1 = ensemble.loadMatrix(allocator, io, row.c1.?) catch |err| fail("loading c1 '{s}': {s}", .{ row.c1.?, @errorName(err) });
            owned_c2 = ensemble.loadMatrix(allocator, io, row.c2.?) catch |err| fail("loading c2 '{s}': {s}", .{ row.c2.?, @errorName(err) });
            owned_m_mat = ensemble.loadMatrix(allocator, io, row.m.?) catch |err| fail("loading m '{s}': {s}", .{ row.m.?, @errorName(err) });
            if (owned_c1.?.rows != owned_c1.?.cols) fail("pair #{d}: c1 is not square", .{pair_idx});
            if (owned_c2.?.rows != owned_c2.?.cols) fail("pair #{d}: c2 is not square", .{pair_idx});
            if (cfg.normalize_dist) {
                scaleByMax(owned_c1.?.data);
                scaleByMax(owned_c2.?.data);
            }
            if (cfg.normalize_feat) scaleByMax(owned_m_mat.?.data);
            n_val = owned_c1.?.rows;
            m_val = owned_c2.?.rows;
            c1_slice = owned_c1.?.data;
            c2_slice = owned_c2.?.data;
            m_slice = owned_m_mat.?.data;
            owned_p = if (row.a) |ap|
                ensemble.loadVector(allocator, io, ap) catch |err| fail("loading a '{s}': {s}", .{ ap, @errorName(err) })
            else
                try sinkhorn.uniformWeights(allocator, n_val);
            owned_q = if (row.b) |bp|
                ensemble.loadVector(allocator, io, bp) catch |err| fail("loading b '{s}': {s}", .{ bp, @errorName(err) })
            else
                try sinkhorn.uniformWeights(allocator, m_val);
            p_slice = owned_p.?;
            q_slice = owned_q.?;
        } else {
            fail("pair #{d} in '{s}' must specify either (p1, p2) or (c1, c2, m)", .{ pair_idx, pairs_path });
        }

        const t0 = nowNs(io);
        var res = fgw.solve(allocator, c1_slice, n_val, c2_slice, m_val, m_slice, p_slice, q_slice, .{
            .alpha = alpha,
            .eps = eps,
            .solver = cfg.solver,
            .max_iter = max_iter,
            .inner_max_iter = cfg.inner_max_iter,
            .tol = cfg.tol,
            .check_every = cfg.check_every,
            .device = cfg.device,
            .metal_ctx = mctx,
            .cuda_ctx = cctx,
        }) catch |err| fail("fgw failed on pair #{d}: {s}", .{ pair_idx, @errorName(err) });
        defer res.deinit();
        const ms = elapsedMs(t0, nowNs(io));

        const row_id = row.id orelse row.pair_id;
        if (cfg.json) {
            var jw = jsonl.JsonWriter.init(w);
            try jw.beginObject();
            if (row_id) |id| {
                try jw.fieldString("id", id);
            } else {
                try jw.fieldInt("index", pair_idx);
            }
            if (row.label) |lbl| try jw.fieldInt("label", lbl);
            try jw.fieldString("solver", cfg.solver.name());
            try jw.fieldString("device", res.device_used.name());
            try jw.fieldInt("n", res.n);
            try jw.fieldInt("m", res.m);
            try jw.fieldFloat("alpha", res.alpha);
            try jw.fieldFloat("reg", eps);
            try jw.fieldFloat("fgw_dist", res.fgw_dist);
            try jw.fieldFloat("lin_loss", res.lin_loss);
            try jw.fieldFloat("quad_loss", res.quad_loss);
            try jw.fieldFloat("ot_cost", res.ot_cost);
            try jw.fieldFloat("gw_cost", res.gw_cost);
            try jw.fieldInt("iterations", res.iterations);
            try jw.fieldBool("converged", res.converged);
            try jw.fieldFloat("frob_err", res.frob_err);
            try jw.fieldFloat("elapsed_ms", ms);
            try jw.endObject();
            try w.writeByte('\n');
        } else {
            const label_str = row_id orelse "";
            try w.print(
                "pair={d} id={s} | {d}x{d} | device={s} | alpha={d} | reg={d} | fgw_dist={d:.10} | lin={d:.10} | quad={d:.10} | iter={d} | time={d:.2} ms\n",
                .{ pair_idx, label_str, res.n, res.m, res.device_used.name(), res.alpha, eps, res.fgw_dist, res.lin_loss, res.quad_loss, res.iterations, ms },
            );
        }
        pair_idx += 1;
    }

    try writeOutput(io, cfg.out_path, out.written());
}

fn scaleByMax(data: []f64) void {
    var max_v: f64 = 0.0;
    for (data) |v| {
        if (v > max_v) max_v = v;
    }
    if (max_v > 0.0) {
        const inv = 1.0 / max_v;
        for (data) |*v| v.* *= inv;
    }
}

fn runFgw(allocator: std.mem.Allocator, io: std.Io, cfg: CliConfig) !void {
    var metal_ctx_opt: ?metal.OtContext = null;
    defer if (metal_ctx_opt) |*c| c.deinit();
    var cuda_ctx_opt: ?cuda.OtContext = null;
    defer if (cuda_ctx_opt) |*c| c.deinit();

    // Initialize GPU context upfront when explicitly requested, or in batch mode under --device auto.
    const init_metal = (cfg.device == .metal) or (cfg.device == .auto and cfg.pairs_path != null and comptime metal.enabled);
    const init_cuda = (cfg.device == .cuda) or (!init_metal and cfg.device == .auto and cfg.pairs_path != null and comptime cuda.enabled);

    if (init_metal) {
        var diag: metal.Diag = .{};
        metal_ctx_opt = metal.OtContext.init(&diag) catch |err| blk: {
            if (cfg.device == .metal) fail("Metal initialization failed ({s}): {s}", .{ @errorName(err), diag.message() });
            break :blk null;
        };
    } else if (init_cuda) {
        var diag: cuda.Diag = .{};
        cuda_ctx_opt = cuda.OtContext.init(&diag) catch |err| blk: {
            if (cfg.device == .cuda) fail("CUDA initialization failed ({s}): {s}", .{ @errorName(err), diag.message() });
            break :blk null;
        };
    }

    const mctx = if (metal_ctx_opt) |*c| c else null;
    const cctx = if (cuda_ctx_opt) |*c| c else null;

    if (cfg.pairs_path != null) {
        return runFgwPairs(allocator, io, cfg, mctx, cctx);
    }

    var owned_c1: ?ensemble.Matrix = null;
    defer if (owned_c1) |*m| m.deinit();
    var owned_c2: ?ensemble.Matrix = null;
    defer if (owned_c2) |*m| m.deinit();
    var owned_m_mat: ?ensemble.Matrix = null;
    defer if (owned_m_mat) |*m| m.deinit();
    var owned_c1_slice: ?[]f64 = null;
    defer if (owned_c1_slice) |s| allocator.free(s);
    var owned_c2_slice: ?[]f64 = null;
    defer if (owned_c2_slice) |s| allocator.free(s);
    var owned_m_slice: ?[]f64 = null;
    defer if (owned_m_slice) |s| allocator.free(s);
    var owned_pc1: ?fgw.PointCloud = null;
    defer if (owned_pc1) |*pc| pc.deinit();
    var owned_pc2: ?fgw.PointCloud = null;
    defer if (owned_pc2) |*pc| pc.deinit();

    var c1_slice: []const f64 = undefined;
    var c2_slice: []const f64 = undefined;
    var m_slice: []const f64 = undefined;
    var n_val: usize = 0;
    var m_val: usize = 0;

    if (cfg.p1_path != null or cfg.p2_path != null) {
        const p1_path = cfg.p1_path orelse fail("fgw point-cloud mode requires both --p1 and --p2", .{});
        const p2_path = cfg.p2_path orelse fail("fgw point-cloud mode requires both --p1 and --p2", .{});
        owned_pc1 = fgw.loadPointCloud(allocator, io, p1_path) catch |err| fail("loading --p1 '{s}': {s}", .{ p1_path, @errorName(err) });
        owned_pc2 = fgw.loadPointCloud(allocator, io, p2_path) catch |err| fail("loading --p2 '{s}': {s}", .{ p2_path, @errorName(err) });

        n_val = owned_pc1.?.n_points;
        m_val = owned_pc2.?.n_points;
        owned_c1_slice = try fgw.buildDistanceMatrix(allocator, owned_pc1.?.coords, n_val, cfg.normalize_dist);
        owned_c2_slice = try fgw.buildDistanceMatrix(allocator, owned_pc2.?.coords, m_val, cfg.normalize_dist);
        c1_slice = owned_c1_slice.?;
        c2_slice = owned_c2_slice.?;

        if (cfg.m_path) |mp| {
            owned_m_mat = ensemble.loadMatrix(allocator, io, mp) catch |err| fail("loading --m '{s}': {s}", .{ mp, @errorName(err) });
            if (cfg.normalize_feat) scaleByMax(owned_m_mat.?.data);
            m_slice = owned_m_mat.?.data;
        } else {
            if (owned_pc1.?.n_features != owned_pc2.?.n_features) {
                fail("point-cloud feature dimension mismatch ({d} vs {d})", .{ owned_pc1.?.n_features, owned_pc2.?.n_features });
            }
            owned_m_slice = try fgw.buildFeatureCostMatrix(
                allocator,
                owned_pc1.?.features,
                n_val,
                owned_pc2.?.features,
                m_val,
                owned_pc1.?.n_features,
                cfg.feat_metric,
                cfg.normalize_feat,
            );
            m_slice = owned_m_slice.?;
        }
    } else {
        const c1_p = cfg.c1_path orelse cfg.input1 orelse fail("fgw requires --c1/--c2/--m, --p1/--p2, or --pairs", .{});
        const c2_p = cfg.c2_path orelse cfg.input2 orelse fail("fgw requires --c1/--c2/--m (or positional c1 c2 m)", .{});
        const m_p = cfg.m_path orelse cfg.input3 orelse fail("fgw requires --m (or positional c1 c2 m)", .{});

        owned_c1 = ensemble.loadMatrix(allocator, io, c1_p) catch |err| fail("loading c1 '{s}': {s}", .{ c1_p, @errorName(err) });
        owned_c2 = ensemble.loadMatrix(allocator, io, c2_p) catch |err| fail("loading c2 '{s}': {s}", .{ c2_p, @errorName(err) });
        owned_m_mat = ensemble.loadMatrix(allocator, io, m_p) catch |err| fail("loading m '{s}': {s}", .{ m_p, @errorName(err) });

        if (owned_c1.?.rows != owned_c1.?.cols) fail("matrix '{s}' is not square ({d}x{d})", .{ c1_p, owned_c1.?.rows, owned_c1.?.cols });
        if (owned_c2.?.rows != owned_c2.?.cols) fail("matrix '{s}' is not square ({d}x{d})", .{ c2_p, owned_c2.?.rows, owned_c2.?.cols });
        if (owned_m_mat.?.rows != owned_c1.?.rows or owned_m_mat.?.cols != owned_c2.?.rows) {
            fail("feature matrix '{s}' shape ({d}x{d}) does not match ({d}x{d})", .{ m_p, owned_m_mat.?.rows, owned_m_mat.?.cols, owned_c1.?.rows, owned_c2.?.rows });
        }
        if (cfg.normalize_dist) {
            scaleByMax(owned_c1.?.data);
            scaleByMax(owned_c2.?.data);
        }
        if (cfg.normalize_feat) scaleByMax(owned_m_mat.?.data);

        n_val = owned_c1.?.rows;
        m_val = owned_c2.?.rows;
        c1_slice = owned_c1.?.data;
        c2_slice = owned_c2.?.data;
        m_slice = owned_m_mat.?.data;
    }

    var owned_p: ?[]f64 = null;
    defer if (owned_p) |s| allocator.free(s);
    const p_slice: []const f64 = if (cfg.a_path) |ap| blk: {
        owned_p = ensemble.loadVector(allocator, io, ap) catch |err| fail("loading --a '{s}': {s}", .{ ap, @errorName(err) });
        break :blk owned_p.?;
    } else if (owned_pc1 != null and owned_pc1.?.weights != null)
        owned_pc1.?.weights.?
    else blk: {
        owned_p = try sinkhorn.uniformWeights(allocator, n_val);
        break :blk owned_p.?;
    };

    var owned_q: ?[]f64 = null;
    defer if (owned_q) |s| allocator.free(s);
    const q_slice: []const f64 = if (cfg.b_path) |bp| blk: {
        owned_q = ensemble.loadVector(allocator, io, bp) catch |err| fail("loading --b '{s}': {s}", .{ bp, @errorName(err) });
        break :blk owned_q.?;
    } else if (owned_pc2 != null and owned_pc2.?.weights != null)
        owned_pc2.?.weights.?
    else blk: {
        owned_q = try sinkhorn.uniformWeights(allocator, m_val);
        break :blk owned_q.?;
    };

    const max_iter = cfg.max_iter orelse 500;
    const t0 = nowNs(io);
    var res = fgw.solve(allocator, c1_slice, n_val, c2_slice, m_val, m_slice, p_slice, q_slice, .{
        .alpha = cfg.alpha,
        .eps = cfg.eps,
        .solver = cfg.solver,
        .max_iter = max_iter,
        .inner_max_iter = cfg.inner_max_iter,
        .tol = cfg.tol,
        .check_every = cfg.check_every,
        .device = cfg.device,
        .metal_ctx = mctx,
        .cuda_ctx = cctx,
    }) catch |err| fail("fgw failed: {s}", .{@errorName(err)});
    defer res.deinit();
    const ms = elapsedMs(t0, nowNs(io));

    if (cfg.emit_plan_path) |pp| {
        try writePlanFile(allocator, io, pp, res.plan, res.n, res.m);
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    if (cfg.json) {
        var jw = jsonl.JsonWriter.init(w);
        try jw.beginObject();
        try jw.fieldString("command", "fgw");
        try jw.fieldString("solver", cfg.solver.name());
        try jw.fieldString("device", res.device_used.name());
        try jw.fieldInt("n", res.n);
        try jw.fieldInt("m", res.m);
        try jw.fieldFloat("alpha", res.alpha);
        try jw.fieldFloat("reg", cfg.eps);
        try jw.fieldFloat("fgw_dist", res.fgw_dist);
        try jw.fieldFloat("lin_loss", res.lin_loss);
        try jw.fieldFloat("quad_loss", res.quad_loss);
        try jw.fieldFloat("ot_cost", res.ot_cost);
        try jw.fieldFloat("gw_cost", res.gw_cost);
        try jw.fieldInt("iterations", res.iterations);
        try jw.fieldBool("converged", res.converged);
        try jw.fieldFloat("frob_err", res.frob_err);
        try jw.fieldFloat("elapsed_ms", ms);
        try jw.endObject();
        try w.writeByte('\n');
    } else {
        try w.print(
            "zot fgw | {d}x{d} | solver={s} | device={s} | alpha={d} | reg={d} | fgw_dist={d:.10} | lin={d:.10} | quad={d:.10} | iter={d} | err={e:.3} | converged={any} | time={d:.2} ms\n",
            .{ res.n, res.m, cfg.solver.name(), res.device_used.name(), res.alpha, cfg.eps, res.fgw_dist, res.lin_loss, res.quad_loss, res.iterations, res.frob_err, res.converged, ms },
        );
    }

    try writeOutput(io, cfg.out_path, out.written());
}

fn runEnsemble(allocator: std.mem.Allocator, io: std.Io, cfg: CliConfig) !void {
    const p1 = cfg.input1 orelse fail("ensemble requires two ensemble file paths", .{});
    const p2 = cfg.input2 orelse fail("ensemble requires two ensemble file paths", .{});

    var e1 = ensemble.loadEnsemble(allocator, io, p1, .{
        .chain = cfg.chain,
        .topology_path = cfg.top1_path,
        .stride = cfg.stride,
        .max_frames = cfg.max_frames,
    }) catch |err| fail("loading ensemble '{s}': {s}", .{ p1, @errorName(err) });
    defer e1.deinit();

    var e2 = ensemble.loadEnsemble(allocator, io, p2, .{
        .chain = cfg.chain,
        .topology_path = cfg.top2_path,
        .stride = cfg.stride,
        .max_frames = cfg.max_frames,
    }) catch |err| fail("loading ensemble '{s}': {s}", .{ p2, @errorName(err) });
    defer e2.deinit();

    const a = if (cfg.a_path) |ap|
        ensemble.loadVector(allocator, io, ap) catch |err| fail("loading --a '{s}': {s}", .{ ap, @errorName(err) })
    else
        try sinkhorn.uniformWeights(allocator, e1.n_frames);
    defer allocator.free(a);

    const b = if (cfg.b_path) |bp|
        ensemble.loadVector(allocator, io, bp) catch |err| fail("loading --b '{s}': {s}", .{ bp, @errorName(err) })
    else
        try sinkhorn.uniformWeights(allocator, e2.n_frames);
    defer allocator.free(b);

    var metal_ctx_opt: ?metal.OtContext = null;
    defer if (metal_ctx_opt) |*c| c.deinit();
    var cuda_ctx_opt: ?cuda.OtContext = null;
    defer if (cuda_ctx_opt) |*c| c.deinit();
    if (cfg.device == .metal) {
        var diag: metal.Diag = .{};
        metal_ctx_opt = metal.OtContext.init(&diag) catch |err| {
            fail("Metal initialization failed ({s}): {s}", .{ @errorName(err), diag.message() });
        };
    } else if (cfg.device == .cuda) {
        var diag: cuda.Diag = .{};
        cuda_ctx_opt = cuda.OtContext.init(&diag) catch |err| {
            fail("CUDA initialization failed ({s}): {s}", .{ @errorName(err), diag.message() });
        };
    }
    const mctx = if (metal_ctx_opt) |*c| c else null;
    const cctx = if (cuda_ctx_opt) |*c| c else null;

    const do_sinkhorn = (cfg.ens_mode == .sinkhorn or cfg.ens_mode == .both);
    const do_gw = (cfg.ens_mode == .gw or cfg.ens_mode == .both);

    const t0 = nowNs(io);
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    var sink_cost: ?f64 = null;
    var sink_div: ?f64 = null;
    var sink_div_kl: ?f64 = null;
    var gw_dist: ?f64 = null;
    var dev_used: sinkhorn.DeviceUsed = .cpu;

    if (do_sinkhorn) {
        var c_ab = ensemble.pairwiseCostWithCuda(allocator, &e1, &e2, cfg.metric, mctx, cctx) catch |err| {
            fail("computing cross-ensemble cost ({s}): {s} (hint: use --mode gw if atom counts differ)", .{ cfg.metric.name(), @errorName(err) });
        };
        defer c_ab.deinit();

        if (cfg.divergence) {
            var c_aa = try ensemble.pairwiseCostWithCuda(allocator, &e1, &e1, cfg.metric, mctx, cctx);
            defer c_aa.deinit();
            var c_bb = try ensemble.pairwiseCostWithCuda(allocator, &e2, &e2, cfg.metric, mctx, cctx);
            defer c_bb.deinit();

            const div = try sinkhorn.divergence(allocator, a, b, c_ab.data, c_aa.data, c_bb.data, .{
                .eps = cfg.eps,
                .max_iter = cfg.max_iter orelse 1000,
                .tol = cfg.tol,
                .check_every = cfg.check_every,
                .device = cfg.device,
                .metal_ctx = mctx,
                .cuda_ctx = cctx,
            });
            sink_cost = div.ot_ab;
            sink_div = div.divergence;
            sink_div_kl = div.divergence_kl;
            dev_used = div.device_used;
        } else {
            var sres = try sinkhorn.solve(allocator, a, b, c_ab.data, .{
                .eps = cfg.eps,
                .max_iter = cfg.max_iter orelse 1000,
                .tol = cfg.tol,
                .check_every = cfg.check_every,
                .device = cfg.device,
                .return_plan = cfg.emit_plan_path != null and !do_gw,
                .metal_ctx = mctx,
                .cuda_ctx = cctx,
            });
            defer sres.deinit();
            sink_cost = sres.cost;
            dev_used = sres.device_used;
            if (cfg.emit_plan_path) |pp| {
                if (!do_gw) try writePlanFile(allocator, io, pp, sres.plan.?, sres.n_rows, sres.n_cols);
            }
        }
    }

    if (do_gw) {
        var c1 = try ensemble.pairwiseCostWithCuda(allocator, &e1, &e1, cfg.metric, mctx, cctx);
        defer c1.deinit();
        var c2 = try ensemble.pairwiseCostWithCuda(allocator, &e2, &e2, cfg.metric, mctx, cctx);
        defer c2.deinit();

        var gres = try gw.solve(allocator, c1.data, c1.rows, c2.data, c2.rows, a, b, .{
            .eps = cfg.eps,
            .max_iter = cfg.max_iter orelse 500,
            .tol = cfg.tol,
            .check_every = cfg.check_every,
            .device = cfg.device,
            .metal_ctx = mctx,
            .cuda_ctx = cctx,
        });
        defer gres.deinit();
        gw_dist = gres.gw_dist;
        dev_used = gres.device_used;
        if (cfg.emit_plan_path) |pp| {
            try writePlanFile(allocator, io, pp, gres.plan, gres.n, gres.m);
        }
    }

    const ms = elapsedMs(t0, nowNs(io));

    if (cfg.json) {
        var jw = jsonl.JsonWriter.init(w);
        try jw.beginObject();
        try jw.fieldString("command", "ensemble");
        try jw.fieldString("metric", cfg.metric.name());
        try jw.fieldString("device", dev_used.name());
        try jw.fieldInt("frames_1", e1.n_frames);
        try jw.fieldInt("atoms_1", e1.n_atoms);
        try jw.fieldInt("frames_2", e2.n_frames);
        try jw.fieldInt("atoms_2", e2.n_atoms);
        try jw.fieldFloat("eps", cfg.eps);
        if (sink_cost) |sc| try jw.fieldFloat("sinkhorn_cost", sc);
        if (sink_div) |sd| try jw.fieldFloat("sinkhorn_divergence", sd);
        if (sink_div_kl) |sdk| try jw.fieldFloat("sinkhorn_divergence_kl", sdk);
        if (gw_dist) |gd| try jw.fieldFloat("gw_dist", gd);
        try jw.fieldFloat("elapsed_ms", ms);
        try jw.endObject();
        try w.writeByte('\n');
    } else {
        try w.print(
            "zot ensemble | ({d}x{d} vs {d}x{d}) | metric={s} | device={s} | eps={d}",
            .{ e1.n_frames, e1.n_atoms, e2.n_frames, e2.n_atoms, cfg.metric.name(), dev_used.name(), cfg.eps },
        );
        if (sink_cost) |sc| try w.print(" | ot={d:.8}", .{sc});
        if (sink_div) |sd| try w.print(" | S_eps={d:.8}", .{sd});
        if (sink_div_kl) |sdk| try w.print(" | S_eps_kl={d:.8}", .{sdk});
        if (gw_dist) |gd| try w.print(" | gw_dist={d:.8}", .{gd});
        try w.print(" | time={d:.2} ms\n", .{ms});
    }

    try writeOutput(io, cfg.out_path, out.written());
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;

    const args = try init.minimal.args.toSlice(arena);
    const cfg = parseArgs(args);

    switch (cfg.cmd) {
        .help => {
            var buf: [4096]u8 = undefined;
            var stdout = std.Io.File.stdout().writer(io, &buf);
            try stdout.interface.print(usage_text, .{build_options.version});
            try stdout.interface.flush();
        },
        .version => {
            var buf: [64]u8 = undefined;
            var stdout = std.Io.File.stdout().writer(io, &buf);
            try stdout.interface.print("zot {s}\n", .{build_options.version});
            try stdout.interface.flush();
        },
        .sinkhorn => try runSinkhorn(gpa, io, cfg),
        .gw => try runGw(gpa, io, cfg),
        .fgw => try runFgw(gpa, io, cfg),
        .ensemble => try runEnsemble(gpa, io, cfg),
    }
}

test "parseArgs parses sinkhorn, gw, and ensemble commands" {
    const a1 = [_][]const u8{ "zot", "sinkhorn", "cost.npy", "--eps", "0.05", "--device", "metal", "--divergence", "--json" };
    const c1 = parseArgs(&a1);
    try std.testing.expectEqual(Command.sinkhorn, c1.cmd);
    try std.testing.expectEqualStrings("cost.npy", c1.input1.?);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), c1.eps, 1e-12);
    try std.testing.expectEqual(sinkhorn.DeviceMode.metal, c1.device);
    try std.testing.expect(c1.divergence);
    try std.testing.expect(c1.json);

    const a2 = [_][]const u8{ "zot", "gw", "c1.csv", "c2.csv", "--max-iter", "200", "--tol", "1e-6" };
    const c2 = parseArgs(&a2);
    try std.testing.expectEqual(Command.gw, c2.cmd);
    try std.testing.expectEqualStrings("c1.csv", c2.input1.?);
    try std.testing.expectEqualStrings("c2.csv", c2.input2.?);
    try std.testing.expectEqual(@as(?usize, 200), c2.max_iter);
    try std.testing.expectApproxEqAbs(@as(f64, 1e-6), c2.tol, 1e-12);

    const a3 = [_][]const u8{ "zot", "ensemble", "e1.xtc", "e2.xtc", "--top1", "t1.pdb", "--top2", "t2.pdb", "--metric", "dmat", "--mode", "both" };
    const c3 = parseArgs(&a3);
    try std.testing.expectEqual(Command.ensemble, c3.cmd);
    try std.testing.expectEqual(ensemble.Metric.dmat, c3.metric);
    try std.testing.expectEqual(EnsembleMode.both, c3.ens_mode);

    const a4 = [_][]const u8{ "zot", "fgw", "--p1", "a.csv", "--p2", "b.csv", "--alpha", "0.35", "--reg", "0.05", "--solver", "ppa", "--normalize-dist", "--feat-metric", "euclidean", "--device", "metal", "--json" };
    const c4 = parseArgs(&a4);
    try std.testing.expectEqual(Command.fgw, c4.cmd);
    try std.testing.expectEqualStrings("a.csv", c4.p1_path.?);
    try std.testing.expectEqualStrings("b.csv", c4.p2_path.?);
    try std.testing.expectApproxEqAbs(@as(f64, 0.35), c4.alpha, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), c4.eps, 1e-12);
    try std.testing.expectEqual(fgw.Solver.ppa, c4.solver);
    try std.testing.expect(c4.normalize_dist);
    try std.testing.expectEqual(fgw.FeatureMetric.euclidean, c4.feat_metric);
    try std.testing.expectEqual(sinkhorn.DeviceMode.metal, c4.device);
    try std.testing.expect(c4.json);
}

test "runFgwPairs: cloud_cache survives >= 64 unique clouds (rehashes) and matches single-pair FGW" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const tmp_root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer alloc.free(tmp_root);

    // Create 72 unique point-cloud CSV files with varying sizes (4..6 points) and distinct
    // coordinates/features so multiple StringHashMap rehashes occur mid-pair during --pairs.
    const n_clouds: usize = 72;
    const cloud_paths = try alloc.alloc([]u8, n_clouds);
    defer {
        for (cloud_paths) |p| alloc.free(p);
        alloc.free(cloud_paths);
    }

    for (0..n_clouds) |ci| {
        const rel_name = try std.fmt.allocPrint(alloc, "cloud_{d:0>3}.csv", .{ci});
        defer alloc.free(rel_name);
        cloud_paths[ci] = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ tmp_root, rel_name });

        var csv_buf: std.Io.Writer.Allocating = .init(alloc);
        defer csv_buf.deinit();
        const w = &csv_buf.writer;
        try w.writeAll("x,y,z,f0,f1\n");
        const n_pts: usize = 4 + (ci % 3);
        const cf: f64 = @floatFromInt(ci);
        for (0..n_pts) |pi| {
            const pf: f64 = @floatFromInt(pi);
            const x = 0.5 * pf + 0.13 * @sin(cf + pf);
            const y = 0.7 * @cos(0.3 * cf + pf);
            const z = 0.4 * pf * pf + 0.05 * cf;
            const f0 = 1.0 + 0.2 * pf + 0.07 * cf;
            const f1 = -0.5 + 0.3 * @sin(cf * 0.5 + pf);
            try w.print("{d:.6},{d:.6},{d:.6},{d:.6},{d:.6}\n", .{ x, y, z, f0, f1 });
        }
        try tmp.dir.writeFile(io, .{ .sub_path = rel_name, .data = csv_buf.written() });
    }

    // Write an explicit feature cost matrix (4x5) for cloud_0 (4 pts) vs cloud_1 (5 pts)
    // to also verify --normalize-feat applies when explicit `m` is given with `p1`/`p2`.
    const explicit_m_path = try std.fmt.allocPrint(alloc, "{s}/explicit_m.csv", .{tmp_root});
    defer alloc.free(explicit_m_path);
    {
        var m_buf: std.Io.Writer.Allocating = .init(alloc);
        defer m_buf.deinit();
        const mw = &m_buf.writer;
        for (0..4) |r| {
            for (0..5) |c| {
                if (c > 0) try mw.writeByte(',');
                const val = 10.0 + @as(f64, @floatFromInt(r * 5 + c));
                try mw.print("{d:.6}", .{val});
            }
            try mw.writeByte('\n');
        }
        try tmp.dir.writeFile(io, .{ .sub_path = "explicit_m.csv", .data = m_buf.written() });
    }

    const PairSpec = struct {
        id: []const u8,
        p1: []const u8,
        p2: []const u8,
        m: ?[]const u8 = null,
    };

    var specs: std.ArrayList(PairSpec) = .empty;
    defer {
        for (specs.items) |sp| alloc.free(sp.id);
        specs.deinit(alloc);
    }

    // 36 disjoint pairs touching all 72 unique clouds (forces rehashes across 8/16/32/64 buckets).
    for (0..n_clouds / 2) |pi| {
        try specs.append(alloc, .{
            .id = try std.fmt.allocPrint(alloc, "disjoint_{d:0>2}", .{pi}),
            .p1 = cloud_paths[2 * pi],
            .p2 = cloud_paths[2 * pi + 1],
        });
    }
    // Repeat pairs hitting already-cached clouds across opposite ends of the table.
    try specs.append(alloc, .{
        .id = try alloc.dupe(u8, "cached_cross_0_71"),
        .p1 = cloud_paths[0],
        .p2 = cloud_paths[71],
    });
    try specs.append(alloc, .{
        .id = try alloc.dupe(u8, "cached_cross_15_48"),
        .p1 = cloud_paths[15],
        .p2 = cloud_paths[48],
    });
    // Point-cloud pair with explicit feature matrix `m` and `--normalize-feat`.
    try specs.append(alloc, .{
        .id = try alloc.dupe(u8, "explicit_m_norm"),
        .p1 = cloud_paths[0],
        .p2 = cloud_paths[1],
        .m = explicit_m_path,
    });

    const pairs_path = try std.fmt.allocPrint(alloc, "{s}/pairs.jsonl", .{tmp_root});
    defer alloc.free(pairs_path);
    const batch_out_path = try std.fmt.allocPrint(alloc, "{s}/batch_out.jsonl", .{tmp_root});
    defer alloc.free(batch_out_path);
    const single_out_path = try std.fmt.allocPrint(alloc, "{s}/single_out.json", .{tmp_root});
    defer alloc.free(single_out_path);

    {
        var manifest: std.Io.Writer.Allocating = .init(alloc);
        defer manifest.deinit();
        var jw = jsonl.JsonWriter.init(&manifest.writer);
        for (specs.items) |sp| {
            try jw.beginObject();
            try jw.fieldString("id", sp.id);
            try jw.fieldString("p1", sp.p1);
            try jw.fieldString("p2", sp.p2);
            if (sp.m) |mp| try jw.fieldString("m", mp);
            try jw.endObject();
            try manifest.writer.writeByte('\n');
        }
        try tmp.dir.writeFile(io, .{ .sub_path = "pairs.jsonl", .data = manifest.written() });
    }

    const batch_cfg: CliConfig = .{
        .cmd = .fgw,
        .device = .cpu,
        .alpha = 0.4,
        .eps = 0.08,
        .solver = .pgd,
        .pairs_path = pairs_path,
        .normalize_dist = true,
        .normalize_feat = true,
        .max_iter = 200,
        .tol = 1e-10,
        .json = true,
        .out_path = batch_out_path,
    };
    try runFgwPairs(alloc, io, batch_cfg, null, null);

    const batch_raw = try commons.io.file.readFileOnce(alloc, io, batch_out_path);
    defer alloc.free(batch_raw);

    const FgwOutRow = struct {
        id: ?[]const u8 = null,
        n: usize,
        m: usize,
        fgw_dist: f64,
        lin_loss: f64,
        quad_loss: f64,
    };

    var it = jsonl.LineIterator.init(batch_raw);
    var row_idx: usize = 0;
    while (try it.nextTyped(FgwOutRow, alloc)) |parsed_const| {
        var parsed = parsed_const;
        defer parsed.deinit();
        const batch_row = parsed.value;
        const sp = specs.items[row_idx];
        try std.testing.expectEqualStrings(sp.id, batch_row.id.?);

        // Compare directly against single-pair `runFgw` for every pair.
        const single_cfg: CliConfig = .{
            .cmd = .fgw,
            .device = .cpu,
            .alpha = 0.4,
            .eps = 0.08,
            .solver = .pgd,
            .p1_path = sp.p1,
            .p2_path = sp.p2,
            .m_path = sp.m,
            .normalize_dist = true,
            .normalize_feat = true,
            .max_iter = 200,
            .tol = 1e-10,
            .json = true,
            .out_path = single_out_path,
        };
        try runFgw(alloc, io, single_cfg);

        const single_raw = try commons.io.file.readFileOnce(alloc, io, single_out_path);
        defer alloc.free(single_raw);
        var s_it = jsonl.LineIterator.init(single_raw);
        var s_parsed = (try s_it.nextTyped(FgwOutRow, alloc)).?;
        defer s_parsed.deinit();
        const single_row = s_parsed.value;

        try std.testing.expectEqual(single_row.n, batch_row.n);
        try std.testing.expectEqual(single_row.m, batch_row.m);
        try std.testing.expectApproxEqAbs(single_row.fgw_dist, batch_row.fgw_dist, 1e-12);
        try std.testing.expectApproxEqAbs(single_row.lin_loss, batch_row.lin_loss, 1e-12);
        try std.testing.expectApproxEqAbs(single_row.quad_loss, batch_row.quad_loss, 1e-12);

        row_idx += 1;
    }
    try std.testing.expectEqual(specs.items.len, row_idx);
}
