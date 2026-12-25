const std = @import("std");
const build_options = @import("build_options");
const zot = @import("zot");
const commons = @import("zbiokit_commons");

const jsonl = commons.io.jsonl;
const sinkhorn = zot.sinkhorn;
const gw = zot.gw;
const ensemble = zot.ensemble;
const metal = zot.metal;
const cuda = zot.cuda;

const usage_text =
    \\zot {s} — entropic Sinkhorn Optimal Transport & Gromov-Wasserstein ensemble metrics
    \\
    \\USAGE:
    \\  zot <command> [OPTIONS]
    \\
    \\COMMANDS:
    \\  sinkhorn <cost>                 Log-domain Sinkhorn-Knopp OT (or divergence with --divergence)
    \\  gw <c1> <c2>                    Entropic Gromov-Wasserstein (squared loss, O(n^2 m + n m^2))
    \\  ensemble <ens1> <ens2>          Compare two conformational ensembles (PDB/mmCIF/XTC/DCD)
    \\  version                         Print version
    \\  help                            Print this help message
    \\
    \\SUPPORTED INPUTS:
    \\  Matrices / weights: .npy (f32/f64 C-order), .csv, .tsv
    \\  Ensembles:          multi-model .pdb/.cif/.mmcif (optionally .gz/.zst/.lz4), .xtc, .dcd
    \\
    \\OPTIONS:
    \\  --device auto|cuda|metal|cpu    Compute backend (default: auto)
    \\  --eps F                         Entropic regularization strength > 0 (default: 0.1)
    \\  --max-iter N                    Maximum outer iterations (default: 1000 sinkhorn, 500 gw)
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
    \\  --json                          Emit machine-readable JSON
    \\  --out PATH                      Write output to PATH instead of stdout
    \\  -h, --help                      Show help
    \\  -V, --version                   Show version
    \\
;

const Command = enum {
    sinkhorn,
    gw,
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
    device: sinkhorn.DeviceMode = .auto,
    eps: f64 = 0.1,
    max_iter: ?usize = null,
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
        } else if (std.mem.eql(u8, a, "--eps")) {
            const v = nextVal(args, &i, "--eps");
            cfg.eps = std.fmt.parseFloat(f64, v) catch fail("invalid --eps '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--max-iter")) {
            const v = nextVal(args, &i, "--max-iter");
            cfg.max_iter = std.fmt.parseInt(usize, v, 10) catch fail("invalid --max-iter '{s}'", .{v});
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
}
