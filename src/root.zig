//! zot — clean-room MIT Entropic Sinkhorn Optimal Transport & Gromov-Wasserstein
//! conformational ensemble metrics with self-contained Apple Metal & NVIDIA CUDA acceleration.

pub const sinkhorn = @import("sinkhorn.zig");
pub const gw = @import("gw.zig");
pub const fgw = @import("fgw.zig");
pub const ensemble = @import("ensemble.zig");
pub const metal = @import("metal.zig");
pub const cuda = @import("cuda.zig");

test {
    _ = sinkhorn;
    _ = gw;
    _ = fgw;
    _ = ensemble;
    _ = metal;
    _ = cuda;
}
