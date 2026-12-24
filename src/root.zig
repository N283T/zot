//! zot — clean-room MIT Entropic Sinkhorn Optimal Transport & Gromov-Wasserstein
//! conformational ensemble metrics with self-contained Apple Metal acceleration.

pub const sinkhorn = @import("sinkhorn.zig");
pub const gw = @import("gw.zig");
pub const ensemble = @import("ensemble.zig");
pub const metal = @import("metal.zig");

test {
    _ = sinkhorn;
    _ = gw;
    _ = ensemble;
    _ = metal;
}
