# Third-Party Notices

`zot` is a clean-room MIT implementation.

## Dependencies

- **`zbiokit-commons`** (MIT License, N283T) — shared Zig biomolecular structure, trajectory (PDB/mmCIF/XTC/DCD), compression, `.npy`, CSV, JSONL, and rigid-superposition (`geom.kabsch`) primitives.

## Adapted Internal Code

- **`src/metal.zig`** — Apple Metal Objective-C runtime (`dlopen` + `objc_msgSend`) compute layer adapted from `zfold/src/metal.zig` (MIT License, N283T), with CUDA code paths removed.

## Algorithmic References

- Cuturi, M. (2013). *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*. NeurIPS.
- Peyré, G., Cuturi, M., & Solomon, J. (2016). *Gromov-Wasserstein Averaging of Kernel and Distance Matrices*. ICML.
- Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S.-I., Trouvé, A., & Peyré, G. (2019). *Interpolating between Optimal Transport and MMD using Sinkhorn Divergences*. AISTATS.
- Horn, B. K. P. (1987). *Closed-form solution of absolute orientation using unit quaternions*. J. Opt. Soc. Am. A (via `zbiokit-commons`).
