# Warp intrinsic conformance (wave64 → warp32)

The hardest correctness surface in the project. `runtime/warp/warp_intrinsics.h` is a
first-cut shim; nothing here is trusted until these tests pass on real gfx900.

## Intrinsics to cover
`warpSize`, lane id, `__activemask`, `__ballot_sync`, `__all_sync`, `__any_sync`,
`__shfl_sync`, `__shfl_up_sync`, `__shfl_down_sync`, `__shfl_xor_sync`,
`__match_any_sync`, `__match_all_sync`, `__syncwarp`, cooperative-groups warp ops.

## Case matrix (apply to each intrinsic)
- Both half-waves active
- Only the lower half (lanes 0–31) active
- Only the upper half (lanes 32–63) active
- Different divergence in each half
- Partial participation masks
- Nested divergence
- Threads that exit before the warp op
- Widths 2, 4, 8, 16, 32
- Multiple logical warps in the same block

## Oracle & comparison
Differential against an NVIDIA reference (see ARCHITECTURE.md #6). Integer results
compare bit-exact. Record every failing lane configuration as a regression under
`tests/regressions/`. Repeat probabilistic cases many thousands of times — mislowered
masks/fences fail intermittently.
