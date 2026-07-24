// wave64 -> warp32 intrinsic shim (FIRST CUT — NOT YET VALIDATED).
//
// gfx900 runs wave64 with no native wave32. CUDA source assumes warpSize == 32,
// 32-bit participation masks, and 32-lane shuffle/vote. This header presents a
// LOGICAL 32-lane warp on top of the physical 64-lane wave (ARCHITECTURE.md #4):
// the wave is split into two logical warps (lanes 0..31 and 32..63) purely for
// index arithmetic, while masks remain 32-bit as CUDA source expects.
//
// IMPORTANT: this is scaffolding. Correctness is UNPROVEN until the full divergence
// matrix in tests/spec/warp/ passes on real gfx900 hardware. Do NOT rely on it yet.
//
// It is provided under the `cuwarp` namespace and is NOT wired to the CUDA builtin
// names by default (that would shadow HIP's own __shfl_sync/__ballot_sync and must
// be done deliberately once validated). Define FKROCM_OWN_WARP_INTRINSICS to expose
// the CUDA-named macros.
#ifndef FKROCM_WARP_INTRINSICS_H
#define FKROCM_WARP_INTRINSICS_H

#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>

#include <cstdint>

namespace cuwarp {

// Logical CUDA warp size we present to source, regardless of physical wavefront.
constexpr int kLogicalWarpSize = 32;

// Physical lane id within the wave (0..63 on gfx900).
__device__ __forceinline__ int physical_lane() {
  return __lane_id();  // HIP builtin: lane within the wavefront.
}

// Which logical 32-lane warp this lane belongs to within the physical wave.
__device__ __forceinline__ int logical_warp_in_wave() {
  return physical_lane() / kLogicalWarpSize;
}

// Lane id within the logical 32-lane warp (0..31) — what CUDA's laneid means.
__device__ __forceinline__ int logical_lane() {
  return physical_lane() % kLogicalWarpSize;
}

// 32-bit ballot over the logical warp. HIP's __ballot returns a 64-bit wave mask;
// we shift down the half that belongs to this lane's logical warp and truncate.
__device__ __forceinline__ uint32_t ballot(int predicate) {
  const uint64_t wave = __ballot(predicate);
  const int shift = logical_warp_in_wave() * kLogicalWarpSize;
  return static_cast<uint32_t>(wave >> shift);
}

// 32-bit active mask for the logical warp.
__device__ __forceinline__ uint32_t activemask() { return ballot(1); }

__device__ __forceinline__ int any(int predicate) { return ballot(predicate) != 0u; }
__device__ __forceinline__ int all(int predicate) {
  return ballot(predicate) == activemask();
}

// Indexed shuffle within the logical warp. srcLane is a 0..31 logical index; we add
// the base offset of this logical warp so the physical __shfl reads the right lane.
template <typename T>
__device__ __forceinline__ T shfl(T value, int srcLane, int width = kLogicalWarpSize) {
  const int base = logical_warp_in_wave() * kLogicalWarpSize;
  const int lane = base + (srcLane & (width - 1));
  return __shfl(value, lane);
}

// NOTE: shfl_up / shfl_down / shfl_xor, mask-honoring *_sync variants, __match_*,
// __syncwarp and cooperative-groups equivalents are still TODO. Each needs the full
// divergence/partial-mask/width matrix before it can be trusted. See
// tests/spec/warp/README.md.

}  // namespace cuwarp

#ifdef FKROCM_OWN_WARP_INTRINSICS
// Opt-in wiring of CUDA builtin names to the shim. Only enable once validated,
// since it shadows HIP's own definitions.
#define __activemask()             (cuwarp::activemask())
#define __ballot_sync(mask, pred)  (cuwarp::ballot(pred) & (mask))
#define __any_sync(mask, pred)     (cuwarp::any((pred)))
#define __all_sync(mask, pred)     (cuwarp::all((pred)))
#define __shfl_sync(mask, v, lane) (cuwarp::shfl((v), (lane)))
#endif  // FKROCM_OWN_WARP_INTRINSICS

#endif  // __HIPCC__ || __HIP__
#endif  // FKROCM_WARP_INTRINSICS_H
