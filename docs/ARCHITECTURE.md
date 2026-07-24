# Architecture & decisions

This records the load-bearing decisions so they don't get re-litigated. Each is
grounded in the research passes under way for this project.

## 1. HIP-substrate first, ROCr/HSA later

The `libcudart_compat` runtime delegates to the HIP runtime for the initial
implementation (`cudaMalloc` → `hipMalloc`, etc.), with **error-code translation**
(`hipError_t` → `cudaError_t` is not identity). We drop to ROCr/HSA only for APIs
HIP cannot reproduce with CUDA semantics: contexts, explicit module loading,
unusual stream/graph ordering, virtual memory. Rationale: HIP already works on the
gfx900 fleet (Phase 0), so this is the fastest route to running real code; direct
ROCr would re-implement what HIP gives for free.

## 2. Real `libcudart_compat.so` exporting the CUDA ABI (not macro remapping)

`cuda*` symbols are **real functions** in our `.so`, not `#define cudaMalloc hipMalloc`.
This matters because downstream consumers (e.g. PyTorch CUDA extensions) link
`-lcudart` and resolve these symbols at link/run time. Clean-room headers declare
them; the runtime defines them.

## 3. Device code via Clang HIP language mode

Unmodified CUDA source is compiled `-x hip` with `--offload-arch=gfx900`. HIP mode
already provides `__global__`, `threadIdx`, `<<<>>>`, `__syncthreads`, `dim3`, so
our headers add the CUDA *names* and semantics on top rather than reinventing the
device language. Compute-capability mapping follows SCALE's convention:
`sm_61`/`compute_61` → `gfx900`.

## 4. warp32 vs wave64 — simulate a 32-lane warp, do NOT split the wave

gfx900 executes wave64 with no native wave32. CUDA source assumes `warpSize == 32`,
32-bit masks, and 32-lane shuffle/vote. We follow SCALE's proven approach: **present
a logical warp size of 32 on wave64 hardware** with an adaptive mask type and
overloaded intrinsics, so idioms like `__ffs(__ballot(...))` work. We explicitly
reject the naive "two logical CUDA warps per physical wave" idea — it breaks the
moment source hardcodes `0xffffffff` or assumes a 32-bit ballot result.

`runtime/warp/warp_intrinsics.h` holds the first-cut shim. It is **not yet validated**
— correctness requires the full divergence matrix in `tests/spec/warp/` (both
half-waves active, only lower/upper half, divergent halves, partial masks, nested
divergence, threads exiting early, widths 2/4/8/16/32, multiple logical warps per
block). This is the single hardest correctness surface in the project and gfx900 is
the maximal stress target for it.

## 5. Memory model gets its own litmus suite

`__syncthreads`/`__syncwarp`/`__threadfence*`/atomics/acquire-release must be
validated with litmus tests repeated many thousands of times (mislowered fences
fail probabilistically). Implementation reference: LLVM AMDGPU GFX6–9 memory-model
code sequences; behavior reference: the CUDA programming guide.

## 6. Test classification & clean-room hygiene

Every expected result is tagged:
- `SPECIFIED` — documented and required by published CUDA docs.
- `REFERENCE_ONLY` — observed NVIDIA behavior not promised by the docs.
- `UNDEFINED` — no compatibility requirement imposed.

Keep `tests/spec` (doc-derived) and `tests/reference` (NVIDIA-oracle) visibly
separate. No proprietary NVIDIA headers, binaries, or generated internals enter the
tree. Where practical, reference-test authorship stays separate from implementation
authorship.

## 7. gfx900 is the correctness test bed, not the performance demo

gfx900 has no matrix cores (MFMA starts at CDNA1/gfx908; WMMA at RDNA3/gfx1100), so
LLM-inference kernels (FlashAttention, quantized/grouped GEMM) fall back to slow
vector-FMA. The flagship vLLM/SGLang performance demo runs on matrix-core hardware;
the gfx900 fleet proves the compiler and runtime are *correct*.
