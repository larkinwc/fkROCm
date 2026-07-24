# fkROCm — a source-compatible CUDA toolchain for AMD gfx900

A SCALE-style, source-compatible CUDA implementation: an `nvcc`-compatible driver
plus a CUDA-runtime-compatible library, so **unmodified CUDA C++ source** compiles
and runs on AMD GPUs — starting with gfx900 (Vega 10 / MI25) as the correctness
test bed.

## Approach

- **Device code**: compiled through Clang's HIP language mode → LLVM IR →
  AMDGPU backend → gfx900 HSA code object. Unmodified CUDA source is accepted via
  clean-room CUDA headers that lower to HIP/AMDGPU builtins.
- **Host runtime**: a real `libcudart_compat.so` that exports the CUDA Runtime ABI
  (`cudaMalloc`, `cudaLaunchKernel`, …) and, for now, **delegates to the HIP
  runtime** with proper error-code translation. APIs that HIP can't reproduce
  faithfully (contexts, module loading, some stream/graph semantics) drop to
  ROCr/HSA later.
- **gfx900 role**: correctness / source-compat test bed. It has no matrix cores,
  so it is deliberately **not** the performance-demo target — that moves to
  matrix-core hardware (RDNA3 gfx1100 or CDNA MI210/MI300) later.

See `docs/ARCHITECTURE.md` for the full rationale and the warp32-vs-wave64 plan.

## Layout

```
driver/          nvcc-compatible front-end (invokes Clang/hipcc)
include/cuda/     clean-room CUDA headers (host decls + device macros -> HIP)
runtime/          libcudart_compat: CUDA Runtime ABI, delegates to HIP
runtime/warp/     wave64 -> warp32 intrinsic shim (the hard correctness surface)
tests/spec/       tests derived from published CUDA docs
tests/reference/  programs whose expected output came from an NVIDIA system
tests/regressions/ reduced cases for discovered bugs
```

## Build (on a gfx900 box with ROCm + backported Vega libs)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Status

Phase 0 (substrate proof: HIP + backported rocBLAS enumerate/launch on gfx900) —
**done, validated on hardware.**
Phase 1 (this scaffold): nvcc-compat driver + core Runtime API delegating to HIP;
first milestone is the `vectorAdd` acceptance test.
