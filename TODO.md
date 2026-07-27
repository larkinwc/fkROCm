# TODO / Roadmap

Single source of truth for planned work. Decisions behind these items live in
`docs/ARCHITECTURE.md`; strategy/constraints in the research summaries.

Legend: `[x]` done · `[~]` in progress · `[ ]` todo · 🖥️ needs gfx900 hardware ·
💻 host-testable (no GPU)

---

## Phase 0 — Substrate proof (DONE)
- [x] ROCm 7.x on gfx900 fleet with backported Vega math libs (old libs → new build)
- [x] HIP enumerate + kernel launch + a GEMM run on real gfx900 hardware

## Phase 1 — Driver + core runtime (scaffold DONE, hardware gate PENDING)
Host-validated (💻, green in CI):
- [x] `cudacc` nvcc-compat driver: `sm_61→gfx900`, `-arch`, `--offload-arch`,
      `-gencode`, `-Xcompiler`, `-Xlinker`; `build_command()` unit-tested
- [x] Sticky last-error state machine (HIP-free, unit-tested)
- [x] Differential comparator: SPECIFIED/REFERENCE_ONLY/UNDEFINED +
      exact/ULP/abs-tol float policies; canonical JSON; dual-lib `dlopen` loader
- [x] Clean-room CUDA headers (host ABI + device macros → HIP)
- [x] `libcudart_compat` over HIP: mem/stream/event/launch/error subset + xlat
- [x] CI: host-only build+test on every push; HIP optional in CMake

Hardware validation gate (🖥️ — first real test on gfx900):
- [ ] 🖥️ Build the runtime shim on the gfx900 box (`cmake … && cmake --build`)
- [ ] 🖥️ `vectorAdd` acceptance test passes
- [ ] 🖥️ `reduction` (shared-mem + `__syncthreads`) passes
- [ ] 🖥️ `error_translation` test passes
- [ ] 🖥️ Register a self-hosted gfx900 CI runner; enable the device-tests job
- [ ] Resolve expected first-build friction: `hip::host` target name across ROCm
      packagings; whether `hipcc` accepts `-x hip` on `.cu` inputs

## Phase 2 — Warp intrinsics (wave64 → warp32) — THE HARD PART
- [ ] Wire `warp_intrinsics.h` shim to CUDA builtin names (guarded until validated)
- [ ] Implement `__shfl_up/down/xor_sync`, mask-honoring `*_sync`, `__syncwarp`,
      `__match_any/all_sync`, cooperative-groups warp ops
- [ ] 🖥️ Build the full divergence matrix in `tests/spec/warp/` (both half-waves,
      upper/lower only, divergent halves, partial masks, nested divergence, early
      exit, widths 2/4/8/16/32, multiple logical warps per block)
- [ ] 🖥️ Differential-test every warp op against an NVIDIA reference (bit-exact)
- [ ] Acquire a wave32 box (RDNA3 gfx1100) as a cross-check oracle for wave64 bugs

## Phase 3 — Memory model litmus suite
- [ ] Implement `__threadfence`/`_block`/`_system`, `__syncthreads`, atomics,
      acquire/release mapped onto AMDGPU GFX6–9 sync scopes
- [ ] 🖥️ Litmus tests repeated 1e3–1e6× (mislowered fences fail probabilistically)
- [ ] Reference: LLVM AMDGPU GFX6–9 memory-model code sequences

## Phase 4 — Runtime/driver API expansion
- [ ] `cudaGetDeviceProperties` + `cudaDeviceProp` with an explicit translation
      policy (which fields are SPECIFIED vs REFERENCE_ONLY)
- [ ] Pinned/mapped host memory, `cudaMemcpy2D`, more stream/event APIs
- [ ] Broaden `hipError_t→cudaError_t` table as unmapped codes surface under test
- [ ] Begin CUDA Driver API (`cuInit`, contexts, module loading) over ROCr/HSA
- [ ] Consider inline PTX handling (translate/reject) — SCALE-style

## Phase 5 — PyTorch bring-up (the real Blocker-2 milestone)
- [ ] 🖥️ Compile & run ONE unmodified CUDA torch *extension* through `cudacc`
      (smallest proof of the value prop; not full torch)
- [ ] Decide: make unmodified CUDA extensions compile through our driver
      (differentiator) vs build torch itself against our runtime (harder)
- [ ] Expand toward CCCL/CUB/Thrust source-level tests once C++ surface holds
- [ ] NOTE: no CUDA-compat layer has shown PyTorch/vLLM yet — treat as research

## Phase 6 — LLM demo (matrix-core hardware, NOT gfx900)
- [ ] Choose demo target: RDNA3 gfx1100 (cheap, wave32+WMMA) or CDNA MI210/MI300
- [ ] vLLM/SGLang bring-up on the matrix-core target
- [ ] Keep gfx900 as correctness test bed only (no matrix cores → slow GEMM)

## Cross-cutting
- [ ] Differential harness: flesh out `ApiTable` (streams/events/launch), a runner
      that emits `Observation` JSON, and a manifest of per-test policies
- [ ] Clean-room hygiene: keep `tests/spec` (doc-derived) vs `tests/reference`
      (NVIDIA-oracle) separate; no proprietary NVIDIA artifacts in-tree; where
      practical, separate reference-test author from implementation author
- [ ] Legal: track IP posture (clean-room, differential-testing); revisit as SCALE
      / ZLUDA precedent evolves — unsettled, not zero-risk
- [ ] Pin & record environment: package hashes, LLVM rev, kernel, firmware, whether
      rocminfo reports an XNACK-qualified gfx900 target

## Open questions (from research; verify before relying on)
- [ ] Actual gfx900 LLM-inference throughput on pure vector-FMA (slow vs unusable?)
- [ ] Do hipBLASLt/rocSOLVER/MIOpen/RCCL retain ANY functional gfx900 path, or is
      BLAS/GEMM a from-scratch build?
- [ ] SGLang's exact supported-hardware floor + kernel dependency list vs vLLM
