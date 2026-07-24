// Umbrella CUDA runtime header. This is what user code includes as <cuda_runtime.h>.
//
// During the HIP-substrate phase we lean on HIP for the device language (kernel
// qualifiers, built-in variables, dim3, launch syntax) and for the underlying
// handle types, while presenting the CUDA *names* and semantics on top.
#ifndef FKROCM_CUDA_RUNTIME_H
#define FKROCM_CUDA_RUNTIME_H

// Pull in HIP: the device+host variant when compiling device code (hipcc / -x hip),
// the host-only API otherwise (e.g. a plain host C++ translation unit).
#if defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#else
#include <hip/hip_runtime_api.h>
#endif

#include "driver_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Handle types: bootstrap aliases onto HIP. To be replaced with opaque handles
// when we want true binary drop-in compatibility (see ARCHITECTURE.md #2).
typedef hipStream_t cudaStream_t;
typedef hipEvent_t  cudaEvent_t;

#ifdef __cplusplus
}
#endif

// dim3, threadIdx/blockIdx/blockDim/gridDim, __global__/__device__/__host__,
// __syncthreads, and the <<<>>> launch syntax all come from HIP above.

#include "cuda_runtime_api.h"

#endif  // FKROCM_CUDA_RUNTIME_H
