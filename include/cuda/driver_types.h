// Clean-room CUDA driver/runtime type definitions.
// Numeric values match the CUDA public ABI so that API return codes and enum
// arguments compare exactly against an NVIDIA reference (see docs, decision #6).
// Derived from published CUDA Runtime API documentation only.
#ifndef FKROCM_CUDA_DRIVER_TYPES_H
#define FKROCM_CUDA_DRIVER_TYPES_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Partial cudaError_t. Extend as the runtime surface grows; keep values canonical.
typedef enum cudaError {
  cudaSuccess                     = 0,
  cudaErrorInvalidValue           = 1,
  cudaErrorMemoryAllocation       = 2,
  cudaErrorInitializationError    = 3,
  cudaErrorInvalidConfiguration   = 9,
  cudaErrorInvalidMemcpyDirection = 21,
  cudaErrorInvalidResourceHandle  = 33,
  cudaErrorNotReady               = 600,
  cudaErrorNoDevice               = 100,
  cudaErrorInvalidDevice          = 101,
  cudaErrorUnknown                = 999
} cudaError_t;

typedef enum cudaMemcpyKind {
  cudaMemcpyHostToHost     = 0,
  cudaMemcpyHostToDevice   = 1,
  cudaMemcpyDeviceToHost   = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault        = 4
} cudaMemcpyKind;

#ifdef __cplusplus
}
#endif

#endif  // FKROCM_CUDA_DRIVER_TYPES_H
