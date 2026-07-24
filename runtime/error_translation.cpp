#include "error_translation.h"

// Map the HIP error codes we currently handle onto their CUDA equivalents.
// Anything unmapped becomes cudaErrorUnknown; add cases as they show up under test
// rather than guessing the full table up front.
cudaError_t translate_hip_error(hipError_t err) {
  switch (err) {
    case hipSuccess:                     return cudaSuccess;
    case hipErrorInvalidValue:           return cudaErrorInvalidValue;
    case hipErrorOutOfMemory:            return cudaErrorMemoryAllocation;
    // hipErrorMemoryAllocation is an alias of hipErrorOutOfMemory in some HIP
    // versions; the case above covers both.
    case hipErrorNotInitialized:         return cudaErrorInitializationError;
    case hipErrorInvalidConfiguration:   return cudaErrorInvalidConfiguration;
    case hipErrorInvalidMemcpyDirection: return cudaErrorInvalidMemcpyDirection;
    case hipErrorInvalidHandle:          return cudaErrorInvalidResourceHandle;
    case hipErrorNotReady:               return cudaErrorNotReady;
    case hipErrorNoDevice:               return cudaErrorNoDevice;
    case hipErrorInvalidDevice:          return cudaErrorInvalidDevice;
    default:                             return cudaErrorUnknown;
  }
}
