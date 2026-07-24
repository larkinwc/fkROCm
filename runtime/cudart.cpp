// libcudart_compat: CUDA Runtime API implemented over the HIP runtime.
//
// Sticky last-error semantics live in the HIP-free last_error module so they can be
// unit-tested without a GPU. Built with the host C++ compiler (not hipcc), so we
// include the HIP *host* API header; dim3 and hipLaunchKernel are declared there.
#include <hip/hip_runtime_api.h>

#include "cuda/cuda_runtime.h"
#include "error_translation.h"
#include "last_error.h"

namespace {
// Translate a HIP result to CUDA and latch it in the sticky last-error slot.
cudaError_t from_hip(hipError_t err) {
  return fkrocm::record(translate_hip_error(err));
}
}  // namespace

extern "C" {

// --- Device management -----------------------------------------------------
cudaError_t cudaGetDeviceCount(int* count) { return from_hip(hipGetDeviceCount(count)); }
cudaError_t cudaGetDevice(int* device)     { return from_hip(hipGetDevice(device)); }
cudaError_t cudaSetDevice(int device)      { return from_hip(hipSetDevice(device)); }

// --- Memory management ------------------------------------------------------
cudaError_t cudaMalloc(void** devPtr, size_t size) {
  return from_hip(hipMalloc(devPtr, size));
}
cudaError_t cudaFree(void* devPtr) { return from_hip(hipFree(devPtr)); }

cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  // cudaMemcpyKind and hipMemcpyKind share numeric values (0..4).
  return from_hip(hipMemcpy(dst, src, count, static_cast<hipMemcpyKind>(kind)));
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                            cudaMemcpyKind kind, cudaStream_t stream) {
  return from_hip(
      hipMemcpyAsync(dst, src, count, static_cast<hipMemcpyKind>(kind), stream));
}
cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
  return from_hip(hipMemset(devPtr, value, count));
}
cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream) {
  return from_hip(hipMemsetAsync(devPtr, value, count, stream));
}

// --- Execution control ------------------------------------------------------
cudaError_t cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim,
                             void** args, size_t sharedMem, cudaStream_t stream) {
  return from_hip(hipLaunchKernel(func, gridDim, blockDim, args, sharedMem, stream));
}
cudaError_t cudaDeviceSynchronize(void) { return from_hip(hipDeviceSynchronize()); }

// --- Error handling ---------------------------------------------------------
cudaError_t cudaGetLastError(void)    { return fkrocm::take_last(); }
cudaError_t cudaPeekAtLastError(void) { return fkrocm::peek_last(); }

const char* cudaGetErrorName(cudaError_t error) {
  switch (error) {
    case cudaSuccess:                     return "cudaSuccess";
    case cudaErrorInvalidValue:           return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation:       return "cudaErrorMemoryAllocation";
    case cudaErrorInitializationError:    return "cudaErrorInitializationError";
    case cudaErrorInvalidConfiguration:   return "cudaErrorInvalidConfiguration";
    case cudaErrorInvalidMemcpyDirection: return "cudaErrorInvalidMemcpyDirection";
    case cudaErrorInvalidResourceHandle:  return "cudaErrorInvalidResourceHandle";
    case cudaErrorNotReady:               return "cudaErrorNotReady";
    case cudaErrorNoDevice:               return "cudaErrorNoDevice";
    case cudaErrorInvalidDevice:          return "cudaErrorInvalidDevice";
    default:                              return "cudaErrorUnknown";
  }
}

const char* cudaGetErrorString(cudaError_t error) {
  // Bootstrap: the exact wording is REFERENCE_ONLY (not part of the contract).
  switch (error) {
    case cudaSuccess:                     return "no error";
    case cudaErrorInvalidValue:           return "invalid argument";
    case cudaErrorMemoryAllocation:       return "out of memory";
    case cudaErrorInitializationError:    return "initialization error";
    case cudaErrorInvalidConfiguration:   return "invalid configuration argument";
    case cudaErrorInvalidMemcpyDirection: return "invalid copy direction for memcpy";
    case cudaErrorInvalidResourceHandle:  return "invalid resource handle";
    case cudaErrorNotReady:               return "device not ready";
    case cudaErrorNoDevice:               return "no CUDA-capable device is detected";
    case cudaErrorInvalidDevice:          return "invalid device ordinal";
    default:                              return "unknown error";
  }
}

// --- Streams ----------------------------------------------------------------
cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
  return from_hip(hipStreamCreate(pStream));
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
  return from_hip(hipStreamDestroy(stream));
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  return from_hip(hipStreamSynchronize(stream));
}

// --- Events -----------------------------------------------------------------
cudaError_t cudaEventCreate(cudaEvent_t* event) {
  return from_hip(hipEventCreate(event));
}
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  return from_hip(hipEventRecord(event, stream));
}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  return from_hip(hipEventSynchronize(event));
}
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
  return from_hip(hipEventElapsedTime(ms, start, end));
}
cudaError_t cudaEventDestroy(cudaEvent_t event) {
  return from_hip(hipEventDestroy(event));
}

}  // extern "C"
