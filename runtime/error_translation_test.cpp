// Unit tests for hipError_t -> cudaError_t translation. Requires HIP headers, so
// this is HIP-gated in CMake and runs on the ROCm box, not the host-only loop.
#include <cstdio>

#include "error_translation.h"

namespace {
int g_failures = 0;
void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}
}  // namespace

int main() {
  check(translate_hip_error(hipSuccess) == cudaSuccess, "success");
  check(translate_hip_error(hipErrorInvalidValue) == cudaErrorInvalidValue,
        "invalid value");
  check(translate_hip_error(hipErrorOutOfMemory) == cudaErrorMemoryAllocation,
        "out of memory -> memory allocation");
  check(translate_hip_error(hipErrorNotInitialized) == cudaErrorInitializationError,
        "not initialized");
  check(translate_hip_error(hipErrorInvalidDevice) == cudaErrorInvalidDevice,
        "invalid device");
  // An unmapped code must fall back to cudaErrorUnknown, never silently to success.
  check(translate_hip_error(static_cast<hipError_t>(0x7fffffff)) == cudaErrorUnknown,
        "unmapped code -> unknown");

  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("error_translation: all checks passed\n");
  return 0;
}
