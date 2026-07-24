// Host unit tests for the sticky last-error state machine. No ROCm required.
#include <cstdio>

#include "last_error.h"

using namespace fkrocm;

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
  reset_for_testing();

  check(peek_last() == cudaSuccess, "initial state is success");

  record(cudaSuccess);
  check(peek_last() == cudaSuccess, "recording success does not latch");

  record(cudaErrorMemoryAllocation);
  check(peek_last() == cudaErrorMemoryAllocation, "error is latched");

  record(cudaSuccess);
  check(peek_last() == cudaErrorMemoryAllocation,
        "later success does NOT clear a latched error (sticky)");

  check(record(cudaErrorInvalidValue) == cudaErrorInvalidValue,
        "record returns its argument");

  check(take_last() == cudaErrorInvalidValue, "take returns the latched error");
  check(peek_last() == cudaSuccess, "take cleared the slot");
  check(take_last() == cudaSuccess, "take on clean slot returns success");

  reset_for_testing();
  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("last_error: all checks passed\n");
  return 0;
}
