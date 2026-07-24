#include "last_error.h"

namespace fkrocm {
namespace {
thread_local cudaError_t g_last = cudaSuccess;
}

cudaError_t record(cudaError_t err) {
  if (err != cudaSuccess) g_last = err;
  return err;
}

cudaError_t take_last() {
  cudaError_t e = g_last;
  g_last = cudaSuccess;
  return e;
}

cudaError_t peek_last() { return g_last; }

void reset_for_testing() { g_last = cudaSuccess; }

}  // namespace fkrocm
