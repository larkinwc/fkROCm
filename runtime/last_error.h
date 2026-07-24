// Per-thread sticky last-error state machine, matching CUDA semantics. Pure logic
// with NO HIP dependency, so it builds and is unit-tested on any host.
#ifndef FKROCM_LAST_ERROR_H
#define FKROCM_LAST_ERROR_H

#include "cuda/driver_types.h"

namespace fkrocm {

// Latch a result. Only non-success codes are latched; a later success does NOT
// clear a previously latched error (CUDA's sticky-error behavior). Returns `err`.
cudaError_t record(cudaError_t err);

// Return the latched error and clear it (backs cudaGetLastError).
cudaError_t take_last();

// Return the latched error without clearing (backs cudaPeekAtLastError).
cudaError_t peek_last();

// Test-only: reset the thread-local slot.
void reset_for_testing();

}  // namespace fkrocm

#endif  // FKROCM_LAST_ERROR_H
