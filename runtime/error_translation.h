// hipError_t -> cudaError_t translation.
//
// This is deliberately its own unit: a naive cudaFoo->hipFoo wrapper that returns
// the raw hipError_t is observably wrong, because the enum numeric values and the
// error taxonomy differ. Extend the mapping as new HIP error codes are encountered;
// unmapped codes fall back to cudaErrorUnknown and should be logged during bring-up.
#ifndef FKROCM_ERROR_TRANSLATION_H
#define FKROCM_ERROR_TRANSLATION_H

#include <hip/hip_runtime_api.h>

#include "cuda/driver_types.h"

cudaError_t translate_hip_error(hipError_t err);

#endif  // FKROCM_ERROR_TRANSLATION_H
