// Clean-room <device_launch_parameters.h>. In CUDA this exposes the kernel built-in
// variables (threadIdx, blockIdx, blockDim, gridDim). Under the HIP substrate those
// are provided by <hip/hip_runtime.h>, so this header just ensures they are visible.
#ifndef FKROCM_DEVICE_LAUNCH_PARAMETERS_H
#define FKROCM_DEVICE_LAUNCH_PARAMETERS_H

#include "cuda_runtime.h"

#endif  // FKROCM_DEVICE_LAUNCH_PARAMETERS_H
