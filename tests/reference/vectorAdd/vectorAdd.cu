// vectorAdd acceptance test — the Phase 1 vertical slice.
//
// Unmodified CUDA C++: includes <cuda_runtime.h>, allocates device memory, copies
// host->device, launches a kernel with <<<>>>, copies back, and verifies. It
// exercises the clean-room headers, the cudacc driver, kernel launch, and the
// libcudart_compat runtime end to end. Result class: SPECIFIED (c[i] = a[i] + b[i]
// is fully determined by the CUDA programming model).
#include <cuda_runtime.h>

#include <cstdio>
#include <cmath>

__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

static bool check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s failed: %s (%s)\n", what, cudaGetErrorName(e),
                 cudaGetErrorString(e));
    return false;
  }
  return true;
}

int main() {
  const int n = 1 << 20;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);

  float* h_a = new float[n];
  float* h_b = new float[n];
  float* h_c = new float[n];
  for (int i = 0; i < n; ++i) {
    h_a[i] = static_cast<float>(i);
    h_b[i] = static_cast<float>(2 * i);
  }

  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  if (!check(cudaMalloc(&d_a, bytes), "cudaMalloc d_a")) return 1;
  if (!check(cudaMalloc(&d_b, bytes), "cudaMalloc d_b")) return 1;
  if (!check(cudaMalloc(&d_c, bytes), "cudaMalloc d_c")) return 1;

  if (!check(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice), "H2D a")) return 1;
  if (!check(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice), "H2D b")) return 1;

  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);
  if (!check(cudaGetLastError(), "kernel launch")) return 1;
  if (!check(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) return 1;

  if (!check(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost), "D2H c")) return 1;

  int errors = 0;
  for (int i = 0; i < n; ++i) {
    if (std::fabs(h_c[i] - (h_a[i] + h_b[i])) > 1e-5f) {
      if (errors < 5)
        std::fprintf(stderr, "mismatch at %d: %f != %f\n", i, h_c[i],
                     h_a[i] + h_b[i]);
      ++errors;
    }
  }

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  delete[] h_a;
  delete[] h_b;
  delete[] h_c;

  if (errors) {
    std::fprintf(stderr, "FAILED: %d mismatches\n", errors);
    return 1;
  }
  std::printf("PASSED: vectorAdd of %d elements\n", n);
  return 0;
}
