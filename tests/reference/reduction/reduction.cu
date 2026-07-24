// Shared-memory block reduction — the second acceptance milestone (staged; runs on
// the gfx900 box). Exercises __shared__, __syncthreads, and multi-block launch.
// Result class: SPECIFIED (sum of 0..n-1 is exact for these magnitudes).
#include <cuda_runtime.h>

#include <cstdio>

__global__ void blockReduce(const float* in, float* blockSums, int n) {
  extern __shared__ float sdata[];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  sdata[tid] = (i < n) ? in[i] : 0.0f;
  __syncthreads();

  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0) blockSums[blockIdx.x] = sdata[0];
}

static bool ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorName(e));
    return false;
  }
  return true;
}

int main() {
  const int n = 1 << 16;
  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;

  float* h_in = new float[n];
  double expected = 0.0;
  for (int i = 0; i < n; ++i) {
    h_in[i] = 1.0f;  // sum == n, representable exactly in f32 for n < 2^24
    expected += 1.0;
  }

  float *d_in = nullptr, *d_blocks = nullptr;
  if (!ck(cudaMalloc(&d_in, n * sizeof(float)), "malloc in")) return 1;
  if (!ck(cudaMalloc(&d_blocks, blocks * sizeof(float)), "malloc blocks")) return 1;
  if (!ck(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice), "H2D"))
    return 1;

  blockReduce<<<blocks, threads, threads * sizeof(float)>>>(d_in, d_blocks, n);
  if (!ck(cudaGetLastError(), "launch")) return 1;
  if (!ck(cudaDeviceSynchronize(), "sync")) return 1;

  float* h_blocks = new float[blocks];
  if (!ck(cudaMemcpy(h_blocks, d_blocks, blocks * sizeof(float),
                     cudaMemcpyDeviceToHost), "D2H"))
    return 1;

  double total = 0.0;
  for (int b = 0; b < blocks; ++b) total += h_blocks[b];

  cudaFree(d_in);
  cudaFree(d_blocks);
  delete[] h_in;
  delete[] h_blocks;

  if (total != expected) {
    std::fprintf(stderr, "FAILED: sum %f != %f\n", total, expected);
    return 1;
  }
  std::printf("PASSED: reduction sum %.0f\n", total);
  return 0;
}
