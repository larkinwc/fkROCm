// Runtime-loadable CUDA API table. The differential runner dlopen's EITHER the real
// NVIDIA libcudart (reference) OR our libcudart_compat (candidate) and resolves the
// same symbols from each, so one test binary can drive both.
//
// Deliberately decoupled from the CUDA/HIP headers: handles are void*, errors are
// int. The harness treats the ABI generically and stays buildable with no ROCm/CUDA.
#ifndef FKROCM_API_TABLE_H
#define FKROCM_API_TABLE_H

#include <cstddef>
#include <string>

namespace fkrocm {

struct ApiTable {
  void* handle = nullptr;

  int (*Malloc)(void**, size_t) = nullptr;
  int (*Free)(void*) = nullptr;
  int (*Memcpy)(void*, const void*, size_t, int) = nullptr;
  int (*Memset)(void*, int, size_t) = nullptr;
  int (*DeviceSynchronize)() = nullptr;
  int (*GetLastError)() = nullptr;
  const char* (*GetErrorName)(int) = nullptr;

  // Load `sopath` and resolve the cuda* symbols. On failure returns a table with a
  // null handle and writes a message to *err (if non-null).
  static ApiTable load(const char* sopath, std::string* err);
  void close();
  bool ok() const { return handle != nullptr; }
};

}  // namespace fkrocm

#endif  // FKROCM_API_TABLE_H
