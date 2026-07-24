#include "api_table.h"

#include <dlfcn.h>

namespace fkrocm {
namespace {
template <typename Fn>
Fn resolve(void* h, const char* name, std::string* err, bool* ok) {
  void* sym = dlsym(h, name);
  if (!sym) {
    if (err) {
      if (!err->empty()) *err += "; ";
      *err += "missing symbol ";
      *err += name;
    }
    *ok = false;
    return nullptr;
  }
  return reinterpret_cast<Fn>(sym);
}
}  // namespace

ApiTable ApiTable::load(const char* sopath, std::string* err) {
  ApiTable t;
  void* h = dlopen(sopath, RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    if (err) *err = dlerror() ? dlerror() : "dlopen failed";
    return t;
  }

  bool ok = true;
  t.Malloc = resolve<int (*)(void**, size_t)>(h, "cudaMalloc", err, &ok);
  t.Free = resolve<int (*)(void*)>(h, "cudaFree", err, &ok);
  t.Memcpy = resolve<int (*)(void*, const void*, size_t, int)>(h, "cudaMemcpy", err, &ok);
  t.Memset = resolve<int (*)(void*, int, size_t)>(h, "cudaMemset", err, &ok);
  t.DeviceSynchronize = resolve<int (*)()>(h, "cudaDeviceSynchronize", err, &ok);
  t.GetLastError = resolve<int (*)()>(h, "cudaGetLastError", err, &ok);
  t.GetErrorName = resolve<const char* (*)(int)>(h, "cudaGetErrorName", err, &ok);

  if (!ok) {
    dlclose(h);
    return t;  // handle stays null; caller sees ok()==false
  }
  t.handle = h;
  return t;
}

void ApiTable::close() {
  if (handle) {
    dlclose(handle);
    handle = nullptr;
  }
}

}  // namespace fkrocm
