// Host unit tests for the driver's argument handling. Runs anywhere — no ROCm, no
// GPU. This is the fast local feedback loop for nvcc-compat behavior.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "driver_core.h"

namespace {
int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

bool has(const std::vector<std::string>& v, const std::string& s) {
  return std::find(v.begin(), v.end(), s) != v.end();
}

// True if `a` immediately followed by `b` appears in v (e.g. "-x" then "hip").
bool has_seq(const std::vector<std::string>& v, const std::string& a,
            const std::string& b) {
  for (size_t i = 0; i + 1 < v.size(); ++i)
    if (v[i] == a && v[i + 1] == b) return true;
  return false;
}

// Index of first occurrence, or -1.
int idx(const std::vector<std::string>& v, const std::string& s) {
  auto it = std::find(v.begin(), v.end(), s);
  return it == v.end() ? -1 : static_cast<int>(it - v.begin());
}
}  // namespace

int main() {
  const DriverConfig cfg{"hipcc", "/inc", "/lib", "gfx900"};

  // --- arch mapping ---------------------------------------------------------
  check(map_arch("sm_61", "gfx900") == "gfx900", "sm_61 -> gfx900");
  check(map_arch("compute_61", "gfx900") == "gfx900", "compute_61 -> gfx900");
  check(map_arch("sm_80", "gfx900") == "gfx900", "unknown sm -> default");

  // --- a normal .cu compile -------------------------------------------------
  {
    auto cmd = build_command({"a.cu", "-o", "a", "-O2"}, cfg);
    check(!cmd.empty() && cmd[0] == "hipcc", "hipcc is argv[0]");
    check(has(cmd, "--offload-arch=gfx900"), "default offload arch present");
    check(has_seq(cmd, "-x", "hip"), "-x hip for .cu input");
    check(has(cmd, "-I/inc"), "clean-room include injected");
    check(has(cmd, "-D__CUDA_COMPAT__"), "compat define injected");
    check(has(cmd, "a.cu"), "source forwarded");
    check(has(cmd, "-o") && has(cmd, "a"), "-o forwarded");
    check(has(cmd, "-O2"), "unknown flag forwarded");
    check(has(cmd, "-L/lib") && has(cmd, "-lcudart_compat"), "links shim");
    check(has(cmd, "-Wl,-rpath,/lib"), "rpath set");
    // include must precede source so our header wins over a real CUDA install.
    check(idx(cmd, "-I/inc") < idx(cmd, "a.cu"), "include ordered before source");
  }

  // --- nvcc -arch=sm_61 is consumed and translated --------------------------
  {
    auto cmd = build_command({"k.cu", "-arch=sm_61"}, cfg);
    check(has(cmd, "--offload-arch=gfx900"), "-arch=sm_61 -> offload gfx900");
    check(!has(cmd, "-arch=sm_61"), "nvcc -arch consumed, not forwarded");
  }

  // --- explicit --offload-arch is honored verbatim --------------------------
  {
    auto cmd = build_command({"k.cu", "--offload-arch=gfx906"}, cfg);
    check(has(cmd, "--offload-arch=gfx906"), "explicit offload arch honored");
    check(!has(cmd, "--offload-arch=gfx900"), "default not also emitted");
  }

  // --- host-only input gets no -x hip ---------------------------------------
  {
    auto cmd = build_command({"main.cpp", "-c"}, cfg);
    check(!has_seq(cmd, "-x", "hip"), "no -x hip without a .cu source");
    check(has(cmd, "main.cpp"), "host source forwarded");
  }

  // --- -gencode (two-token and =form) selects the target --------------------
  {
    auto cmd = build_command({"k.cu", "-gencode", "arch=compute_61,code=sm_61"}, cfg);
    check(has(cmd, "--offload-arch=gfx900"), "-gencode code=sm_61 -> gfx900");
    check(!has(cmd, "arch=compute_61,code=sm_61"), "-gencode spec consumed");

    auto cmd2 = build_command({"k.cu", "-gencode=arch=compute_61,code=sm_61"}, cfg);
    check(has(cmd2, "--offload-arch=gfx900"), "-gencode= form -> gfx900");
  }

  // --- -Xcompiler unwraps to the raw host flag ------------------------------
  {
    auto cmd = build_command({"k.cu", "-Xcompiler", "-fPIC"}, cfg);
    check(has(cmd, "-fPIC"), "-Xcompiler flag forwarded raw");
    check(!has(cmd, "-Xcompiler"), "-Xcompiler wrapper removed");

    auto cmd2 = build_command({"k.cu", "-Xcompiler=-fno-rtti"}, cfg);
    check(has(cmd2, "-fno-rtti"), "-Xcompiler= form forwarded raw");
  }

  // --- -Xlinker is forwarded (both tokens) ----------------------------------
  {
    auto cmd = build_command({"k.cu", "-Xlinker", "--no-as-needed"}, cfg);
    check(has_seq(cmd, "-Xlinker", "--no-as-needed"), "-Xlinker pair forwarded");
  }

  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("driver_core: all checks passed\n");
  return 0;
}
