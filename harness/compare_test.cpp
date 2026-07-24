// Host unit tests for the differential comparator. No ROCm, no GPU.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "compare.h"

using namespace fkrocm;

namespace {
int g_failures = 0;
void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

// Build an output buffer from a float array.
std::vector<uint8_t> f32buf(std::initializer_list<float> vals) {
  std::vector<uint8_t> b(vals.size() * sizeof(float));
  size_t i = 0;
  for (float v : vals) {
    std::memcpy(b.data() + i * sizeof(float), &v, sizeof(float));
    ++i;
  }
  return b;
}
}  // namespace

int main() {
  // --- exact byte match / mismatch under Specified --------------------------
  {
    Observation a, b;
    a.output = {1, 2, 3, 4};
    b.output = {1, 2, 3, 4};
    ComparePolicy p;  // Specified, ExactBytes
    check(compare(a, b, p).pass, "identical observations pass");

    b.output = {1, 2, 3, 5};
    auto r = compare(a, b, p);
    check(!r.pass && !r.raw_match, "byte mismatch fails under Specified");
  }

  // --- same mismatch is non-blocking under Undefined / ReferenceOnly --------
  {
    Observation a, b;
    a.output = {1, 2, 3, 4};
    b.output = {9, 9, 9, 9};
    ComparePolicy p;
    p.klass = ResultClass::Undefined;
    auto ru = compare(a, b, p);
    check(ru.pass && !ru.raw_match, "Undefined: pass despite mismatch");

    p.klass = ResultClass::ReferenceOnly;
    auto rr = compare(a, b, p);
    check(rr.pass && !rr.raw_match, "ReferenceOnly: pass despite mismatch");
  }

  // --- return code / last error are compared --------------------------------
  {
    Observation a, b;
    a.return_code = 0;
    b.return_code = 1;
    ComparePolicy p;
    check(!compare(a, b, p).pass, "return_code mismatch fails");

    b.return_code = 0;
    b.last_error = 2;
    check(!compare(a, b, p).pass, "last_error mismatch fails");

    p.compare_last_error = false;
    check(compare(a, b, p).pass, "last_error ignored when policy disables it");
  }

  // --- ULP float comparison -------------------------------------------------
  {
    Observation a, b;
    a.output = f32buf({1.0f, 2.0f, 3.0f});
    // b differs by 1 ULP in the last element.
    float almost3 = std::nextafter(3.0f, 4.0f);
    b.output = f32buf({1.0f, 2.0f, almost3});

    ComparePolicy exact;  // ExactBytes
    check(!compare(a, b, exact).pass, "1-ULP diff fails bitwise-exact");

    ComparePolicy ulp;
    ulp.float_mode = FloatMode::UlpF32;
    ulp.max_ulps = 1;
    check(compare(a, b, ulp).pass, "1-ULP diff passes within 1 ULP");

    ulp.max_ulps = 0;
    check(!compare(a, b, ulp).pass, "1-ULP diff fails within 0 ULP");
  }

  // --- absolute tolerance ---------------------------------------------------
  {
    Observation a, b;
    a.output = f32buf({100.0f});
    b.output = f32buf({100.05f});
    ComparePolicy tol;
    tol.float_mode = FloatMode::AbsTolF32;
    tol.abs_tol = 0.1;
    check(compare(a, b, tol).pass, "within absolute tolerance passes");
    tol.abs_tol = 0.01;
    check(!compare(a, b, tol).pass, "beyond absolute tolerance fails");
  }

  // --- +0.0 vs -0.0 are equal ----------------------------------------------
  {
    Observation a, b;
    a.output = f32buf({0.0f});
    b.output = f32buf({-0.0f});
    ComparePolicy ulp;
    ulp.float_mode = FloatMode::UlpF32;
    ulp.max_ulps = 0;
    check(compare(a, b, ulp).pass, "+0.0 and -0.0 compare equal");
  }

  // --- JSON is stable -------------------------------------------------------
  {
    Observation a;
    a.return_code = 2;
    a.output = {1, 2, 3};
    a.events = {"H2D", "launch"};
    check(to_json(a) ==
              "{\"return_code\":2,\"last_error\":0,\"output_bytes\":3,"
              "\"events\":[\"H2D\",\"launch\"]}",
          "canonical JSON is stable");
  }

  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("compare: all checks passed\n");
  return 0;
}
