// Differential comparator. Encodes the three-way result classification from
// ARCHITECTURE.md #6 and the per-field comparison policy (exact bytes vs ULP vs
// absolute tolerance for floating-point output).
#ifndef FKROCM_COMPARE_H
#define FKROCM_COMPARE_H

#include <cstdint>
#include <string>

#include "observation.h"

namespace fkrocm {

// How strongly a divergence counts against the candidate.
enum class ResultClass {
  Specified,      // documented + required: a mismatch is a failure
  ReferenceOnly,  // observed NVIDIA behavior, not promised: never blocks
  Undefined       // no compatibility requirement: never blocks
};

// How to compare the output byte buffer.
enum class FloatMode {
  ExactBytes,  // integer/opaque data: bitwise-exact
  UlpF32,      // interpret as float32[]; compare within max_ulps
  AbsTolF32    // interpret as float32[]; compare within abs_tol
};

struct ComparePolicy {
  ResultClass klass = ResultClass::Specified;
  FloatMode float_mode = FloatMode::ExactBytes;
  uint32_t max_ulps = 0;   // for UlpF32
  double abs_tol = 0.0;    // for AbsTolF32
  bool compare_return_code = true;
  bool compare_last_error = true;
};

struct CompareResult {
  bool pass = true;       // verdict under the policy's ResultClass
  bool raw_match = true;  // did the values actually match, ignoring the class?
  std::string detail;     // human-readable explanation
};

// Compare candidate against reference under policy. Undefined/ReferenceOnly always
// pass (any divergence is annotated but non-blocking); Specified passes iff every
// compared field matches.
CompareResult compare(const Observation& reference, const Observation& candidate,
                      const ComparePolicy& policy);

}  // namespace fkrocm

#endif  // FKROCM_COMPARE_H
