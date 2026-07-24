// A canonical, serializable record of what one API call sequence did. Both the
// reference runner (NVIDIA GPU) and the candidate runner (gfx900 + our lib) emit
// these; the comparator decides whether they agree under a policy.
#ifndef FKROCM_OBSERVATION_H
#define FKROCM_OBSERVATION_H

#include <cstdint>
#include <string>
#include <vector>

namespace fkrocm {

struct Observation {
  int return_code = 0;             // API return value (cudaError_t as int)
  int last_error = 0;              // sticky last error after the sequence
  std::vector<uint8_t> output;     // canonical output bytes (e.g. a D2H buffer)
  std::vector<std::string> events; // ordered event/callback labels, if any
};

// Minimal, stable-key-order JSON. Self-contained (no external JSON dependency) so
// the harness stays buildable anywhere.
std::string to_json(const Observation& o);

}  // namespace fkrocm

#endif  // FKROCM_OBSERVATION_H
