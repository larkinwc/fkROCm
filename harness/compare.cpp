#include "compare.h"

#include <cmath>
#include <cstring>

namespace fkrocm {
namespace {

// ULP distance for float32. +0 and -0 compare equal; NaNs never match.
bool ulp_close(float a, float b, uint32_t max_ulps) {
  if (a == b) return true;  // covers +0.0f == -0.0f
  if (std::isnan(a) || std::isnan(b)) return false;
  int32_t ai, bi;
  std::memcpy(&ai, &a, sizeof(ai));
  std::memcpy(&bi, &b, sizeof(bi));
  if ((ai < 0) != (bi < 0)) return false;  // opposite signs, not already equal
  uint32_t diff = ai > bi ? static_cast<uint32_t>(ai - bi)
                          : static_cast<uint32_t>(bi - ai);
  return diff <= max_ulps;
}

float load_f32(const uint8_t* p) {
  float v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

}  // namespace

std::string to_json(const Observation& o) {
  std::string s = "{\"return_code\":";
  s += std::to_string(o.return_code);
  s += ",\"last_error\":";
  s += std::to_string(o.last_error);
  s += ",\"output_bytes\":";
  s += std::to_string(o.output.size());
  s += ",\"events\":[";
  for (size_t i = 0; i < o.events.size(); ++i) {
    if (i) s += ",";
    s += "\"" + o.events[i] + "\"";
  }
  s += "]}";
  return s;
}

CompareResult compare(const Observation& ref, const Observation& cand,
                      const ComparePolicy& policy) {
  CompareResult r;
  std::string d;
  bool match = true;

  if (policy.compare_return_code && ref.return_code != cand.return_code) {
    match = false;
    d += "return_code " + std::to_string(ref.return_code) + " != " +
         std::to_string(cand.return_code) + "; ";
  }
  if (policy.compare_last_error && ref.last_error != cand.last_error) {
    match = false;
    d += "last_error differs; ";
  }
  if (ref.events != cand.events) {
    match = false;
    d += "event ordering differs; ";
  }

  if (ref.output.size() != cand.output.size()) {
    match = false;
    d += "output size " + std::to_string(ref.output.size()) + " != " +
         std::to_string(cand.output.size()) + "; ";
  } else {
    switch (policy.float_mode) {
      case FloatMode::ExactBytes:
        if (ref.output != cand.output) {
          match = false;
          d += "output bytes differ; ";
        }
        break;
      case FloatMode::UlpF32:
      case FloatMode::AbsTolF32: {
        if (ref.output.size() % sizeof(float) != 0) {
          match = false;
          d += "output not f32-aligned; ";
          break;
        }
        const size_t n = ref.output.size() / sizeof(float);
        for (size_t i = 0; i < n; ++i) {
          const float rv = load_f32(ref.output.data() + i * sizeof(float));
          const float cv = load_f32(cand.output.data() + i * sizeof(float));
          const bool ok =
              policy.float_mode == FloatMode::UlpF32
                  ? ulp_close(rv, cv, policy.max_ulps)
                  : std::fabs(static_cast<double>(rv) - static_cast<double>(cv)) <=
                        policy.abs_tol;
          if (!ok) {
            match = false;
            d += "f32[" + std::to_string(i) + "] differs; ";
            break;
          }
        }
        break;
      }
    }
  }

  r.raw_match = match;
  switch (policy.klass) {
    case ResultClass::Undefined:
      r.pass = true;
      if (!match) d = "[UNDEFINED: ignored] " + d;
      break;
    case ResultClass::ReferenceOnly:
      r.pass = true;
      if (!match) d = "[REFERENCE_ONLY: non-blocking] " + d;
      break;
    case ResultClass::Specified:
      r.pass = match;
      break;
  }
  r.detail = d.empty() ? "match" : d;
  return r;
}

}  // namespace fkrocm
