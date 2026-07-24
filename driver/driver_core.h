// Pure, side-effect-free driver logic: turning nvcc-style arguments into the hipcc
// command line. Kept separate from process spawning so it can be unit-tested on any
// machine, with no ROCm or GPU present.
#ifndef FKROCM_DRIVER_CORE_H
#define FKROCM_DRIVER_CORE_H

#include <string>
#include <vector>

struct DriverConfig {
  std::string hipcc;         // program to invoke (argv[0] of the result)
  std::string include_dir;   // clean-room CUDA headers
  std::string lib_dir;       // location of libcudart_compat
  std::string default_arch;  // fallback --offload-arch
};

// Map an NVIDIA compute capability (sm_XX / compute_XX) to an AMDGPU target,
// falling back to default_arch for anything not in the table.
std::string map_arch(const std::string& sm, const std::string& default_arch);

// Transform the user's argument list (argv[1..]) into a full hipcc command line
// (including argv[0]). Pure function: no I/O, no process spawning.
std::vector<std::string> build_command(const std::vector<std::string>& args,
                                       const DriverConfig& cfg);

#endif  // FKROCM_DRIVER_CORE_H
