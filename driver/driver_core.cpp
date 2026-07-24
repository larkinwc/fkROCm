#include "driver_core.h"

#include <cstring>

namespace {
bool ends_with(const std::string& s, const char* suffix) {
  const size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// From an nvcc -gencode / --generate-code spec like "arch=compute_61,code=sm_61",
// pull the code= token (the concrete target). Returns empty if not found.
std::string gencode_code(const std::string& spec) {
  const std::string key = "code=";
  size_t pos = spec.find(key);
  if (pos == std::string::npos) return "";
  pos += key.size();
  size_t end = spec.find(',', pos);
  return spec.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
}
}  // namespace

std::string map_arch(const std::string& sm, const std::string& default_arch) {
  // Convention follows SCALE. Extend as more capabilities are mapped.
  if (sm == "sm_61" || sm == "compute_61") return "gfx900";
  return default_arch;
}

std::vector<std::string> build_command(const std::vector<std::string>& args,
                                       const DriverConfig& cfg) {
  std::string offload_arch = cfg.default_arch;
  bool have_cu_source = false;
  std::vector<std::string> passthrough;

  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& arg = args[i];

    // --- target selection ---------------------------------------------------
    if (arg.rfind("-arch=", 0) == 0) {
      offload_arch = map_arch(arg.substr(6), cfg.default_arch);
      continue;
    }
    if (arg.rfind("--gpu-architecture=", 0) == 0) {
      offload_arch = map_arch(arg.substr(19), cfg.default_arch);
      continue;
    }
    if (arg.rfind("--offload-arch=", 0) == 0) {
      offload_arch = arg.substr(15);  // already an AMD target; honor directly
      continue;
    }
    // -gencode arch=...,code=... (two tokens) or -gencode=... / --generate-code=...
    if (arg == "-gencode" || arg == "--generate-code") {
      if (i + 1 < args.size()) {
        std::string code = gencode_code(args[++i]);
        if (!code.empty()) offload_arch = map_arch(code, cfg.default_arch);
      }
      continue;
    }
    if (arg.rfind("-gencode=", 0) == 0 || arg.rfind("--generate-code=", 0) == 0) {
      std::string code = gencode_code(arg.substr(arg.find('=') + 1));
      if (!code.empty()) offload_arch = map_arch(code, cfg.default_arch);
      continue;
    }

    // --- nvcc host/linker pass-through --------------------------------------
    // nvcc's -Xcompiler <flag> forwards <flag> to the host compiler; under our
    // single-compiler model that just means passing <flag> straight to hipcc.
    if (arg == "-Xcompiler" || arg == "--compiler-options") {
      if (i + 1 < args.size()) passthrough.push_back(args[++i]);
      continue;
    }
    if (arg.rfind("-Xcompiler=", 0) == 0) {
      passthrough.push_back(arg.substr(11));
      continue;
    }
    // -Xlinker <flag>: clang understands -Xlinker directly; forward both tokens.
    if (arg == "-Xlinker") {
      passthrough.push_back(arg);
      if (i + 1 < args.size()) passthrough.push_back(args[++i]);
      continue;
    }

    if (ends_with(arg, ".cu")) have_cu_source = true;
    passthrough.push_back(arg);  // -o, -c, -I, -O2, -g, -D, -std=, sources, libs
  }

  std::vector<std::string> cmd;
  cmd.push_back(cfg.hipcc);

  if (have_cu_source) {
    cmd.push_back("-x");
    cmd.push_back("hip");
  }
  cmd.push_back("--offload-arch=" + offload_arch);

  // Our clean-room CUDA headers must precede any real CUDA install.
  cmd.push_back("-I" + cfg.include_dir);
  cmd.push_back("-D__CUDA_COMPAT__");

  for (const auto& a : passthrough) cmd.push_back(a);

  // Link the CUDA-runtime shim.
  cmd.push_back("-L" + cfg.lib_dir);
  cmd.push_back("-lcudart_compat");
  cmd.push_back("-Wl,-rpath," + cfg.lib_dir);

  return cmd;
}
