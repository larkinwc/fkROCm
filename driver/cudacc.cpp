// cudacc — an nvcc-compatible front-end.
//
// Thin wrapper: turn nvcc-style args into a hipcc command line (see driver_core)
// and exec it. All the interesting, testable logic lives in build_command().
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <string>
#include <vector>

#include "config.h"
#include "driver_core.h"

namespace {
int run(const std::vector<std::string>& argv) {
  std::vector<char*> c;
  c.reserve(argv.size() + 1);
  for (const auto& a : argv) c.push_back(const_cast<char*>(a.c_str()));
  c.push_back(nullptr);

  pid_t pid = fork();
  if (pid < 0) {
    std::perror("cudacc: fork");
    return 1;
  }
  if (pid == 0) {
    execvp(c[0], c.data());
    std::perror("cudacc: exec hipcc");
    _exit(127);
  }
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) {
    std::perror("cudacc: waitpid");
    return 1;
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);

  bool verbose = false;
  for (const auto& a : args)
    if (a == "-v" || a == "--verbose") verbose = true;

  const DriverConfig cfg{FKROCM_HIPCC, FKROCM_INCLUDE_DIR, FKROCM_LIB_DIR,
                         FKROCM_DEFAULT_ARCH};
  const std::vector<std::string> cmd = build_command(args, cfg);

  if (verbose) {
    std::fprintf(stderr, "cudacc: ");
    for (const auto& a : cmd) std::fprintf(stderr, "%s ", a.c_str());
    std::fprintf(stderr, "\n");
  }

  return run(cmd);
}
