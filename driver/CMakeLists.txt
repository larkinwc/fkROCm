# Resolve hipcc from the ROCm install for the driver to invoke at runtime.
find_program(FKROCM_HIPCC hipcc HINTS "${ROCM_PATH}/bin" "${ROCM_PATH}/llvm/bin")
if(NOT FKROCM_HIPCC)
  set(FKROCM_HIPCC "hipcc")  # fall back to PATH lookup at runtime
endif()

# Development-tree defaults. The shim lands in build/runtime by default; an installed
# driver would resolve these relative to its own location instead.
set(FKROCM_LIB_DIR "${CMAKE_BINARY_DIR}/runtime")
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/config.h.in
               ${CMAKE_CURRENT_BINARY_DIR}/config.h @ONLY)

# Pure, testable argument logic — no ROCm dependency.
add_library(driver_core STATIC driver_core.cpp)
target_include_directories(driver_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(cudacc cudacc.cpp)
target_include_directories(cudacc PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(cudacc PRIVATE driver_core)

# Host unit test — runs on any machine.
add_executable(driver_core_test driver_core_test.cpp)
target_link_libraries(driver_core_test PRIVATE driver_core)
add_test(NAME driver_core COMMAND driver_core_test)
set_tests_properties(driver_core PROPERTIES
  PASS_REGULAR_EXPRESSION "all checks passed"
)
