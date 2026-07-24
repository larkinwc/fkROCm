cmake_minimum_required(VERSION 3.21)
project(fkrocm_cuda_compat LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "" FORCE)
endif()

enable_testing()

# ROCm / HIP discovery. Allow override via -DROCM_PATH= or the ROCM_PATH env var.
if(NOT DEFINED ROCM_PATH)
  if(DEFINED ENV{ROCM_PATH})
    set(ROCM_PATH $ENV{ROCM_PATH})
  else()
    set(ROCM_PATH "/opt/rocm")
  endif()
endif()
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

# HIP is OPTIONAL: without it we still build and test the host-only components
# (the cudacc driver logic). The runtime shim and on-device tests need HIP.
find_package(hip QUIET)
if(hip_FOUND)
  set(FKROCM_HAVE_HIP ON)
  message(STATUS "HIP found: building runtime shim and on-device tests.")
else()
  set(FKROCM_HAVE_HIP OFF)
  message(STATUS "HIP NOT found: building host-only components "
                 "(driver + unit tests). Runtime and device tests skipped.")
endif()

# Default target GPU. gfx900 is the correctness test bed.
set(FKROCM_DEFAULT_ARCH "gfx900" CACHE STRING "Default --offload-arch for the driver")

# Path to the CUDA-compat compatibility headers (used by the driver).
set(FKROCM_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/include/cuda")

add_subdirectory(driver)
add_subdirectory(runtime)   # builds host-only last-error lib+test always; shim if HIP
add_subdirectory(harness)   # host-only differential comparator + loader
add_subdirectory(tests)     # on-device acceptance tests (HIP-gated internally)
