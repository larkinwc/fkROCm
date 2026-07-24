# On-device acceptance tests: compiled *through* the cudacc driver, then run on
# hardware. These require HIP; the host-only unit tests live under driver/, runtime/
# and harness/.
if(NOT FKROCM_HAVE_HIP)
  return()
endif()

# Compile a .cu through cudacc and register the resulting binary as a ctest.
function(add_cuda_acceptance_test name src)
  set(bin ${CMAKE_CURRENT_BINARY_DIR}/${name})
  add_custom_command(
    OUTPUT ${bin}
    COMMAND $<TARGET_FILE:cudacc> ${src} -o ${bin}
    DEPENDS cudacc cudart_compat ${src}
    COMMENT "cudacc: compiling ${name}"
    VERBATIM
  )
  add_custom_target(build_${name} ALL DEPENDS ${bin})
  add_test(NAME ${name} COMMAND ${bin})
  set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "PASSED")
endfunction()

add_cuda_acceptance_test(vectorAdd ${CMAKE_CURRENT_SOURCE_DIR}/reference/vectorAdd/vectorAdd.cu)
add_cuda_acceptance_test(reduction ${CMAKE_CURRENT_SOURCE_DIR}/reference/reduction/reduction.cu)
