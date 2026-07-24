# Pure, HIP-free logic — always built and unit-tested on any host.
add_library(fkrocm_last_error STATIC last_error.cpp)
target_include_directories(fkrocm_last_error PUBLIC
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(last_error_test last_error_test.cpp)
target_link_libraries(last_error_test PRIVATE fkrocm_last_error)
add_test(NAME last_error COMMAND last_error_test)
set_tests_properties(last_error PROPERTIES PASS_REGULAR_EXPRESSION "all checks passed")

# HIP-dependent: the runtime shim and the error-translation test. Built only when
# ROCm/HIP is present (i.e. on the gfx900 box).
if(FKROCM_HAVE_HIP)
  add_library(cudart_compat SHARED
    cudart.cpp
    error_translation.cpp
  )
  set_target_properties(cudart_compat PROPERTIES
    OUTPUT_NAME cudart_compat
    POSITION_INDEPENDENT_CODE ON
  )
  target_include_directories(cudart_compat
    PUBLIC  ${CMAKE_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(cudart_compat PUBLIC hip::host PRIVATE fkrocm_last_error)

  add_executable(error_translation_test
    error_translation_test.cpp
    error_translation.cpp
  )
  target_include_directories(error_translation_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(error_translation_test PRIVATE hip::host)
  add_test(NAME error_translation COMMAND error_translation_test)
  set_tests_properties(error_translation PROPERTIES
    PASS_REGULAR_EXPRESSION "all checks passed")
endif()
