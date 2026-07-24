# Differential test harness. Pure host code — always built, always tested.
add_library(fkrocm_harness STATIC
  compare.cpp
  api_table.cpp
)
target_include_directories(fkrocm_harness PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(fkrocm_harness PUBLIC ${CMAKE_DL_LIBS})

add_executable(compare_test compare_test.cpp)
target_link_libraries(compare_test PRIVATE fkrocm_harness)
add_test(NAME compare COMMAND compare_test)
set_tests_properties(compare PROPERTIES PASS_REGULAR_EXPRESSION "all checks passed")
