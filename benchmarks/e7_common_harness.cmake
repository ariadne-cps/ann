# Opt-in local comparison only. Configure BOTH separate worktree builds with
# -DCMAKE_PROJECT_AriadneAnn_INCLUDE=<absolute path to this file>.
# The benchmark source is identical; all private headers and linked libraries
# are taken from the checkout being built. Do not edit the historical worktree.
if(CMAKE_VERSION VERSION_LESS 3.19)
    message(FATAL_ERROR "The E7 comparison hook requires CMake 3.19 or newer")
endif()
if(NOT CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    message(FATAL_ERROR "The E7 comparison hook requires a standalone ANN checkout")
endif()

function(ariadne_ann_e7_common_harness)
    if(NOT TARGET benchmark_engine)
        message(FATAL_ERROR "Expected standalone benchmark_engine target")
    endif()
    set_property(TARGET benchmark_engine PROPERTY SOURCES
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/benchmark_engine.cpp")
    target_include_directories(benchmark_engine PRIVATE "${CMAKE_SOURCE_DIR}/src")
endfunction()

cmake_language(DEFER CALL ariadne_ann_e7_common_harness)
