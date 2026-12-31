# Benchmarks are registered by setup_standalone_project via Benchmarking.
# The installed ANN library does not depend on the benchmark framework.
add_executable(benchmark_optimizers benchmark_optimizers.cpp)
target_link_libraries(benchmark_optimizers PRIVATE
    ariadne-ann ann ariadne-benchmarking)
add_dependencies(benchmarks benchmark_optimizers)

add_executable(benchmark_engine benchmark_engine.cpp)
target_include_directories(benchmark_engine PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(benchmark_engine PRIVATE ariadne-ann ann ariadne-benchmarking)
add_dependencies(benchmarks benchmark_engine)

add_executable(benchmark_dense_kernels benchmark_dense_kernels.cpp)
target_link_libraries(benchmark_dense_kernels PRIVATE ariadne-ann ann ariadne-benchmarking)
add_dependencies(benchmarks benchmark_dense_kernels)

add_executable(benchmark_packed_affine benchmark_packed_affine.cpp)
target_link_libraries(benchmark_packed_affine PRIVATE ariadne-ann ann ariadne-benchmarking)
add_dependencies(benchmarks benchmark_packed_affine)
