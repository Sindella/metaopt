cmake_minimum_required(VERSION 3.16)
add_executable(run_benchmarks benchmark_all.cpp)
target_link_libraries(run_benchmarks PRIVATE metaopt)

if(METAOPT_HAS_CUDA)
    add_executable(cuda_benchmark cuda_benchmark.cu)
    target_include_directories(cuda_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(cuda_benchmark PRIVATE metaopt)
    set_target_properties(cuda_benchmark PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES "native"
    )
endif()
