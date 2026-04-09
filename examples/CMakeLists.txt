cmake_minimum_required(VERSION 3.16)
add_executable(neuroevolution neuroevolution.cpp)
target_link_libraries(neuroevolution PRIVATE metaopt)

if(METAOPT_HAS_CUDA)
    add_executable(cuda_neuroevolution cuda_neuroevolution.cu)
    target_include_directories(cuda_neuroevolution PRIVATE
        ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(cuda_neuroevolution PRIVATE metaopt)
    set_target_properties(cuda_neuroevolution PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES "native"
    )
endif()
