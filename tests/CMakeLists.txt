cmake_minimum_required(VERSION 3.16)

include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
)
FetchContent_MakeAvailable(googletest)

add_executable(metaopt_tests
    test_core.cpp
    test_ga.cpp
    test_pso.cpp
    test_sa.cpp
    test_de.cpp
)
target_link_libraries(metaopt_tests PRIVATE metaopt GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(metaopt_tests)
