cmake_minimum_required(VERSION 3.18)
project(metaopt
    VERSION 0.2.0
    DESCRIPTION "Header-only meta-heuristic optimization library with CUDA backend"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── Options ──────────────────────────────────────────────────────────────────
option(METAOPT_BUILD_TESTS      "Build unit tests"       ON)
option(METAOPT_BUILD_BENCHMARKS "Build benchmarks"       ON)
option(METAOPT_BUILD_EXAMPLES   "Build examples"         ON)
option(METAOPT_ENABLE_OPENMP    "Enable OpenMP"          ON)
option(METAOPT_ENABLE_CUDA      "Enable CUDA backend"    ON)

# ── Header-only interface library ────────────────────────────────────────────
add_library(metaopt INTERFACE)
target_include_directories(metaopt INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(METAOPT_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(metaopt INTERFACE OpenMP::OpenMP_CXX)
        target_compile_definitions(metaopt INTERFACE METAOPT_USE_OPENMP)
    endif()
endif()

# ── CUDA detection ───────────────────────────────────────────────────────────
if(METAOPT_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(METAOPT_HAS_CUDA TRUE)
        message(STATUS "CUDA enabled — ${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}")
    else()
        set(METAOPT_HAS_CUDA FALSE)
        message(STATUS "CUDA not found — building CPU-only")
    endif()
else()
    set(METAOPT_HAS_CUDA FALSE)
endif()

# ── Sub-projects ─────────────────────────────────────────────────────────────
if(METAOPT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(METAOPT_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(METAOPT_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
