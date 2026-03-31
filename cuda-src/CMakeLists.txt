cmake_minimum_required(VERSION 3.18)
project(cuda_vec_search CUDA CXX)

set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CXX_STANDARD 14)

# Find Python and pybind11 for the extension module
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 CONFIG REQUIRED)

# ── Native pybind11 extension ──────────────────────────────────────────────────
pybind11_add_module(cuda_vec_search
    ../python-api/bindings.cpp
    cosine_sim.cu
    batched_search.cu
)

target_include_directories(cuda_vec_search PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

set_target_properties(cuda_vec_search PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "70;80;86;89;90"   # V100, A100, RTX 30xx/40xx
)

# ── Standalone test binary ─────────────────────────────────────────────────────
add_executable(vec_search_test test_main.cu cosine_sim.cu batched_search.cu)
target_include_directories(vec_search_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(vec_search_test PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES "70;80;86;89;90"
)
