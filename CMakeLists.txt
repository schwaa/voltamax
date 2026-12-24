cmake_minimum_required(VERSION 3.28)

# Emit native Volta machine code, not PTX for driver JIT compilation.
set(CMAKE_CUDA_ARCHITECTURES 70-real CACHE STRING "CUDA target architectures")
project(VoltaMax LANGUAGES CXX CUDA)

find_package(CUDAToolkit 12.9 REQUIRED)
if(NOT CMAKE_CUDA_COMPILER_VERSION MATCHES "^12\\.9\\." OR
   NOT CUDAToolkit_VERSION MATCHES "^12\\.9\\.")
    message(FATAL_ERROR "VoltaMax requires the CUDA 12.9 compiler and toolkit")
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(cuda_smoke tests/cuda_smoke.cu)
    set_target_properties(cuda_smoke PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    add_test(NAME cuda_sm70 COMMAND cuda_smoke)
endif()
