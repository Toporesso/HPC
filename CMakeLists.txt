cmake_minimum_required(VERSION 3.24)
project(HPC LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

enable_language(CUDA)

add_subdirectory(matmul)
add_subdirectory(vectorsum)
add_subdirectory(salt_and_pepper)
add_subdirectory(bilateral)
