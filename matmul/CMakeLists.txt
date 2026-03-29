add_executable(matmul
        main.cpp
        matrix_cpu.cpp
        matrix_gpu.cu
)

set_target_properties(matmul PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES native
)