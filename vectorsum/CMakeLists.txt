add_executable(vectorsum
        main.cpp
        vector_cpu.cpp
        vector_gpu.cu
)

set_target_properties(vectorsum PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES native
)