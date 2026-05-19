add_executable(bilateral
        main.cpp
        EasyBMP.cpp
        bilateral_gpu.cu
)

set_target_properties(bilateral PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES native
)