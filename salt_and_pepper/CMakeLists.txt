add_executable(salt_and_pepper
        main.cpp
        EasyBMP.cpp
        median_gpu.cu
)

set_target_properties(salt_and_pepper PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES native
)