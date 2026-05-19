#include <cuda_runtime.h>
#include <vector>


__device__ float gaussian(float x, float sigma)
{
    return expf(-(x * x) / (2.0f * sigma * sigma));
}


__global__ void bilateralKernel(
                cudaTextureObject_t tex,
                unsigned char* output,
                int width,
                int height,
                int radius,
                float sigma_d,
                float sigma_r)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float center =
        tex2D<unsigned char>(tex, x, y);

    float sum = 0.0f;
    float norm = 0.0f;

    for (int dy = -radius; dy <= radius; dy++)
    {
        for (int dx = -radius; dx <= radius; dx++)
        {
            int xx = min(max(x + dx, 0), width - 1);
            int yy = min(max(y + dy, 0), height - 1);

            float value =
                tex2D<unsigned char>(tex, xx, yy);

            float spatial =
                gaussian(sqrtf((float)(dx * dx + dy * dy)),
                         sigma_d);

            float range =
                gaussian(value - center,
                         sigma_r);

            float weight = spatial * range;

            sum += value * weight;
            norm += weight;
        }
    }

    output[y * width + x] =
        (unsigned char)(sum / norm);
}


void bilateralFilterGPU(
    const std::vector<unsigned char>& input,
    std::vector<unsigned char>& output,
    int width,
    int height,
    int radius,
    float sigma_d,
    float sigma_r,
    float& timeMs)
{
    unsigned char* d_output;
    cudaArray* cuArray;

    cudaChannelFormatDesc channelDesc =
        cudaCreateChannelDesc<unsigned char>();

    cudaMallocArray(&cuArray,
                    &channelDesc,
                    width,
                    height);

    cudaMemcpy2DToArray(cuArray,
                        0,
                        0,
                        input.data(),
                        width * sizeof(unsigned char),
                        width * sizeof(unsigned char),
                        height,
                        cudaMemcpyHostToDevice);

    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = cuArray;

    cudaTextureDesc texDesc{};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = false;

    cudaTextureObject_t texObj = 0;

    cudaCreateTextureObject(&texObj,
                            &resDesc,
                            &texDesc,
                            nullptr);

    cudaMalloc(&d_output,
               width * height);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16,
              (height + 15) / 16);

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    bilateralKernel<<<grid, block>>>(
        texObj,
        d_output,
        width,
        height,
        radius,
        sigma_d,
        sigma_r);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&timeMs,
                         start,
                         stop);

    cudaMemcpy(output.data(),
               d_output,
               width * height,
               cudaMemcpyDeviceToHost);

    cudaDestroyTextureObject(texObj);

    cudaFreeArray(cuArray);
    cudaFree(d_output);
}
