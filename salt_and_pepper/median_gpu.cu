#include <cuda_runtime.h>
#include <vector>


__device__ void sort9(unsigned char* a)
{
    for (int i = 0; i < 9; i++)
        for (int j = i + 1; j < 9; j++)
            if (a[j] < a[i])
            {
                unsigned char t = a[i];
                a[i] = a[j];
                a[j] = t;
            }
}


__global__ void medianKernel(cudaTextureObject_t tex,
                             unsigned char* output,
                             int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    unsigned char window[9];
    int k = 0;

    for (int dy = -1; dy <= 1; dy++)
    {
        for (int dx = -1; dx <= 1; dx++)
        {
            int xx = min(max(x + dx, 0), width - 1);
            int yy = min(max(y + dy, 0), height - 1);

            window[k++] = tex2D<unsigned char>(tex, xx, yy);
        }
    }

    sort9(window);

    output[y * width + x] = window[4];
}


void medianFilterGPU(const std::vector<unsigned char>& input,
                     std::vector<unsigned char>& output,
                     int width, int height,
                     float& timeMs)
{
    unsigned char* d_output;
    cudaArray* cuArray;

    cudaChannelFormatDesc channelDesc =
        cudaCreateChannelDesc<unsigned char>();

    cudaMallocArray(&cuArray, &channelDesc, width, height);

    cudaMemcpy2DToArray(cuArray, 0, 0,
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
    cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);

    cudaMalloc(&d_output, width * height);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    medianKernel<<<grid, block>>>(texObj, d_output, width, height);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&timeMs, start, stop);

    cudaMemcpy(output.data(), d_output,
               width * height,
               cudaMemcpyDeviceToHost);

    cudaDestroyTextureObject(texObj);
    cudaFreeArray(cuArray);
    cudaFree(d_output);
}
