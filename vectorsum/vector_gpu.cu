#include <cuda_runtime.h>
#include <vector>

__global__ void reduceKernel(double* input, double* output, int N)
{
    __shared__ double shared[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    double x = (i < N) ? input[i] : 0.0;
    shared[tid] = x;

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
            shared[tid] += shared[tid + s];

        __syncthreads();
    }

    if (tid == 0)
        output[blockIdx.x] = shared[0];
}

double sumGPU(const std::vector<double>& v, float& kernelTime)
{
    int N = v.size();

    double *d_input, *d_output;

    int blockSize = 256;
    int gridSize = (N + blockSize - 1) / blockSize;

    cudaMalloc(&d_input, N * sizeof(double));
    cudaMalloc(&d_output, gridSize * sizeof(double));

    cudaMemcpy(d_input, v.data(), N * sizeof(double), cudaMemcpyHostToDevice);

    // ⏱ CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    reduceKernel<<<gridSize, blockSize>>>(d_input, d_output, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&kernelTime, start, stop); // в миллисекундах

    std::vector<double> partial(gridSize);
    cudaMemcpy(partial.data(), d_output, gridSize * sizeof(double), cudaMemcpyDeviceToHost);

    double sum = 0.0;
    for (double x : partial)
        sum += x;

    cudaFree(d_input);
    cudaFree(d_output);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return sum;
}
