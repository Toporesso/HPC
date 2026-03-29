#include <iostream>
#include <vector>
#include <chrono>
#include <random>

#include "matrix_cpu.h"

extern "C" void multiplyGPU(
        const std::vector<float>& A,
        const std::vector<float>& B,
        std::vector<float>& C,
        int N);

Matrix generateMatrix(int N)
{
    std::mt19937 gen(0);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Matrix M(N, std::vector<float>(N));

    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            M[i][j] = dist(gen);

    return M;
}

std::vector<float> flatten(const Matrix& M)
{
    int N = M.size();
    std::vector<float> out(N * N);

    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            out[i * N + j] = M[i][j];

    return out;
}

Matrix unflatten(const std::vector<float>& v, int N)
{
    Matrix M(N, std::vector<float>(N));
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            M[i][j] = v[i * N + j];

    return M;
}

int main()
{
    std::vector<int> sizes = {100, 200, 500, 1000, 2000};

    for (int N : sizes) {
        std::cout << "Matrix size: " << N << "x" << N << "\n";

        Matrix A = generateMatrix(N);
        Matrix B = generateMatrix(N);

        // CPU
        auto start = std::chrono::high_resolution_clock::now();
        Matrix C_cpu = multiplyCPU(A, B);
        auto end = std::chrono::high_resolution_clock::now();

        double cpuTime = std::chrono::duration<double>(end - start).count();
        std::cout << "CPU time: " << cpuTime << " sec\n";

        // GPU
        std::vector<float> A_flat = flatten(A);
        std::vector<float> B_flat = flatten(B);
        std::vector<float> C_flat(N * N);

        start = std::chrono::high_resolution_clock::now();
        multiplyGPU(A_flat, B_flat, C_flat, N);
        end = std::chrono::high_resolution_clock::now();

        double gpuTime = std::chrono::duration<double>(end - start).count();
        std::cout << "GPU time: " << gpuTime << " sec\n";

        Matrix C_gpu = unflatten(C_flat, N);

        bool ok = compareMatrices(C_cpu, C_gpu);
        std::cout << "Correctness: " << (ok ? "OK" : "FAILED") << "\n";

        std::cout << "Speedup: " << cpuTime / gpuTime << "x\n\n";
    }
}