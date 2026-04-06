#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <numeric>
#include <cmath>

#include "vector_cpu.h"

extern double sumGPU(const std::vector<double>& v, float& kernelTime);

std::vector<double> generateVector(int N)
{
    std::mt19937 gen(0);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    std::vector<double> v(N);
    for (int i = 0; i < N; ++i)
        v[i] = dist(gen);

    return v;
}

double avg(const std::vector<double>& t)
{
    return std::accumulate(t.begin(), t.end(), 0.0) / t.size();
}

int main()
{
    std::vector<int> sizes = {1000, 5000, 10000, 50000, 100000, 500000, 1000000, 5000000, 10000000};
    const int runs = 5;

    for (int N : sizes)
    {
        std::cout << "Vector size: " << N << "\n";

        auto v = generateVector(N);

        // warmup GPU
        float kernelTimeMs = 0.0f;
        sumGPU(v, kernelTimeMs);

        std::vector<double> cpuTimes, gpuTimes, gpuKernelTimes;
        double cpuRes = 0, gpuRes = 0;

        for (int i = 0; i < runs; ++i)
        {
            auto start = std::chrono::high_resolution_clock::now();
            cpuRes = sumCPU(v);
            auto end = std::chrono::high_resolution_clock::now();
            cpuTimes.push_back(std::chrono::duration<double>(end - start).count());

            float kernelTimeMs = 0.0f;

            start = std::chrono::high_resolution_clock::now();
            gpuRes = sumGPU(v, kernelTimeMs);
            end = std::chrono::high_resolution_clock::now();

            gpuTimes.push_back(std::chrono::duration<double>(end - start).count());

            gpuKernelTimes.push_back(kernelTimeMs / 1000.0);
        }

        double cpuTime = avg(cpuTimes);
        double gpuTime = avg(gpuTimes);
        double gpuKernelTime = avg(gpuKernelTimes);

        std::cout << "CPU avg: " << cpuTime * 1000 << " ms\n";
        std::cout << "GPU total avg: " << gpuTime * 1000 << " ms\n";
        std::cout << "GPU kernel avg: " << gpuKernelTime * 1000 << " ms\n";

        // относительная ошибка
        bool ok = std::abs(cpuRes - gpuRes) / std::abs(cpuRes) < 1e-6;

        std::cout << "Correctness: " << (ok ? "OK" : "FAIL") << "\n";
        std::cout << "Speedup total: " << cpuTime / gpuTime << "x\n";
        std::cout << "Speedup kernel: " << cpuTime / gpuKernelTime << "x\n\n";
    }
}