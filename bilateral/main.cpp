#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include "EasyBMP.h"


void bilateralFilterCPU(
    const std::vector<unsigned char>& input,
    std::vector<unsigned char>& output,
    int width,
    int height,
    int radius,
    float sigma_d,
    float sigma_r)
{
    auto gaussian =
        [](float x, float sigma)
    {
        return std::exp(
            -(x * x) /
            (2.0f * sigma * sigma));
    };

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            float center =
                input[y * width + x];

            float sum = 0.0f;
            float norm = 0.0f;

            for (int dy = -radius; dy <= radius; dy++)
            {
                for (int dx = -radius; dx <= radius; dx++)
                {
                    int xx =
                        std::min(
                            std::max(x + dx, 0),
                            width - 1);

                    int yy =
                        std::min(
                            std::max(y + dy, 0),
                            height - 1);

                    float value =
                        input[yy * width + xx];

                    float spatial =
                        gaussian(
                            std::sqrt(
                                (float)(dx * dx + dy * dy)),
                            sigma_d);

                    float range =
                        gaussian(
                            value - center,
                            sigma_r);

                    float weight =
                        spatial * range;

                    sum += value * weight;
                    norm += weight;
                }
            }

            output[y * width + x] =
                (unsigned char)(sum / norm);
        }
    }
}


extern void bilateralFilterGPU(
    const std::vector<unsigned char>& input,
    std::vector<unsigned char>& output,
    int width,
    int height,
    int radius,
    float sigma_d,
    float sigma_r,
    float& timeMs);


double computeRMSE(
    const std::vector<unsigned char>& a,
    const std::vector<unsigned char>& b)
{
    double sum = 0.0;
    int N = a.size();

    for (int i = 0; i < N; i++)
    {
        double diff =
            (double)a[i] - (double)b[i];

        sum += diff * diff;
    }

    return std::sqrt(sum / N);
}


int main()
{
    BMP image;

    image.ReadFromFile(
        "../../bilateral/imgs/lena_original.bmp");

    int width = image.TellWidth();
    int height = image.TellHeight();

    std::vector<unsigned char>
        gray(width * height);

    std::vector<unsigned char>
        cpu_out(width * height);

    std::vector<unsigned char>
        gpu_out(width * height);

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            RGBApixel p =
                image.GetPixel(x, y);

            gray[y * width + x] =
                (p.Red + p.Green + p.Blue) / 3;
        }
    }

    int radius = 15;
    float sigma_d = 15.0f;
    float sigma_r = 150.0f;

    // CPU
    auto start =
        std::chrono::high_resolution_clock::now();

    bilateralFilterCPU(
        gray,
        cpu_out,
        width,
        height,
        radius,
        sigma_d,
        sigma_r);

    auto end =
        std::chrono::high_resolution_clock::now();

    double cpuTime =
        std::chrono::duration<double,
        std::milli>(end - start).count();

    // GPU
    float gpuTime;

    bilateralFilterGPU(
        gray,
        gpu_out,
        width,
        height,
        radius,
        sigma_d,
        sigma_r,
        gpuTime);

    double speedup =
        cpuTime / gpuTime;

    double rmse_cpu =
        computeRMSE(gray, cpu_out);

    double rmse_gpu =
        computeRMSE(gray, gpu_out);

    double rmse_cpu_gpu =
        computeRMSE(cpu_out, gpu_out);

    // output
    std::cout << "CPU time: "
              << cpuTime
              << " ms\n";

    std::cout << "GPU time: "
              << gpuTime
              << " ms\n";

    std::cout << "Speedup: "
              << speedup
              << "x\n\n";

    std::cout << "RMSE (original vs CPU): "
              << rmse_cpu
              << "\n";

    std::cout << "RMSE (original vs GPU): "
              << rmse_gpu
              << "\n";

    std::cout << "RMSE (CPU vs GPU): "
              << rmse_cpu_gpu
              << "\n";

    // save CPU
    BMP out_cpu;
    out_cpu.SetSize(width, height);

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            RGBApixel p;

            p.Red =
            p.Green =
            p.Blue =
                cpu_out[y * width + x];

            p.Alpha = 0;

            out_cpu.SetPixel(x, y, p);
        }
    }

    out_cpu.WriteToFile(
        "../../bilateral/imgs/lena_cpu.bmp");

    // save GPU
    BMP out_gpu;
    out_gpu.SetSize(width, height);

    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            RGBApixel p;

            p.Red =
            p.Green =
            p.Blue =
                gpu_out[y * width + x];

            p.Alpha = 0;

            out_gpu.SetPixel(x, y, p);
        }
    }

    out_gpu.WriteToFile(
        "../../bilateral/imgs/lena_gpu.bmp");

    return 0;
}
