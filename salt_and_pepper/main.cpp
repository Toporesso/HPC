#include <iostream>
#include <vector>
#include "EasyBMP.h"
#include <chrono>


static void sort9(unsigned char* a)
{
    for (int i = 0; i < 9; i++)
        for (int j = i + 1; j < 9; j++)
            if (a[j] < a[i])
                std::swap(a[i], a[j]);
}


void medianFilterCPU(const std::vector<unsigned char>& input,
                     std::vector<unsigned char>& output,
                     int width, int height)
{
    for (int y = 0; y < height; y++)
    {
        for (int x = 0; x < width; x++)
        {
            unsigned char window[9];
            int k = 0;

            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    int xx = std::min(std::max(x + dx, 0), width - 1);
                    int yy = std::min(std::max(y + dy, 0), height - 1);

                    window[k++] = input[yy * width + xx];
                }
            }

            sort9(window);
            output[y * width + x] = window[4];
        }
    }
}


extern void medianFilterGPU(
    const std::vector<unsigned char>& input,
    std::vector<unsigned char>& output,
    int width, int height,
    float& timeMs);


double computeRMSE(const std::vector<unsigned char>& a,
                   const std::vector<unsigned char>& b)
{
    double sum = 0.0;
    int N = a.size();

    for (int i = 0; i < N; i++)
    {
        double diff = (double)a[i] - (double)b[i];
        sum += diff * diff;
    }

    return std::sqrt(sum / N);
}


int main()
{
    BMP original, noisy;

    original.ReadFromFile("../../salt_and_pepper/imgs/lena_original.bmp");
    noisy.ReadFromFile("../../salt_and_pepper/imgs/lena_noisy.bmp");

    int width = original.TellWidth();
    int height = original.TellHeight();

    std::vector<unsigned char> gray_original(width * height);
    std::vector<unsigned char> gray_noisy(width * height);
    std::vector<unsigned char> cpu_out(width * height);
    std::vector<unsigned char> gpu_out(width * height);

    // grayscale
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            RGBApixel p_o = original.GetPixel(x, y);
            gray_original[y * width + x] = (p_o.Red + p_o.Green + p_o.Blue) / 3;

            RGBApixel p_n = noisy.GetPixel(x, y);
            gray_noisy[y * width + x] = (p_n.Red + p_n.Green + p_n.Blue) / 3;
        }

    // ================= CPU =================
    auto start = std::chrono::high_resolution_clock::now();
    medianFilterCPU(gray_noisy, cpu_out, width, height);
    auto end = std::chrono::high_resolution_clock::now();

    double cpuTime =
        std::chrono::duration<double, std::milli>(end - start).count();

    // ================= GPU =================
    float gpuTime;
    medianFilterGPU(gray_noisy, gpu_out, width, height, gpuTime);

    // ================= SPEEDUP =================
    double speedup = cpuTime / gpuTime;

    // ================= RMSE =================
    double rmse_noisy = computeRMSE(gray_original, gray_noisy);
    double rmse_cpu = computeRMSE(gray_original, cpu_out);
    double rmse_gpu = computeRMSE(gray_original, gpu_out);
    double rmse_cpu_gpu = computeRMSE(cpu_out, gpu_out);

    // ================= OUTPUT =================
    std::cout << "CPU time: " << cpuTime << " ms\n";
    std::cout << "GPU time: " << gpuTime << " ms\n";
    std::cout << "Speedup: " << speedup << "x\n\n";

    std::cout << "RMSE (original vs noisy): " << rmse_noisy << "\n";
    std::cout << "RMSE (original vs CPU): " << rmse_cpu << "\n";
    std::cout << "RMSE (original vs GPU): " << rmse_gpu << "\n";
    std::cout << "RMSE (CPU vs GPU): " << rmse_cpu_gpu << "\n";

    // ================= SAVE CPU RESULT =================
    BMP out_cpu;
    out_cpu.SetSize(width, height);

    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            RGBApixel p;
            p.Red = p.Green = p.Blue = cpu_out[y * width + x];
            p.Alpha = 0;
            out_cpu.SetPixel(x, y, p);
        }

    out_cpu.WriteToFile("../../salt_and_pepper/imgs/lena_cpu.bmp");

    // ================= SAVE GPU RESULT =================
    BMP out_gpu;
    out_gpu.SetSize(width, height);

    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            RGBApixel p;
            p.Red = p.Green = p.Blue = gpu_out[y * width + x];
            p.Alpha = 0;
            out_gpu.SetPixel(x, y, p);
        }

    out_gpu.WriteToFile("../../salt_and_pepper/imgs/lena_gpu.bmp");

    return 0;
}