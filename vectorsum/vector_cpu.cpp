#include "vector_cpu.h"

double sumCPU(const std::vector<double>& v)
{
    double sum = 0.0;
    for (double x : v)
        sum += x;
    return sum;
}
