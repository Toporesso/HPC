#include "matrix_cpu.h"
#include <cmath>

Matrix multiplyCPU(const Matrix& A, const Matrix& B)
{
    int n = A.size();
    int m = B[0].size();
    int k = B.size();

    Matrix C(n, std::vector<float>(m, 0.0f));

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j)
            for (int t = 0; t < k; ++t)
                C[i][j] += A[i][t] * B[t][j];

    return C;
}

bool compareMatrices(const Matrix& A, const Matrix& B, float eps)
{
    if (A.size() != B.size() || A[0].size() != B[0].size())
        return false;

    for (size_t i = 0; i < A.size(); ++i)
        for (size_t j = 0; j < A[0].size(); ++j)
            if (std::fabs(A[i][j] - B[i][j]) > eps)
                return false;

    return true;
}