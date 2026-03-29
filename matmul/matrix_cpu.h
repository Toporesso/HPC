#pragma once
#include <vector>

using Matrix = std::vector<std::vector<float>>;

Matrix multiplyCPU(const Matrix& A, const Matrix& B);
bool compareMatrices(const Matrix& A, const Matrix& B, float eps = 1e-3f);