#include "naive_gemm_cuda.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <stdexcept>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template<int Rows>
__global__ void naiveGemm(const float* __restrict__ a, const float* __restrict__ b,
                          float* __restrict__ c, int n) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * (blockDim.y * Rows) + threadIdx.y;
    if (col >= n || row >= n) return;

    const std::size_t offset = static_cast<std::size_t>(row) * n;
    const std::size_t step = static_cast<std::size_t>(blockDim.y) * n;
    float sums[Rows] = {};
    #pragma unroll 8
    for (int k = 0; k < n; ++k) {
        const float value = b[static_cast<std::size_t>(k) * n + col];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            sums[r] = fmaf(a[offset + r * step + k], value, sums[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        c[offset + r * step + col] = sums[r];
    }
}

} // namespace

std::vector<float> NaiveGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("Expected two n x n matrices");
    }
    if (n == 0) return {};

    // A, B and C occupy consecutive regions of one allocation.
    const std::size_t bytes = a.size() * sizeof(float);
    float* da;
    check(cudaMalloc(&da, 3 * bytes));
    std::unique_ptr<float, decltype(&cudaFree)> storage(da, cudaFree);
    float* db = da + a.size();
    float* dc = db + a.size();
    check(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));

    const dim3 threads(32, 8);
    if (n % 32 == 0) {
        naiveGemm<4><<<dim3(n / 32, n / 32), threads>>>(da, db, dc, n);
    } else {
        const dim3 grid((n + 31) / 32, (n + 7) / 8);
        naiveGemm<1><<<grid, threads>>>(da, db, dc, n);
    }
    check(cudaGetLastError());

    std::vector<float> output(a.size());
    check(cudaMemcpy(output.data(), dc, bytes, cudaMemcpyDeviceToHost));
    return output;
}
