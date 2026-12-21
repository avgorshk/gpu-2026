#include "block_gemm_cuda.h"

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

constexpr int tile = 16;

__global__ void blockGemm(const float* __restrict__ a, const float* __restrict__ b,
                          float* __restrict__ c, int n) {
    __shared__ float tileA[tile][tile];
    __shared__ float tileB[tile][tile];
    __shared__ float tileC[tile][tile];
    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const std::size_t row = blockIdx.y * tile + y;
    const std::size_t col = blockIdx.x * tile + x;
    tileC[y][x] = 0.0f;

    for (std::size_t k = 0; k < static_cast<std::size_t>(n); k += tile) {
        tileA[y][x] = (row < n && k + x < n) ? a[row * n + k + x] : 0.0f;
        tileB[y][x] = (k + y < n && col < n) ? b[(k + y) * n + col] : 0.0f;
        __syncthreads();

        float sum = tileC[y][x];
        #pragma unroll
        for (int i = 0; i < tile; ++i) {
            sum = fmaf(tileA[y][i], tileB[i][x], sum);
        }
        tileC[y][x] = sum;
        __syncthreads();
    }

    if (row < n && col < n) c[row * n + col] = tileC[y][x];
}

} // namespace

std::vector<float> BlockGemmCUDA(const std::vector<float>& a,
                                 const std::vector<float>& b,
                                 int n) {
    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("Expected two n x n matrices");
    }
    if (n == 0) return {};

    const std::size_t bytes = a.size() * sizeof(float);
    float* da;
    check(cudaMalloc(&da, 3 * bytes));
    std::unique_ptr<float, decltype(&cudaFree)> storage(da, cudaFree);
    float* db = da + a.size();
    float* dc = db + a.size();
    check(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));

    const int count = (n + tile - 1) / tile;
    blockGemm<<<dim3(count, count), dim3(tile, tile)>>>(da, db, dc, n);
    check(cudaGetLastError());

    std::vector<float> output(a.size());
    check(cudaMemcpy(output.data(), dc, bytes, cudaMemcpyDeviceToHost));
    return output;
}
