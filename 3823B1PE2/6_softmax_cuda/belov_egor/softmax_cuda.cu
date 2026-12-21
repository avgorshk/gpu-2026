#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstddef>
#include <memory>
#include <stdexcept>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template<bool Maximum>
__device__ float warpReduce(float value) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, value, mask);
        value = Maximum ? fmaxf(value, other) : value + other;
    }
    return value;
}

template<bool Maximum>
__device__ float blockReduce(float value) {
    __shared__ float partial[32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    value = warpReduce<Maximum>(value);
    if (blockDim.x == 32) return value;

    if (lane == 0) partial[warp] = value;
    __syncthreads();
    const float identity = Maximum ? -CUDART_INF_F : 0.0f;
    return warpReduce<Maximum>(lane < blockDim.x / 32 ? partial[lane] : identity);
}

template<int Threads, int Items>
__global__ void __launch_bounds__(Threads, 2) softmax(float* data, std::size_t columns) {
    float* row = data + blockIdx.x * columns;
    const unsigned int tid = threadIdx.x;
    float values[Items > 0 ? Items : 1];
    float maximum = -CUDART_INF_F;
    if constexpr (Items > 0) {
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const unsigned int j = tid + i * Threads;
            values[i] = j < columns ? row[j] : -CUDART_INF_F;
            maximum = fmaxf(maximum, values[i]);
        }
    } else {
        for (std::size_t j = tid; j < columns; j += Threads) {
            maximum = fmaxf(maximum, row[j]);
        }
    }
    maximum = blockReduce<true>(maximum);

    float sum = 0.0f;
    if constexpr (Items > 0) {
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            values[i] = __expf(values[i] - maximum);
            sum += values[i];
        }
    } else {
        for (std::size_t j = tid; j < columns; j += Threads) {
            const float value = __expf(row[j] - maximum);
            row[j] = value;
            sum += value;
        }
    }
    const float invSum = 1.0f / blockReduce<false>(sum);

    if constexpr (Items > 0) {
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const unsigned int j = tid + i * Threads;
            if (j < columns) row[j] = values[i] * invSum;
        }
    } else {
        for (std::size_t j = tid; j < columns; j += Threads) {
            row[j] *= invSum;
        }
    }
}

} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (input.empty() && row_count == 0) return {};
    if (row_count <= 0 || input.size() % row_count != 0) {
        throw std::invalid_argument("Invalid row count for softmax");
    }
    if (input.empty()) return {};

    const std::size_t columns = input.size() / row_count;
    const std::size_t bytes = input.size() * sizeof(float);
    float* data;
    check(cudaMalloc(&data, bytes));
    std::unique_ptr<float, decltype(&cudaFree)> storage(data, cudaFree);
    check(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));

    if (columns <= 128) {
        softmax<32, 4><<<row_count, 32>>>(data, columns);
    } else if (columns <= 1024) {
        softmax<256, 4><<<row_count, 256>>>(data, columns);
    } else if (columns <= 4096) {
        softmax<256, 16><<<row_count, 256>>>(data, columns);
    } else if (columns <= 16384) {
        softmax<512, 32><<<row_count, 512>>>(data, columns);
    } else {
        softmax<512, 0><<<row_count, 512>>>(data, columns);
    }
    check(cudaGetLastError());

    std::vector<float> output(input.size());
    check(cudaMemcpy(output.data(), data, bytes, cudaMemcpyDeviceToHost));
    return output;
}
