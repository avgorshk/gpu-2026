#include "gelu_cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

struct DeviceBuffer {
    float* data = nullptr;
    std::size_t capacity = 0;
    int device = -1;

    float* reserve(std::size_t count) {
        int current;
        check(cudaGetDevice(&current));
        if (current != device || count > capacity) {
            if (data) {
                check(cudaFree(data));
                data = nullptr;
                capacity = 0;
            }
            check(cudaMalloc(&data, count * sizeof(float)));
            capacity = count;
            device = current;
        }
        return data;
    }

    ~DeviceBuffer() {
        if (data) cudaFree(data);
    }
};

__global__ void gelu(float* data, std::size_t count) {
    const std::size_t stride = blockDim.x * gridDim.x;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const float x = data[i];
        const float z = 1.5957691216f * x * fmaf(0.044715f * x, x, 1.0f);
        data[i] = x / (1.0f + __expf(-z));
    }
}

} // namespace

std::vector<float> GeluCUDA(const std::vector<float>& input) {
    if (input.empty()) return {};

    static thread_local DeviceBuffer buffer;
    float* data = buffer.reserve(input.size());
    const std::size_t bytes = input.size() * sizeof(float);
    check(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));

    constexpr int threads = 256;
    const int blocks = std::min<std::size_t>((input.size() + threads - 1) / threads, 4096);
    gelu<<<blocks, threads>>>(data, input.size());
    check(cudaGetLastError());

    std::vector<float> output(input.size());
    check(cudaMemcpy(output.data(), data, bytes, cudaMemcpyDeviceToHost));
    return output;
}
