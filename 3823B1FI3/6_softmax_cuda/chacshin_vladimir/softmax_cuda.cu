#include "softmax_cuda.h"
#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>
#include <stdexcept>

namespace {

constexpr int kBlock = 256;

constexpr int kCacheLimit = 32 * 1024;

template <typename Chunk>
struct ChunkIO;

template <>
struct ChunkIO<float> {
    static __device__ __forceinline__ void load(const float* ptr, float* v) {
        v[0] = *ptr;
    }

    static __device__ __forceinline__ void store(float* ptr, const float* v) {
        *ptr = v[0];
    }
};

template <>
struct ChunkIO<float4> {
    static __device__ __forceinline__ void load(const float4* ptr, float* v) {
        const float4 value = *ptr;
        v[0] = value.x;
        v[1] = value.y;
        v[2] = value.z;
        v[3] = value.w;
    }

    static __device__ __forceinline__ void store(float4* ptr, const float* v) {
        *ptr = make_float4(v[0], v[1], v[2], v[3]);
    }
};

__device__ __forceinline__ float warp_reduce_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float block_reduce_max(float value, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_count = (blockDim.x + 31) >> 5;

    __syncthreads();
    value = warp_reduce_max(value);
    if (lane == 0) {
        smem[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = (lane < warp_count) ? smem[lane] : -FLT_MAX;
        value = warp_reduce_max(value);
        if (lane == 0) {
            smem[0] = value;
        }
    }
    __syncthreads();

    return smem[0];
}

__device__ __forceinline__ float block_reduce_sum(float value, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_count = (blockDim.x + 31) >> 5;

    __syncthreads();
    value = warp_reduce_sum(value);
    if (lane == 0) {
        smem[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = (lane < warp_count) ? smem[lane] : 0.0f;
        value = warp_reduce_sum(value);
        if (lane == 0) {
            smem[0] = value;
        }
    }
    __syncthreads();

    return smem[0];
}

template <typename Chunk, bool kCache>
__global__ void softmax_rows_kernel(const Chunk* __restrict__ input,
                                    Chunk* __restrict__ output,
                                    int chunks_per_row) {
    constexpr int kLanes = sizeof(Chunk) / sizeof(float);

    __shared__ float s_max[32];
    __shared__ float s_sum[32];
    extern __shared__ float s_cache[];

    const int row = blockIdx.x;
    const long long row_offset = static_cast<long long>(row) * chunks_per_row;
    const Chunk* row_in = input + row_offset;
    Chunk* row_out = output + row_offset;

    float lane_max[kLanes];
#pragma unroll
    for (int l = 0; l < kLanes; ++l) {
        lane_max[l] = -FLT_MAX;
    }

    for (int i = threadIdx.x; i < chunks_per_row; i += blockDim.x) {
        float v[kLanes];
        ChunkIO<Chunk>::load(row_in + i, v);
#pragma unroll
        for (int l = 0; l < kLanes; ++l) {
            lane_max[l] = fmaxf(lane_max[l], v[l]);
        }
    }

    float local_max = lane_max[0];
#pragma unroll
    for (int l = 1; l < kLanes; ++l) {
        local_max = fmaxf(local_max, lane_max[l]);
    }
    const float row_max = block_reduce_max(local_max, s_max);

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < chunks_per_row; i += blockDim.x) {
        float v[kLanes];
        ChunkIO<Chunk>::load(row_in + i, v);
#pragma unroll
        for (int l = 0; l < kLanes; ++l) {
            v[l] = __expf(v[l] - row_max);
            local_sum += v[l];
        }
        if (kCache) {
#pragma unroll
            for (int l = 0; l < kLanes; ++l) {
                s_cache[i * kLanes + l] = v[l];
            }
        }
    }
    const float inv_sum = 1.0f / block_reduce_sum(local_sum, s_sum);

    for (int i = threadIdx.x; i < chunks_per_row; i += blockDim.x) {
        float v[kLanes];
        if (kCache) {
#pragma unroll
            for (int l = 0; l < kLanes; ++l) {
                v[l] = s_cache[i * kLanes + l];
            }
        } else {
            ChunkIO<Chunk>::load(row_in + i, v);
#pragma unroll
            for (int l = 0; l < kLanes; ++l) {
                v[l] = __expf(v[l] - row_max);
            }
        }
#pragma unroll
        for (int l = 0; l < kLanes; ++l) {
            v[l] *= inv_sum;
        }
        ChunkIO<Chunk>::store(row_out + i, v);
    }
}

float* g_device_in = nullptr;
float* g_device_out = nullptr;
size_t g_device_capacity = 0;
cudaStream_t g_stream = nullptr;

void ensure_device_buffers(size_t bytes) {
    if (g_stream == nullptr) {
        cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking);
    }
    if (g_device_capacity >= bytes) {
        return;
    }
    if (g_device_in != nullptr) {
        cudaFree(g_device_in);
        g_device_in = nullptr;
    }
    if (g_device_out != nullptr) {
        cudaFree(g_device_out);
        g_device_out = nullptr;
    }
    cudaMalloc(&g_device_in, bytes);
    cudaMalloc(&g_device_out, bytes);
    g_device_capacity = bytes;
}

}

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    const int total = static_cast<int>(input.size());
    if (row_count <= 0 || total % row_count != 0) {
        throw std::runtime_error("SoftmaxCUDA: input size must be divisible by row_count");
    }

    const int row_size = total / row_count;
    const size_t bytes = static_cast<size_t>(total) * sizeof(float);
    const bool use_float4 = (row_size % 4 == 0);
    const bool cache_exponentials = (bytes / row_count) <= kCacheLimit;

    ensure_device_buffers(bytes);
    cudaMemcpyAsync(g_device_in, input.data(), bytes, cudaMemcpyHostToDevice, g_stream);

    const dim3 grid(row_count);
    const dim3 block(kBlock);
    const int chunks_per_row = use_float4 ? row_size / 4 : row_size;
    const size_t smem_bytes = cache_exponentials ? bytes / row_count : 0;

    if (use_float4) {
        const float4* d_in = reinterpret_cast<const float4*>(g_device_in);
        float4* d_out = reinterpret_cast<float4*>(g_device_out);
        if (cache_exponentials) {
            softmax_rows_kernel<float4, true><<<grid, block, smem_bytes, g_stream>>>(
                d_in, d_out, chunks_per_row);
        } else {
            softmax_rows_kernel<float4, false><<<grid, block, 0, g_stream>>>(
                d_in, d_out, chunks_per_row);
        }
    } else {
        if (cache_exponentials) {
            softmax_rows_kernel<float, true><<<grid, block, smem_bytes, g_stream>>>(
                g_device_in, g_device_out, chunks_per_row);
        } else {
            softmax_rows_kernel<float, false><<<grid, block, 0, g_stream>>>(
                g_device_in, g_device_out, chunks_per_row);
        }
    }

    std::vector<float> output(total);
    cudaMemcpyAsync(output.data(), g_device_out, bytes, cudaMemcpyDeviceToHost, g_stream);
    cudaStreamSynchronize(g_stream);

    return output;
}
