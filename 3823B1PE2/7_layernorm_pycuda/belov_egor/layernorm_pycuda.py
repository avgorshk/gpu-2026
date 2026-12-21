import operator

import numpy as np
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.tools import context_dependent_memoize


_KERNEL = r"""
template <typename T>
__device__ T warp_sum(T value) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, mask);
    }
    return value;
}

template <typename T>
__device__ T block_sum(T value) {
    __shared__ T partial[32];
    const unsigned int lane = threadIdx.x % 32;
    const unsigned int warp = threadIdx.x / 32;
    value = warp_sum(value);
    if (blockDim.x == 32) return value;
    if (lane == 0) partial[warp] = value;
    __syncthreads();
    return warp_sum(lane < blockDim.x / 32 ? partial[lane] : T(0));
}

extern "C" __global__ void layernorm(float* data, const float* gamma,
                                     const float* beta, int width, float eps) {
    float* row = data + (size_t)blockIdx.x * width;

    // Keep the mean accurate when a row has a large common offset.
    double sum = 0.0;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        sum += row[j];
    }
    const double mean = block_sum(sum) / width;

    float squares = 0.0f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float delta = (float)(row[j] - mean);
        squares = fmaf(delta, delta, squares);
    }
    const float inv_std = rsqrtf(block_sum(squares) / width + eps);
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float delta = (float)(row[j] - mean);
        row[j] = fmaf(gamma[j], delta * inv_std, beta[j]);
    }
}
"""


@context_dependent_memoize
def _get_kernel():
    module = SourceModule(_KERNEL, no_extern_c=True)
    return module.get_function("layernorm")


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """Normalize each row and return a flat float32 array with scale and shift applied."""
    width = operator.index(row_size)
    if width <= 0:
        raise ValueError("row_size must be positive")

    values = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    scale = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    shift = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)
    if values.size % width:
        raise ValueError("Input length must be divisible by row_size")
    if scale.size != width or shift.size != width:
        raise ValueError("gamma and beta must each have row_size elements")
    if values.size == 0:
        return np.empty(0, dtype=np.float32)

    cuda.init()
    if cuda.Context.get_current() is None:
        import pycuda.autoinit

    kernel = _get_kernel()
    threads = 32 if width <= 128 else 256
    data = cuda.mem_alloc(values.nbytes)
    cuda.memcpy_htod(data, values)
    kernel(data, cuda.In(scale), cuda.In(shift), np.int32(width), np.float32(eps),
           block=(threads, 1, 1), grid=(values.size // width, 1, 1))

    result = np.empty_like(values)
    cuda.memcpy_dtoh(result, data)
    return result
