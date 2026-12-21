import numpy as np

import pycuda.driver as cuda
from pycuda.compiler import SourceModule

try:
    import pycuda.autoinit
except Exception:
    pass

_BLOCK = 256
_EPS_DEFAULT = 1e-5

_KERNEL_SOURCE = r"""
__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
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

__global__ void layernorm_vec4(const float4* __restrict__ x,
                               float4* __restrict__ y,
                               const float* __restrict__ gamma,
                               const float* __restrict__ beta,
                               int n4,
                               float inv_n,
                               float eps) {
    __shared__ float s_red[32];

    const long long row_offset = (long long)blockIdx.x * n4;
    const float4* x_row = x + row_offset;
    float4* y_row = y + row_offset;

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x_row[i];
        local_sum += (v.x + v.y) + (v.z + v.w);
    }
    const float mean = block_reduce_sum(local_sum, s_red) * inv_n;

    float local_sq_sum = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x_row[i];
        const float dx = v.x - mean;
        const float dy = v.y - mean;
        const float dz = v.z - mean;
        const float dw = v.w - mean;
        local_sq_sum += (dx * dx + dy * dy) + (dz * dz + dw * dw);
    }
    const float rstd = rsqrtf(block_reduce_sum(local_sq_sum, s_red) * inv_n + eps);

    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x_row[i];
        const int c = i * 4;
        float4 r;
        r.x = (v.x - mean) * rstd * gamma[c + 0] + beta[c + 0];
        r.y = (v.y - mean) * rstd * gamma[c + 1] + beta[c + 1];
        r.z = (v.z - mean) * rstd * gamma[c + 2] + beta[c + 2];
        r.w = (v.w - mean) * rstd * gamma[c + 3] + beta[c + 3];
        y_row[i] = r;
    }
}

__global__ void layernorm_scalar(const float* __restrict__ x,
                                 float* __restrict__ y,
                                 const float* __restrict__ gamma,
                                 const float* __restrict__ beta,
                                 int row_size,
                                 float inv_n,
                                 float eps) {
    __shared__ float s_red[32];

    const long long row_offset = (long long)blockIdx.x * row_size;
    const float* x_row = x + row_offset;
    float* y_row = y + row_offset;

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        local_sum += x_row[i];
    }
    const float mean = block_reduce_sum(local_sum, s_red) * inv_n;

    float local_sq_sum = 0.0f;
    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        const float d = x_row[i] - mean;
        local_sq_sum += d * d;
    }
    const float rstd = rsqrtf(block_reduce_sum(local_sq_sum, s_red) * inv_n + eps);

    for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
        y_row[i] = (x_row[i] - mean) * rstd * gamma[i] + beta[i];
    }
}
"""

_kernel_cache = {}

_buffer_cache = {}

def _kernels():
    if not _kernel_cache:
        module = SourceModule(
            _KERNEL_SOURCE,
            options=["-O3"],
            no_extern_c=False,
        )
        _kernel_cache["vec4"] = module.get_function("layernorm_vec4")
        _kernel_cache["scalar"] = module.get_function("layernorm_scalar")
    return _kernel_cache

def _device_buffer(name, nbytes):
    cached = _buffer_cache.get(name)
    if cached is not None and cached[1] >= nbytes:
        return cached[0]
    buffer = cuda.mem_alloc(nbytes)
    _buffer_cache[name] = (buffer, nbytes)
    return buffer

def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization to each row of the input matrix.

    Parameters
    ----------
    input : list or numpy.ndarray of float
        Flattened matrix in row‑major order. Its length must be divisible by row_size.
    gamma : list or numpy.ndarray of float
        Scale parameter, length = row_size.
    beta : list or numpy.ndarray of float
        Shift parameter, length = row_size.
    row_size : int
        Number of features per row (i.e., number of columns).
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    numpy.ndarray
        Flattened matrix of the same shape as input, containing the row‑wise
        normalized results.
"""
    row_size = int(row_size)
    if row_size <= 0:
        raise ValueError("layernorm_pycuda: row_size must be positive")

    input_array = np.asarray(input, dtype=np.float32)
    input_shape = input_array.shape
    x = np.ascontiguousarray(input_array.ravel())
    total = x.size
    if total % row_size != 0:
        raise ValueError("layernorm_pycuda: input size must be divisible by row_size")
    row_count = total // row_size

    gamma_array = np.ascontiguousarray(np.asarray(gamma, dtype=np.float32).ravel())
    beta_array = np.ascontiguousarray(np.asarray(beta, dtype=np.float32).ravel())
    if gamma_array.size != row_size or beta_array.size != row_size:
        raise ValueError("layernorm_pycuda: gamma and beta must have row_size elements")

    kernels = _kernels()

    d_x = _device_buffer("x", x.nbytes)
    d_y = _device_buffer("y", x.nbytes)
    d_gamma = _device_buffer("gamma", gamma_array.nbytes)
    d_beta = _device_buffer("beta", beta_array.nbytes)

    cuda.memcpy_htod(d_x, x)
    cuda.memcpy_htod(d_gamma, gamma_array)
    cuda.memcpy_htod(d_beta, beta_array)

    block = (_BLOCK, 1, 1)
    grid = (row_count, 1, 1)
    inv_n = np.float32(1.0 / row_size)
    eps32 = np.float32(eps)

    if row_size % 4 == 0:
        kernels["vec4"](
            d_x, d_y, d_gamma, d_beta,
            np.int32(row_size // 4), inv_n, eps32,
            block=block, grid=grid,
        )
    else:
        kernels["scalar"](
            d_x, d_y, d_gamma, d_beta,
            np.int32(row_size), inv_n, eps32,
            block=block, grid=grid,
        )

    result = np.empty_like(x)
    cuda.memcpy_dtoh(result, d_y)

    return result.reshape(input_shape)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows, cols = 64, 1024
    x = rng.standard_normal((rows, cols), dtype=np.float32) * 3.0 + 1.5
    gamma = rng.standard_normal(cols, dtype=np.float32)
    beta = rng.standard_normal(cols, dtype=np.float32)

    got = layernorm_pycuda(x.ravel(), gamma, beta, cols).reshape(rows, cols)

    mu = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    expected = (x - mu) / np.sqrt(var + 1e-5) * gamma + beta

    print("max abs error:", float(np.abs(got - expected).max()))
    plain = layernorm_pycuda(x.ravel(), np.ones(cols), np.zeros(cols), cols).reshape(rows, cols)
    print("max row mean after normalization (should be ~0):", float(np.abs(plain.mean(axis=1)).max()))
    print("max row var  after normalization (should be ~1):", float(np.abs(plain.var(axis=1) - 1.0).max()))
