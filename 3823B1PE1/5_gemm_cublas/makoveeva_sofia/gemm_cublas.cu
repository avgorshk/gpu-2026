#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace {

void ThrowCudaError(const char* what, cudaError_t err) {
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(err));
}

void ThrowCublasError(const char* what, cublasStatus_t status) {
    throw std::runtime_error(std::string(what) + ": cublasStatus = " +
                             std::to_string(static_cast<int>(status)));
}

struct DeviceBuffer {
    float* ptr = nullptr;
    size_t bytes = 0;

    void grow(size_t need_bytes) {
        if (need_bytes <= bytes) {
            return;
        }
        free();
        cudaError_t err = cudaMalloc(&ptr, need_bytes);
        if (err != cudaSuccess) {
            ptr = nullptr;
            bytes = 0;
            ThrowCudaError("cudaMalloc failed", err);
        }
        bytes = need_bytes;
    }

    void free() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    ~DeviceBuffer() { free(); }
};

}  // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    std::vector<float> c(static_cast<size_t>(n) * n);
    if (n == 0) {
        return c;
    }

    const size_t bytes = static_cast<size_t>(n) * n * sizeof(float);

    static cublasHandle_t handle = []() {
        cublasHandle_t h = nullptr;
        cublasStatus_t st = cublasCreate(&h);
        if (st != CUBLAS_STATUS_SUCCESS) {
            ThrowCublasError("cublasCreate failed", st);
        }
        return h;
    }();

    static DeviceBuffer buf_a, buf_b, buf_c;
    buf_a.grow(bytes);
    buf_b.grow(bytes);
    buf_c.grow(bytes);

    cudaError_t err;

    err = cudaMemcpyAsync(buf_a.ptr, a.data(), bytes,
                          cudaMemcpyHostToDevice);
    if (err != cudaSuccess) ThrowCudaError("memcpy a H2D failed", err);

    err = cudaMemcpyAsync(buf_b.ptr, b.data(), bytes,
                          cudaMemcpyHostToDevice);
    if (err != cudaSuccess) ThrowCudaError("memcpy b H2D failed", err);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasStatus_t st = cublasSgemm(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_T,
        n, n, n,
        &alpha,
        buf_a.ptr, n,
        buf_b.ptr, n,
        &beta,
        buf_c.ptr, n);
    if (st != CUBLAS_STATUS_SUCCESS) {
        ThrowCublasError("cublasSgemm failed", st);
    }

    err = cudaMemcpyAsync(c.data(), buf_c.ptr, bytes,
                          cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) ThrowCudaError("memcpy c D2H failed", err);

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) ThrowCudaError("sync failed", err);

    return c;
}