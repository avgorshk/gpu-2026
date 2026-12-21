#include "gemm_cublas.h"

#include <cublas_v2.h>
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

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(cublasGetStatusString(status));
    }
}

struct BlasHandle {
    cublasHandle_t handle = nullptr;
    int device = -1;

    cublasHandle_t get() {
        int current;
        check(cudaGetDevice(&current));
        if (current != device) {
            if (handle) {
                check(cublasDestroy(handle));
                handle = nullptr;
                device = -1;
            }
            check(cublasCreate(&handle));
            device = current;
        }
        return handle;
    }

    ~BlasHandle() {
        if (handle) cublasDestroy(handle);
    }
};

} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n < 0 || a.size() != static_cast<std::size_t>(n) * n || b.size() != a.size()) {
        throw std::invalid_argument("Expected two n x n matrices");
    }
    if (n == 0) return {};

    static thread_local BlasHandle blas;
    const std::size_t bytes = a.size() * sizeof(float);
    float* da;
    check(cudaMalloc(&da, 3 * bytes));
    std::unique_ptr<float, decltype(&cudaFree)> storage(da, cudaFree);
    float* db = da + a.size();
    float* dc = db + a.size();
    check(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));

    const float alpha = 1.0f;
    const float beta = 0.0f;
    check(cublasSgemm(blas.get(), CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                      &alpha, db, n, da, n, &beta, dc, n));

    std::vector<float> output(a.size());
    check(cudaMemcpy(output.data(), dc, bytes, cudaMemcpyDeviceToHost));
    return output;
}
