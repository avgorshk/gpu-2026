#include "gelu_ocl.h"

#ifdef __APPLE__
#define CL_SILENCE_DEPRECATION
#include <OpenCL/opencl.h>
#else
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>
#endif

#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr char kernelSource[] = R"CLC(
__kernel void gelu(__global float* data) {
    const size_t i = get_global_id(0);
    const float x = data[i];
    const float z = 1.5957691216f * x * fma(0.044715f * x, x, 1.0f);
    data[i] = x / (1.0f + exp(-z));
}
)CLC";

void check(cl_int status) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error("OpenCL error " + std::to_string(status));
    }
}

template<typename T, auto Release>
struct Resource {
    T value = nullptr;
    Resource() = default;
    Resource(const Resource&) = delete;
    Resource& operator=(const Resource&) = delete;
    ~Resource() {
        if (value) Release(value);
    }
};

struct OpenCLState {
    const int platform;
    Resource<cl_context, clReleaseContext> context;
    Resource<cl_command_queue, clReleaseCommandQueue> queue;
    Resource<cl_program, clReleaseProgram> program;
    Resource<cl_kernel, clReleaseKernel> kernel;
    Resource<cl_mem, clReleaseMemObject> buffer;
    std::size_t capacity = 0;

    explicit OpenCLState(int index) : platform(index) {
        cl_uint count;
        check(clGetPlatformIDs(0, nullptr, &count));
        if (index < 0 || static_cast<cl_uint>(index) >= count) {
            throw std::out_of_range("OpenCL platform index out of range");
        }
        std::vector<cl_platform_id> platforms(count);
        check(clGetPlatformIDs(count, platforms.data(), nullptr));
        cl_device_id device;
        check(clGetDeviceIDs(platforms[index], CL_DEVICE_TYPE_GPU, 1, &device, nullptr));

        cl_int status;
        context.value = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
        check(status);
        queue.value = clCreateCommandQueue(context.value, device, 0, &status);
        check(status);

        const char* source = kernelSource;
        program.value = clCreateProgramWithSource(context.value, 1, &source, nullptr, &status);
        check(status);
        status = clBuildProgram(program.value, 1, &device, nullptr, nullptr, nullptr);
        if (status != CL_SUCCESS) {
            std::size_t length = 0;
            clGetProgramBuildInfo(program.value, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &length);
            std::string log(length, '\0');
            clGetProgramBuildInfo(program.value, device, CL_PROGRAM_BUILD_LOG, length, log.data(), nullptr);
            throw std::runtime_error("OpenCL kernel build failed: " + log);
        }
        kernel.value = clCreateKernel(program.value, "gelu", &status);
        check(status);
    }

    void reserve(std::size_t bytes) {
        if (bytes <= capacity) return;
        if (buffer.value) {
            check(clReleaseMemObject(buffer.value));
            buffer.value = nullptr;
            capacity = 0;
        }
        cl_int status;
        buffer.value = clCreateBuffer(context.value, CL_MEM_READ_WRITE, bytes, nullptr, &status);
        check(status);
        capacity = bytes;
    }
};

} // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) return {};

    static thread_local std::unique_ptr<OpenCLState> state;
    if (!state || state->platform != platform) {
        state = std::make_unique<OpenCLState>(platform);
    }
    const std::size_t count = input.size();
    const std::size_t bytes = count * sizeof(float);
    state->reserve(bytes);
    const cl_command_queue queue = state->queue.value;
    const cl_mem data = state->buffer.value;
    const cl_kernel kernel = state->kernel.value;
    check(clEnqueueWriteBuffer(queue, data, CL_TRUE, 0, bytes, input.data(), 0, nullptr, nullptr));
    check(clSetKernelArg(kernel, 0, sizeof(data), &data));
    check(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &count, nullptr, 0, nullptr, nullptr));
    check(clFlush(queue));

    std::vector<float> output(count);
    check(clEnqueueReadBuffer(queue, data, CL_TRUE, 0, bytes, output.data(), 0, nullptr, nullptr));
    return output;
}
