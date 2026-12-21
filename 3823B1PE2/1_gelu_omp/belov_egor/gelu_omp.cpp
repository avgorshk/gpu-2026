#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const auto count = static_cast<std::ptrdiff_t>(input.size());
    std::vector<float> output(input.size());

    // (1 + tanh(t)) / 2 = 1 / (1 + exp(-2t)).
    constexpr float scale = 1.5957691216f;  // 2 * sqrt(2 / pi)
    #pragma omp parallel for simd schedule(static) if(count >= 4096)
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const float x = input[i];
        const float z = scale * x * (1.0f + 0.044715f * x * x);
        output[i] = x / (1.0f + std::exp(-z));
    }
    return output;
}
