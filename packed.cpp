// CPU weight-only matrix product. Each output row has K/64 consecutive groups.
// The caller verifies sizes, layouts, types and row bounds before dispatch.
#include <cstdint>
#include <cstddef>

template<bool four>
static void project(const float* x, const void* codes, const float* scales,
                    float* y, int m, int n, int k, int begin, int end) {
    const auto* bytes = static_cast<const std::uint8_t*>(codes);
    const auto* signed_bytes = static_cast<const std::int8_t*>(codes);
    for (int r = begin; r < end; ++r) {
        for (int t = 0; t < m; ++t) {
            const float* input = x + std::size_t(t)*k;
            float sum = 0;
            for (int col = 0; col < k; col += 64) {
                const auto offset = std::size_t(r)*k + col;
                float dot = 0;
                if constexpr (four) {
                    const auto* w = bytes + offset/2;
                    for (int j = 0; j < 32; ++j) {
                        const int q = w[j];
                        dot += input[col+2*j] * ((q & 15)-8)
                             + input[col+2*j+1] * ((q >> 4)-8);
                    }
                } else {
                    const auto* w = signed_bytes + offset;
                    for (int j = 0; j < 64; ++j)
                        dot += input[col+j] * w[j];
                }
                sum += dot * scales[offset/64];
            }
            y[std::size_t(t)*n+r] = sum;
        }
    }
}

extern "C" void vidya_project(const float* x, const void* codes, const float* scales,
                              float* y, int m, int n, int k, int begin, int end, int bits) {
    if (bits == 4) project<true>(x, codes, scales, y, m, n, k, begin, end);
    else project<false>(x, codes, scales, y, m, n, k, begin, end);
}
