// CPU weight-only matrix product. Each output row has K/64 consecutive groups.
// The caller verifies sizes, layouts, types and row bounds before dispatch.
#include <cstdint>
#include <cstddef>

template<bool four>
static void project(const float* __restrict__ x, const void* __restrict__ codes,
                    const float* __restrict__ scales, float* __restrict__ y,
                    int m, int n, int k, int begin, int end) {
    const auto* __restrict__ bytes = static_cast<const std::uint8_t*>(codes);
    const auto* __restrict__ signed_bytes = static_cast<const std::int8_t*>(codes);
    const std::size_t sk = static_cast<std::size_t>(k);
    const std::size_t sn = static_cast<std::size_t>(n);

    for (int r = begin; r < end; ++r) {
        const std::size_t row_off = static_cast<std::size_t>(r) * sk;
        int t = 0;
        // 4-token tiled prefill/verify loop: unpack each weight group once for 4 tokens.
        for (; t + 3 < m; t += 4) {
            const float* __restrict__ in0 = x + static_cast<std::size_t>(t) * sk;
            const float* __restrict__ in1 = in0 + sk;
            const float* __restrict__ in2 = in1 + sk;
            const float* __restrict__ in3 = in2 + sk;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int col = 0; col < k; col += 64) {
                const std::size_t offset = row_off + static_cast<std::size_t>(col);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if constexpr (four) {
                    const auto* __restrict__ w = bytes + (offset >> 1);
                    for (int j = 0; j < 32; ++j) {
                        const int q = w[j];
                        const float w0 = static_cast<float>((q & 15) - 8);
                        const float w1 = static_cast<float>((q >> 4) - 8);
                        const int c0 = col + 2 * j;
                        const int c1 = c0 + 1;
                        d0 += in0[c0] * w0 + in0[c1] * w1;
                        d1 += in1[c0] * w0 + in1[c1] * w1;
                        d2 += in2[c0] * w0 + in2[c1] * w1;
                        d3 += in3[c0] * w0 + in3[c1] * w1;
                    }
                } else {
                    const auto* __restrict__ w = signed_bytes + offset;
                    for (int j = 0; j < 64; ++j) {
                        const float wv = static_cast<float>(w[j]);
                        const int c = col + j;
                        d0 += in0[c] * wv;
                        d1 += in1[c] * wv;
                        d2 += in2[c] * wv;
                        d3 += in3[c] * wv;
                    }
                }
                const float sc = scales[offset >> 6];
                s0 += d0 * sc;
                s1 += d1 * sc;
                s2 += d2 * sc;
                s3 += d3 * sc;
            }
            y[static_cast<std::size_t>(t) * sn + r] = s0;
            y[static_cast<std::size_t>(t + 1) * sn + r] = s1;
            y[static_cast<std::size_t>(t + 2) * sn + r] = s2;
            y[static_cast<std::size_t>(t + 3) * sn + r] = s3;
        }
        // Single-token / tail path with 4 independent accumulators for FMA ILP.
        for (; t < m; ++t) {
            const float* __restrict__ input = x + static_cast<std::size_t>(t) * sk;
            float sum = 0.0f;
            for (int col = 0; col < k; col += 64) {
                const std::size_t offset = row_off + static_cast<std::size_t>(col);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if constexpr (four) {
                    const auto* __restrict__ w = bytes + (offset >> 1);
                    for (int j = 0; j < 32; j += 2) {
                        const int q0 = w[j];
                        const int q1 = w[j + 1];
                        const int c = col + 2 * j;
                        a0 += input[c] * static_cast<float>((q0 & 15) - 8);
                        a1 += input[c + 1] * static_cast<float>((q0 >> 4) - 8);
                        a2 += input[c + 2] * static_cast<float>((q1 & 15) - 8);
                        a3 += input[c + 3] * static_cast<float>((q1 >> 4) - 8);
                    }
                } else {
                    const auto* __restrict__ w = signed_bytes + offset;
                    for (int j = 0; j < 64; j += 4) {
                        const int c = col + j;
                        a0 += input[c] * static_cast<float>(w[j]);
                        a1 += input[c + 1] * static_cast<float>(w[j + 1]);
                        a2 += input[c + 2] * static_cast<float>(w[j + 2]);
                        a3 += input[c + 3] * static_cast<float>(w[j + 3]);
                    }
                }
                sum += ((a0 + a1) + (a2 + a3)) * scales[offset >> 6];
            }
            y[static_cast<std::size_t>(t) * sn + r] = sum;
        }
    }
}

extern "C" void vidya_project(const float* x, const void* codes, const float* scales,
                              float* y, int m, int n, int k, int begin, int end, int bits) {
    if (bits == 4) project<true>(x, codes, scales, y, m, n, k, begin, end);
    else project<false>(x, codes, scales, y, m, n, k, begin, end);
}
