// Compare the linked Release kernel with a double-precision dot product.
#include "mikiri/core/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace mikiri;

int main() {
    int cases = 0;
    double worst = 0;
    auto check = [&](int m, int n, int k) {
        std::vector<float> a(m * k), b(n * k), bias(n);
        std::vector<uint16_t> packed(n * k);
        for (int i = 0; i < m * k; ++i) a[i] = ((i * 17) % 101 - 50) / 51.f;
        for (int i = 0; i < n * k; ++i) {
            b[i] = ((i * 31) % 97 - 48) / 49.f;
            packed[i] = f32_to_bf16_rne(b[i]);
        }
        for (int j = 0; j < n; ++j) bias[j] = (j - 7) / 64.f;

        for (bool bf16 : {false, true})
        for (bool biased : {false, true})
        for (bool add : {false, true}) {
            // Reuse the same address with different contents on consecutive BF16 calls.
            if (bf16) packed[0] = f32_to_bf16_rne(-bf16_to_f32(packed[0]));
            const auto* data = bf16 ? reinterpret_cast<const uint8_t*>(packed.data())
                                    : reinterpret_cast<const uint8_t*>(b.data());
            TensorView weights{bf16 ? DType::BF16 : DType::F32, {n, k}, data,
                               b.size() * (bf16 ? sizeof(uint16_t) : sizeof(float))};
            std::vector<float> c(m * n, 0.25f);
            linear_f32(m, n, k, a.data(), weights, biased ? bias.data() : nullptr, c.data(), add);
            ++cases;
            for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                double expected = (add ? 0.25 : 0) + (biased ? bias[j] : 0);
                double scale = 1;
                for (int l = 0; l < k; ++l) {
                    const int index = j * k + l;
                    const double w = bf16 ? bf16_to_f32(packed[index]) : b[index];
                    const double product = a[i * k + l] * w;
                    expected += product;
                    scale += std::abs(product);
                }
                const double error = std::abs(expected - c[i * n + j]) / scale;
                if (!(error <= 1e-6)) {
                    std::cerr << "M/N/K " << m << "/" << n << "/" << k << " bf16=" << bf16
                              << " bias=" << biased << " add=" << add << " at " << i << "," << j
                              << " expected " << expected << " got " << c[i * n + j] << "\n";
                    return false;
                }
                worst = std::max(worst, error);
            }
        }
        return true;
    };

    for (int m : {1, 2, 3, 4, 5, 7, 8, 13})
    for (int n : {1, 3, 4, 5, 39, 64})
    for (int k : {1, 3, 4, 7, 8, 64, 257, 512})
        if (!check(m, n, k)) return 1;

    // Cross the row block boundary and leave a partial AVX2 panel.
    for (int k : {512, 768})
        if (!check(137, 20, k)) return 1;

    std::cout << cases << " matrix cases, max scaled error " << worst << "\n";
}
