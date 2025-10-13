#include <gtest/gtest.h>
#include <random>
#include <vector>
#include <cmath>
#include <algorithm>

#include "simd_scalar_activate.hpp"
#include "simd_scalar_operations.hpp"
#include "simd_scalar_reduction.hpp"

template<typename T>
void fill_random(std::vector<T>& v, T low = T(-5), T high = T(5)) {
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> dist{static_cast<double>(low), static_cast<double>(high)};
    for (auto &x : v) x = static_cast<T>(dist(rng));
}

template<typename T>
bool approx_equal(const T a, const T b, double eps = 1e-6) {
    return std::abs(double(a - b)) <= eps;
}

template<typename T>
void compare_arrays(const T* a, const T* b, size_t n, double eps = 1e-6) {
    for (size_t i = 0; i < n; ++i) {
        ASSERT_TRUE(approx_equal<T>(a[i], b[i], eps)) << "Mismatch at " << i << ": " << a[i] << " vs " << b[i];
    }
}

TEST(Activations, ReluSigmoidSiluScalar) {
    EXPECT_EQ(relu_scalar<double>(-1.0), 0.0);
    EXPECT_EQ(relu_scalar<double>(0.0), 0.0);
    EXPECT_EQ(relu_scalar<double>(2.5), 2.5);

    double s = sigmoid_scalar<double>(0.0);
    EXPECT_NEAR(s, 0.5, 1e-12);

    double si = silu_scalar<double>(0.0);
    EXPECT_NEAR(si, 0.0, 1e-12);
}

TEST(Operations, AddMulSubDivCompareScalarSimdFloat) {
    using T = float;
    std::vector<T> a(257), b(257), out_scalar(257), out_simd(257);
    fill_random<T>(a);
    fill_random<T>(b);

    add_vectors_scalar<T>(a.data(), b.data(), out_scalar.data(), a.size());
    add_vectors_simd<T>(a.data(), b.data(), out_simd.data(), a.size());
    compare_arrays<T>(out_scalar.data(), out_simd.data(), a.size(), 1e-5);

    mul_vectors_scalar<T>(a.data(), b.data(), out_scalar.data(), a.size());
    mul_vectors_simd<T>(a.data(), b.data(), out_simd.data(), a.size());
    compare_arrays<T>(out_scalar.data(), out_simd.data(), a.size(), 1e-5);

    sub_vectors_scalar<T>(a.data(), b.data(), out_scalar.data(), a.size());
    sub_vectors_simd<T>(a.data(), b.data(), out_simd.data(), a.size());
    compare_arrays<T>(out_scalar.data(), out_simd.data(), a.size(), 1e-5);

    // avoid division by zero
    for (auto &x : b) if (std::abs(x) < 1e-6f) x = 1e-3f;
    div_vectors_scalar<T>(a.data(), b.data(), out_scalar.data(), a.size());
    div_vectors_simd<T>(a.data(), b.data(), out_simd.data(), a.size());
    compare_arrays<T>(out_scalar.data(), out_simd.data(), a.size(), 1e-5);
}

TEST(Reductions, SumFloatDouble) {
    {
        using T = float;
        std::vector<T> a(1001);
        fill_random<T>(a);
        T rs = reduction_simd<T>(a.data(), a.size());
        T rc = reduction_scalar<T>(a.data(), a.size());
        EXPECT_NEAR(double(rs), double(rc), 1e-3);
    }
    {
        using T = double;
        std::vector<T> a(1003);
        fill_random<T>(a);
        T rs = reduction_simd<T>(a.data(), a.size());
        T rc = reduction_scalar<T>(a.data(), a.size());
        EXPECT_NEAR(rs, rc, 1e-9);
    }
}

TEST(Activations, ReluSimdAgainstScalar) {
    using T = float;
    for (size_t n : {1u, 3u, 16u, 31u, 64u, 257u}) {
        std::vector<T> a(n), b(n);
        fill_random<T>(a);
        b = a;
        relu_simd<T>(b.data(), n);
        for (size_t i = 0; i < n; ++i) {
            EXPECT_EQ(b[i], relu_scalar<T>(a[i]));
        }
    }
}
