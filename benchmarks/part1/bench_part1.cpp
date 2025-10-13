#include <benchmark/benchmark.h>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>

#include "simd_scalar_activate.hpp"
#include "simd_scalar_operations.hpp"
#include "simd_scalar_reduction.hpp"

template<typename T>
static void fill_random_vec(std::vector<T>& v, T low = T(-1), T high = T(1)) {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist{static_cast<double>(low), static_cast<double>(high)};
    for (auto &x : v) x = static_cast<T>(dist(rng));
}

static void BM_Add_Scalar_Float(benchmark::State& state) {
    const size_t N = static_cast<size_t>(state.range(0));
    std::vector<float> a(N), b(N), c(N);
    fill_random_vec<float>(a);
    fill_random_vec<float>(b);
    for (auto _ : state) {
        add_vectors_scalar<float>(a.data(), b.data(), c.data(), N);
        benchmark::DoNotOptimize(c.data());
    }
}
BENCHMARK(BM_Add_Scalar_Float)->Arg(1<<10)->Arg(1<<16)->Arg(1<<20);

static void BM_Add_SIMD_Float(benchmark::State& state) {
    const size_t N = static_cast<size_t>(state.range(0));
    std::vector<float> a(N), b(N), c(N);
    fill_random_vec<float>(a);
    fill_random_vec<float>(b);
    for (auto _ : state) {
        add_vectors_simd<float>(a.data(), b.data(), c.data(), N);
        benchmark::DoNotOptimize(c.data());
    }
}
BENCHMARK(BM_Add_SIMD_Float)->Arg(1<<10)->Arg(1<<16)->Arg(1<<20);

static void BM_Mul_Scalar_Float(benchmark::State& state) {
    const size_t N = static_cast<size_t>(state.range(0));
    std::vector<float> a(N), b(N), c(N);
    fill_random_vec<float>(a);
    fill_random_vec<float>(b);
    for (auto _ : state) {
        mul_vectors_scalar<float>(a.data(), b.data(), c.data(), N);
        benchmark::DoNotOptimize(c.data());
    }
}
BENCHMARK(BM_Mul_Scalar_Float)->Arg(1<<10)->Arg(1<<16)->Arg(1<<20);

static void BM_Mul_SIMD_Float(benchmark::State& state) {
    const size_t N = static_cast<size_t>(state.range(0));
    std::vector<float> a(N), b(N), c(N);
    fill_random_vec<float>(a);
    fill_random_vec<float>(b);
    for (auto _ : state) {
        mul_vectors_simd<float>(a.data(), b.data(), c.data(), N);
        benchmark::DoNotOptimize(c.data());
    }
}
BENCHMARK(BM_Mul_SIMD_Float)->Arg(1<<10)->Arg(1<<16)->Arg(1<<20);

static void BM_Reduction_Scalar_Float(benchmark::State& state) {
    const size_t N = static_cast<size_t>(state.range(0));
    std::vector<float> a(N);
    fill_random_vec<float>(a);
    for (auto _ : state) {
        volatile float s = reduction_scalar<float>(a.data(), N);
        benchmark::DoNotOptimize(s);
    }
}
BENCHMARK(BM_Reduction_Scalar_Float)->Arg(1<<10)->Arg(1<<16)->Arg(1<<20);

static void BM_Reduction_SIMD_Float(benchmark::State& state) {
    const size_t N = static_cast<size_t>(state.range(0));
    std::vector<float> a(N);
    fill_random_vec<float>(a);
    for (auto _ : state) {
        volatile float s = reduction_simd<float>(a.data(), N);
        benchmark::DoNotOptimize(s);
    }
}
BENCHMARK(BM_Reduction_SIMD_Float)->Arg(1<<10)->Arg(1<<16)->Arg(1<<20);

static void BM_ReLU_Scalar_Float(benchmark::State& state) {
    const size_t N = static_cast<size_t>(state.range(0));
    std::vector<float> a(N), b(N);
    fill_random_vec<float>(a);
    for (auto _ : state) {
        b = a;
        for (size_t i = 0; i < N; ++i) b[i] = relu_scalar<float>(b[i]);
        benchmark::DoNotOptimize(b.data());
    }
}
BENCHMARK(BM_ReLU_Scalar_Float)->Arg(1<<10)->Arg(1<<16)->Arg(1<<20);

static void BM_ReLU_SIMD_Float(benchmark::State& state) {
    const size_t N = static_cast<size_t>(state.range(0));
    std::vector<float> a(N), b(N);
    fill_random_vec<float>(a);
    for (auto _ : state) {
        b = a;
        relu_simd<float>(b.data(), N);
        benchmark::DoNotOptimize(b.data());
    }
}
BENCHMARK(BM_ReLU_SIMD_Float)->Arg(1<<10)->Arg(1<<16)->Arg(1<<20);

BENCHMARK_MAIN();
