#include <benchmark/benchmark.h>
#include "tensor.hpp"
#include <random>

using MyTensor::Tensor;
using MyTensor::DEVICE;

static std::vector<float> make_data(size_t n) {
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto &x : v) x = dist(gen);
    return v;
}

static void BM_VectorAdd_CPU(benchmark::State& state) {
    size_t N = state.range(0);
    auto data1 = make_data(N);
    auto data2 = make_data(N);

    Tensor<float> a({N}, data1, DEVICE::CPU);
    Tensor<float> b({N}, data2, DEVICE::CPU);

    for (auto _ : state) {
        benchmark::DoNotOptimize(a += b);
    }
}

static void BM_VectorAdd_GPU(benchmark::State& state) {
    size_t N = state.range(0);
    auto data1 = make_data(N);
    auto data2 = make_data(N);

    Tensor<float> a({N}, data1, DEVICE::GPU);
    Tensor<float> b({N}, data2, DEVICE::GPU);

    for (auto _ : state) {
        benchmark::DoNotOptimize(a += b);
    }
}

static void BM_MatMul_CPU(benchmark::State& state) {
    size_t M = state.range(0);
    size_t K = state.range(1);
    size_t N = state.range(2);

    auto dA = make_data(M * K);
    auto dB = make_data(K * N);

    Tensor<float> A({M, K}, dA, DEVICE::CPU);
    Tensor<float> B({K, N}, dB, DEVICE::CPU);

    for (auto _ : state) {
        benchmark::DoNotOptimize(A.matmul(B));
    }
}

static void BM_MatMul_GPU(benchmark::State& state) {
    size_t M = state.range(0);
    size_t K = state.range(1);
    size_t N = state.range(2);

    auto dA = make_data(M * K);
    auto dB = make_data(K * N);

    Tensor<float> A({M, K}, dA, DEVICE::GPU);
    Tensor<float> B({K, N}, dB, DEVICE::GPU);

    for (auto _ : state) {
        benchmark::DoNotOptimize(A.matmul(B));
    }
}

BENCHMARK(BM_VectorAdd_CPU)->Arg(1 << 20);
BENCHMARK(BM_VectorAdd_CPU)->Arg(1 << 24);
BENCHMARK(BM_VectorAdd_CPU)->Arg(1 << 28);
BENCHMARK(BM_VectorAdd_GPU)->Arg(1 << 20);
BENCHMARK(BM_VectorAdd_GPU)->Arg(1 << 24);
BENCHMARK(BM_VectorAdd_GPU)->Arg(1 << 28);

BENCHMARK(BM_MatMul_CPU)->Args({512, 512, 512});
BENCHMARK(BM_MatMul_CPU)->Args({1024, 1024, 1024});
BENCHMARK(BM_MatMul_GPU)->Args({512, 512, 512});
BENCHMARK(BM_MatMul_GPU)->Args({1024, 1024, 1024});

BENCHMARK_MAIN();
