#include <gtest/gtest.h>

#include "tensor.hpp"

TEST(CMakeBuildTest, TensorCpuBasicOps) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({3}, {1.0f, 2.0f, 3.0f}, DEVICE::CPU);
    Tensor<float> b({3}, {4.0f, 5.0f, 6.0f}, DEVICE::CPU);

    auto c = a + b;
    auto d = a * b;
    auto e = b - a;
    auto f = b / a;

    EXPECT_FLOAT_EQ(c({0}), 5.0f);
    EXPECT_FLOAT_EQ(c({1}), 7.0f);
    EXPECT_FLOAT_EQ(c({2}), 9.0f);

    EXPECT_FLOAT_EQ(d({0}), 4.0f);
    EXPECT_FLOAT_EQ(d({1}), 10.0f);
    EXPECT_FLOAT_EQ(d({2}), 18.0f);

    EXPECT_FLOAT_EQ(e({0}), 3.0f);
    EXPECT_FLOAT_EQ(e({1}), 3.0f);
    EXPECT_FLOAT_EQ(e({2}), 3.0f);

    EXPECT_FLOAT_EQ(f({0}), 4.0f);
    EXPECT_FLOAT_EQ(f({1}), 2.5f);
    EXPECT_FLOAT_EQ(f({2}), 2.0f);
}

TEST(CMakeBuildTest, TensorCpuMatmul) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<int> A({2, 3}, {1, 2, 3,
                           4, 5, 6}, DEVICE::CPU);

    Tensor<int> B({3, 2}, {7, 8,
                           9, 10,
                           11, 12}, DEVICE::CPU);

    auto C = A.matmul(B);

    EXPECT_EQ(C({0, 0}), 58);
    EXPECT_EQ(C({0, 1}), 64);
    EXPECT_EQ(C({1, 0}), 139);
    EXPECT_EQ(C({1, 1}), 154);
}

TEST(CMakeBuildTest, TensorGpuBasicOps) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({3}, {1.0f, 2.0f, 3.0f}, DEVICE::GPU);
    Tensor<float> b({3}, {4.0f, 5.0f, 6.0f}, DEVICE::GPU);

    auto c = a + b;
    auto d = a * b;
    auto e = b - a;
    auto f = b / a;

    EXPECT_FLOAT_EQ(c({0}), 5.0f);
    EXPECT_FLOAT_EQ(c({1}), 7.0f);
    EXPECT_FLOAT_EQ(c({2}), 9.0f);

    EXPECT_FLOAT_EQ(d({0}), 4.0f);
    EXPECT_FLOAT_EQ(d({1}), 10.0f);
    EXPECT_FLOAT_EQ(d({2}), 18.0f);

    EXPECT_FLOAT_EQ(e({0}), 3.0f);
    EXPECT_FLOAT_EQ(e({1}), 3.0f);
    EXPECT_FLOAT_EQ(e({2}), 3.0f);

    EXPECT_FLOAT_EQ(f({0}), 4.0f);
    EXPECT_FLOAT_EQ(f({1}), 2.5f);
    EXPECT_FLOAT_EQ(f({2}), 2.0f);
}

TEST(CMakeBuildTest, TensorGpuMatmul) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<int> A({2, 3}, {1, 2, 3,
                           4, 5, 6}, DEVICE::GPU);

    Tensor<int> B({3, 2}, {7, 8,
                           9, 10,
                           11, 12}, DEVICE::GPU);

    auto C = A.matmul(B);

    EXPECT_EQ(C({0, 0}), 58);
    EXPECT_EQ(C({0, 1}), 64);
    EXPECT_EQ(C({1, 0}), 139);
    EXPECT_EQ(C({1, 1}), 154);
}

TEST(TensorExtendedTest, CpuBasicOpsDifferentShapes) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a2({2, 2}, {1, 2, 3, 4}, DEVICE::CPU);
    Tensor<float> b2({2, 2}, {5, 6, 7, 8}, DEVICE::CPU);

    auto c2 = a2 + b2;
    EXPECT_FLOAT_EQ(c2({0, 0}), 6);
    EXPECT_FLOAT_EQ(c2({1, 1}), 12);

    Tensor<int> a3({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, DEVICE::CPU);
    Tensor<int> b3({2, 2, 2}, {8, 7, 6, 5, 4, 3, 2, 1}, DEVICE::CPU);

    auto d3 = a3 * b3;
    EXPECT_EQ(d3({0, 0, 0}), 8);
    EXPECT_EQ(d3({1, 1, 1}), 8);

    Tensor<double> a4({2, 1, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, DEVICE::CPU);
    Tensor<double> b4({2, 1, 2, 2}, {1, 1, 1, 1, 2, 2, 2, 2}, DEVICE::CPU);

    auto e4 = b4 - a4;
    EXPECT_DOUBLE_EQ(e4({0, 0, 0, 0}), 0);
    EXPECT_DOUBLE_EQ(e4({1, 0, 1, 1}), -6);
}

TEST(TensorExtendedTest, CpuLargeMatmul) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    const int M = 16;
    const int K = 32;
    const int N = 8;

    std::vector<int> dataA(M * K);
    std::vector<int> dataB(K * N);

    for (int i = 0; i < M * K; ++i)
        dataA[i] = 1;

    for (int i = 0; i < K * N; ++i)
        dataB[i] = 2;

    Tensor<int> A({M, K}, dataA, DEVICE::CPU);
    Tensor<int> B({K, N}, dataB, DEVICE::CPU);

    auto C = A.matmul(B);

    EXPECT_EQ(C({0, 0}), 64);
    EXPECT_EQ(C({M - 1, N - 1}), 64);
}

TEST(TensorExtendedTest, CpuMatmulFloatDouble) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> Af({2, 3}, {1.5f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, DEVICE::CPU);

    Tensor<float> Bf({3, 1}, {2.0f, 1.0f, 0.5f}, DEVICE::CPU);

    auto Cf = Af.matmul(Bf);

    EXPECT_FLOAT_EQ(Cf({0, 0}), 1.5f*2 + 2*1 + 3*0.5f);
    EXPECT_FLOAT_EQ(Cf({1, 0}), 4*2 + 5*1 + 6*0.5f);

    Tensor<double> Ad({1, 2}, {1.0, 2.0}, DEVICE::CPU);
    Tensor<double> Bd({2, 1}, {3.0, 4.0}, DEVICE::CPU);

    auto Cd = Ad.matmul(Bd);
    EXPECT_DOUBLE_EQ(Cd({0, 0}), 11.0);
}

TEST(TensorExtendedTest, GpuDifferentShapesAndTypes) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({2, 3}, {1, 2, 3, 4, 5, 6}, DEVICE::GPU);

    Tensor<float> b({2, 3}, {6, 5, 4, 3, 2, 1}, DEVICE::GPU);

    auto c = a + b;
    EXPECT_FLOAT_EQ(c({0, 0}), 7);
    EXPECT_FLOAT_EQ(c({1, 2}), 7);

    Tensor<int> x({3}, {10, 20, 30}, DEVICE::GPU);
    Tensor<int> y({3}, {1, 2, 3}, DEVICE::GPU);

    auto z = x / y;
    EXPECT_EQ(z({0}), 10);
    EXPECT_EQ(z({1}), 10);
    EXPECT_EQ(z({2}), 10);
}

TEST(TensorGradTest, CpuSubBackward) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({2}, {3, 5}, DEVICE::CPU, true);
    Tensor<float> b({2}, {1, 2}, DEVICE::CPU, true);

    auto c = a - b;
    c.backward();

    auto ga = a.grad();
    auto gb = b.grad();

    EXPECT_FLOAT_EQ(ga({0}), 1.0f);
    EXPECT_FLOAT_EQ(ga({1}), 1.0f);

    EXPECT_FLOAT_EQ(gb({0}), -1.0f);
    EXPECT_FLOAT_EQ(gb({1}), -1.0f);
}

TEST(TensorGradTest, CpuAddBackward) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({3}, {1, 2, 3}, DEVICE::CPU, true);
    Tensor<float> b({3}, {4, 5, 6}, DEVICE::CPU, true);

    auto c = a + b;
    c.backward();

    auto ga = a.grad();
    auto gb = b.grad();

    EXPECT_FLOAT_EQ(ga({0}), 1.0f);
    EXPECT_FLOAT_EQ(ga({1}), 1.0f);
    EXPECT_FLOAT_EQ(ga({2}), 1.0f);

    EXPECT_FLOAT_EQ(gb({0}), 1.0f);
    EXPECT_FLOAT_EQ(gb({1}), 1.0f);
    EXPECT_FLOAT_EQ(gb({2}), 1.0f);
}

TEST(TensorGradTest, CpuMulBackward) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({3}, {2, 3, 4}, DEVICE::CPU, true);
    Tensor<float> b({3}, {5, 6, 7}, DEVICE::CPU, true);

    auto c = a * b;
    c.backward();

    auto ga = a.grad();
    auto gb = b.grad();

    EXPECT_FLOAT_EQ(ga({0}), 5.0f);
    EXPECT_FLOAT_EQ(ga({1}), 6.0f);
    EXPECT_FLOAT_EQ(ga({2}), 7.0f);

    EXPECT_FLOAT_EQ(gb({0}), 2.0f);
    EXPECT_FLOAT_EQ(gb({1}), 3.0f);
    EXPECT_FLOAT_EQ(gb({2}), 4.0f);
}

TEST(TensorGradTest, CpuDivBackward) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({2}, {4, 6}, DEVICE::CPU, true);
    Tensor<float> b({2}, {2, 3}, DEVICE::CPU, true);

    auto c = a / b;
    c.backward();

    auto ga = a.grad();
    auto gb = b.grad();

    EXPECT_FLOAT_EQ(ga({0}), 0.5f);
    EXPECT_FLOAT_EQ(ga({1}), 1.0f / 3.0f);

    EXPECT_FLOAT_EQ(gb({0}), -4.0f / 4.0f);
    EXPECT_FLOAT_EQ(gb({1}), -6.0f / 9.0f);
}

TEST(TensorGradTest, CpuChainBackward) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({1}, {2}, DEVICE::CPU, true);
    Tensor<float> b({1}, {3}, DEVICE::CPU, true);

    auto z = a * b + a;
    z.backward();

    auto ga = a.grad();
    auto gb = b.grad();

    EXPECT_FLOAT_EQ(ga({0}), 4.0f);
    EXPECT_FLOAT_EQ(gb({0}), 2.0f);
}

TEST(TensorGradTest, GpuForwardCpuBackward) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({3}, {1, 2, 3}, DEVICE::GPU, true);
    Tensor<float> b({3}, {4, 5, 6}, DEVICE::GPU, true);

    auto c = a * b + b;
    c.backward();

    auto ga = a.grad();
    auto gb = b.grad();

    EXPECT_FLOAT_EQ(ga({0}), 4);
    EXPECT_FLOAT_EQ(ga({1}), 5);
    EXPECT_FLOAT_EQ(ga({2}), 6);

    EXPECT_FLOAT_EQ(gb({0}), 2);
    EXPECT_FLOAT_EQ(gb({1}), 3);
    EXPECT_FLOAT_EQ(gb({2}), 4);
}

TEST(TensorGradTest, NoGradIfNotRequired) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({2}, {1, 2}, DEVICE::CPU, false);
    Tensor<float> b({2}, {3, 4}, DEVICE::CPU, true);

    auto c = a + b;
    c.backward();

    auto gb = b.grad();
    EXPECT_FLOAT_EQ(gb({0}), 1.0f);
    EXPECT_FLOAT_EQ(gb({1}), 1.0f);

    auto ga = a.grad();

    EXPECT_THROW({ga.get_shape();}, std::runtime_error);
}

TEST(TensorGradTest, ZeroGrad) {
    using MyTensor::Tensor;
    using MyTensor::DEVICE;

    Tensor<float> a({1}, {5}, DEVICE::CPU, true);
    auto b = a * a;
    b.backward();

    EXPECT_FLOAT_EQ(a.grad()({0}), 10.0f);

    a.zero_grad();
    EXPECT_FLOAT_EQ(a.grad()({0}), 0.0f);
}