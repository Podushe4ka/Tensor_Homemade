#ifndef GPU_SOLVER_HPP_
#define GPU_SOLVER_HPP_
#include <CL/opencl.hpp>
#include <iostream>
#include <string>
template <typename T>
std::string get_arith_kernels() {
    if constexpr (std::is_same_v<T, float>) {
        return R"(
        __kernel void vec_add(__global const float* a,
                              __global const float* b,
                              __global float* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] + b[i];
        }
        __kernel void vec_sub(__global const float* a,
                              __global const float* b,
                              __global float* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] - b[i];
        }
        __kernel void vec_mul(__global const float* a,
                              __global const float* b,
                              __global float* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] * b[i];
        }
        __kernel void vec_div(__global const float* a,
                              __global const float* b,
                              __global float* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] / b[i];
        })";
    } else if constexpr (std::is_same_v<T, int>) {
        return R"(
        __kernel void vec_add(__global const int* a,
                              __global const int* b,
                              __global int* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] + b[i];
        }
        __kernel void vec_sub(__global const int* a,
                              __global const int* b,
                              __global int* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] - b[i];
        }
        __kernel void vec_mul(__global const int* a,
                              __global const int* b,
                              __global int* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] * b[i];
        }
        __kernel void vec_div(__global const int* a,
                              __global const int* b,
                              __global int* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n && b[i] != 0) c[i] = a[i] / b[i];
        })";
    } else if constexpr (std::is_same_v<T, double>) {
        return R"(
        __kernel void vec_add(__global const double* a,
                              __global const double* b,
                              __global double* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] + b[i];
        }
        __kernel void vec_sub(__global const double* a,
                              __global const double* b,
                              __global double* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] - b[i];
        }
        __kernel void vec_mul(__global const double* a,
                              __global const double* b,
                              __global double* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n) c[i] = a[i] * b[i];
        }
        __kernel void vec_div(__global const double* a,
                              __global const double* b,
                              __global double* c,
                              const int n) {
            int i = get_global_id(0);
            if (i < n && b[i] != 0) c[i] = a[i] / b[i];
        })";
    } else {
        static_assert(sizeof(T) == 0, "Type not supported in GPUSolver");
    }
}

template <typename T>
std::string get_matmul_kernel() {
    if constexpr (std::is_same_v<T, float>) {
        return R"( __kernel void matmul(__global const float* A,
                                        __global const float* B,
                                        __global float* C,
                                        const int M,
                                        const int K,
                                        const int N) {
            int row = get_global_id(0);
            int col = get_global_id(1); 
            if (row < M && col < N) { 
                float sum = 0.0f;
                for (int k = 0; k < K; k++) { 
                    sum += A[row * K + k] * B[k * N + col]; 
                } 
                C[row * N + col] = sum; 
            } 
        })";
    } else if constexpr (std::is_same_v<T, int>) {
        return R"( __kernel void matmul(__global const int* A,
                                        __global const int* B, 
                                        __global int* C, 
                                        const int M, 
                                        const int K, 
                                        const int N) { 
            int row = get_global_id(0); 
            int col = get_global_id(1); 
            if (row < M && col < N) { 
                int sum = 0; 
                for (int k = 0; k < K; k++) { 
                    sum += A[row * K + k] * B[k * N + col]; 
                } 
                C[row * N + col] = sum; 
            } 
        })";
    } else if constexpr (std::is_same_v<T, double>) {
        return R"( __kernel void matmul(__global const double* A,
                                        __global const double* B, 
                                        __global double* C, 
                                        const int M, 
                                        const int K, 
                                        const int N) { 
            int row = get_global_id(0); 
            int col = get_global_id(1); 
            if (row < M && col < N) { 
                double sum = 0; 
                for (int k = 0; k < K; k++) { 
                    sum += A[row * K + k] * B[k * N + col]; 
                } 
                C[row * N + col] = sum; 
            } 
        })";
    } else {
        static_assert(0, "Type not supported");
    }
}

namespace GPU_SOLVER {
template <typename T>
struct GPUSolver {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::CommandQueue queue;
    cl::Program arith_program;
    cl::Program matmul_program;

    static GPUSolver<T> &instance() {
        static GPUSolver<T> solver;
        return solver;
    }

    cl::Kernel getArithKernel(const std::string &name) {
        return cl::Kernel(arith_program, name.c_str());
    }

    cl::Kernel getMatMulKernel(const std::string &name) {
        return cl::Kernel(matmul_program, name.c_str());
    }

private:
    GPUSolver() {
        std::vector<cl::Platform> platforms;
        cl::Platform::get(&platforms);
        for (auto &p : platforms) {
            std::vector<cl::Device> devices;
            p.getDevices(CL_DEVICE_TYPE_GPU, &devices);
            if (!devices.empty()) {
                platform = p;
                device = devices.front();
                break;
            }
        }

        context = cl::Context(device);
        queue = cl::CommandQueue(context, device);
        arith_program = buildProgram(get_arith_kernels<T>());
        matmul_program = buildProgram(get_matmul_kernel<T>());
    }

    cl::Program buildProgram(const std::string &source) {
        cl::Program program(context, source);
        program.build({device});
        return program;
    }
};
};  // namespace GPU_SOLVER
#endif