#ifndef GPU_SOLVER_HPP_
#define GPU_SOLVER_HPP_
#include <CL/opencl.hpp>

template<typename T>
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
    } else {
        static_assert(sizeof(T) == 0, "Type not supported in GPUSolver");
    }
}


namespace GPU_SOLVER {
template<typename T>
struct GPUSolver {
    cl::Platform platform;
    cl::Device device;
    cl::Context context;
    cl::CommandQueue queue;
    cl::Program arith_program;

    static GPUSolver<T>& instance() {
        static GPUSolver<T> solver;
        return solver;
    }

    cl::Kernel getArithKernel(const std::string& name) {
        return cl::Kernel(arith_program, name.c_str());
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
    }

    cl::Program buildProgram(const std::string& source) {
        cl::Program program(context, source);
        program.build({device});
        return program;
    }
};
};
#endif