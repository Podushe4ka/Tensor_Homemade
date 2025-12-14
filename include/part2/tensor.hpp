#ifndef TENSOR_HPP_
#define TENSOR_HPP_

#include <numeric>
#include <vector>
#include "simd_scalar_activate.hpp"
#include "simd_scalar_operations.hpp"
#include "simd_scalar_reduction.hpp"
#include "GPU_Solver.hpp"

namespace MyTensor {
enum class DEVICE { GPU = 0, CPU = 1 };

template <typename T>
class Tensor {
private:
    GPU_SOLVER::GPUSolver<T> *solver_ = nullptr;
    DEVICE device_ = DEVICE::CPU;
    std::vector<T> data_;
    std::vector<size_t> shape_;
    std::vector<size_t> strides_;
    bool requires_grad_;
    cl::Buffer gpu_data_;
    bool on_gpu_ = false;

    [[nodiscard]] size_t size_eval(const std::vector<size_t> &shape) {
        return std::accumulate(
            shape.begin(), shape.end(), 1ULL, std::multiplies<size_t>()
        );
    }

    void strides_eval() {
        strides_.resize(shape_.size());
        size_t stride = 1;
        for (size_t i = shape_.size(); i >= 1; --i) {
            strides_[i - 1] = stride;
            stride *= shape_[i - 1];
        }
    }

public:
    void to_gpu() {
        solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
        device_ = DEVICE::GPU;
        if (!on_gpu_) {
            gpu_data_ =
                cl::Buffer(solver_->context, data_.begin(), data_.end(), true);
            on_gpu_ = true;
        }
    }

    void to_cpu() {
        device_ = DEVICE::CPU;
        if (on_gpu_) {
            solver_->queue.enqueueReadBuffer(
                gpu_data_, CL_TRUE, 0, sizeof(T) * data_.size(), data_.data()
            );
            on_gpu_ = false;
        }
    }

    [[nodiscard]] const std::vector<size_t> &get_shape() const {
        return shape_;
    }

    Tensor(
        const std::vector<size_t> &shape,
        DEVICE device = DEVICE::CPU,
        bool req = false
    )
        : shape_(shape), device_(device), requires_grad_(req) {
        strides_eval();
        data_.resize(size_eval(shape));
        if (device_ == DEVICE::GPU) {
            solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
            to_gpu();
        }
    }

    Tensor(
        const std::vector<size_t> &shape,
        const std::vector<T> &data,
        DEVICE device = DEVICE::CPU,
        bool req = false
    )
        : shape_(shape), data_(data), device_(device), requires_grad_(req) {
        strides_eval();
        if (device_ == DEVICE::GPU) {
            solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
            to_gpu();
        }
    }

    [[nodiscard]] T &at(const std::vector<size_t> &indices) {
        if (on_gpu_) {
            solver_->queue.enqueueReadBuffer(
                gpu_data_, CL_TRUE, 0, sizeof(T) * data_.size(), data_.data()
            );
        }
        size_t offset = 0;
        for (size_t i = 0; i < indices.size(); ++i) {
            offset += indices[i] * strides_[i];
        }
        return data_[offset];
    }

    [[nodiscard]] const T &at(const std::vector<size_t> &indices) const {
        if (on_gpu_) {
            solver_->queue.enqueueReadBuffer(
                gpu_data_, CL_TRUE, 0, sizeof(T) * data_.size(), data_.data()
            );
        }
        size_t offset = 0;
        for (size_t i = 0; i < indices.size(); ++i) {
            offset += indices[i] * strides_[i];
        }
        return data_[offset];
    }

    [[nodiscard]] T &operator()(const std::vector<size_t> &indices) {
        return at(indices);
    }

    [[nodiscard]] const T &operator()(const std::vector<size_t> &indices) const {
        return at(indices);
    }

    void print_recursive(size_t dim, size_t offset) const {
        if (dim == shape_.size() - 1) {
            std::cout << "[ ";
            for (size_t i = 0; i < shape_[dim]; ++i) {
                std::cout << data_[offset + i * strides_[dim]] << " ";
            }
            std::cout << "]";
            return;
        }

        std::cout << "[";
        for (size_t i = 0; i < shape_[dim]; ++i) {
            if (i > 0) {
                std::cout << "\n";
                for (size_t k = 0; k <= dim; ++k) {
                    std::cout << " ";
                }
            }
            print_recursive(dim + 1, offset + i * strides_[dim]);
        }
        std::cout << "]";
    }

    void print() {
        if (on_gpu_) {
            solver_->queue.enqueueReadBuffer(
                gpu_data_, CL_TRUE, 0, sizeof(T) * data_.size(), data_.data()
            );
        }
        if (data_.empty()) {
            std::cout << "[]\n";
            return;
        }
        print_recursive(0, 0);
        std::cout << "\n";
    }

    [[nodiscard]] Tensor<T> operator+(const Tensor<T> &other) const {
        Tensor<T> result(shape_, device_);
        if (device_ == DEVICE::CPU) {
            add_vectors_simd(
                data_.data(), other.data_.data(), result.data_.data(),
                data_.size()
            );
        } else {
            result.gpu_data_ = cl::Buffer(
                solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * data_.size()
            );
            result.on_gpu_ = true;

            cl::Kernel kernel = solver_->getArithKernel("vec_add");
            kernel.setArg(0, gpu_data_);
            kernel.setArg(1, other.gpu_data_);
            kernel.setArg(2, result.gpu_data_);
            kernel.setArg(3, static_cast<int>(data_.size()));

            solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(data_.size())
            );
            solver_->queue.finish();
        }
        return result;
    }

    Tensor<T> &operator+=(const Tensor<T> &other) {
        if (requires_grad_ || other.requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (device_ == DEVICE::CPU) {
            add_vectors_simd(
                data_.data(), other.data_.data(), data_.data(), data_.size()
            );
        } else {
            cl::Kernel kernel = solver_->getArithKernel("vec_add");
            kernel.setArg(0, gpu_data_);
            kernel.setArg(1, other.gpu_data_);
            kernel.setArg(2, gpu_data_);
            kernel.setArg(3, static_cast<int>(data_.size()));

            solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(data_.size())
            );
            solver_->queue.finish();
        }
        return *this;
    }

    [[nodiscard]] Tensor<T> operator*(const Tensor<T> &other) const {
        Tensor<T> result(shape_, device_);
        if (device_ == DEVICE::CPU) {
            mul_vectors_simd(
                data_.data(), other.data_.data(), result.data_.data(),
                data_.size()
            );
        } else {
            result.gpu_data_ = cl::Buffer(
                solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * data_.size()
            );
            result.on_gpu_ = true;

            cl::Kernel kernel = solver_->getArithKernel("vec_mul");
            kernel.setArg(0, gpu_data_);
            kernel.setArg(1, other.gpu_data_);
            kernel.setArg(2, result.gpu_data_);
            kernel.setArg(3, static_cast<int>(data_.size()));

            solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(data_.size())
            );
            solver_->queue.finish();
        }
        return result;
    }

    Tensor<T> &operator*=(const Tensor<T> &other) {
        if (requires_grad_ || other.requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (device_ == DEVICE::CPU) {
            mul_vectors_simd(
                data_.data(), other.data_.data(), data_.data(), data_.size()
            );
        } else {
            cl::Kernel kernel = solver_->getArithKernel("vec_mul");
            kernel.setArg(0, gpu_data_);
            kernel.setArg(1, other.gpu_data_);
            kernel.setArg(2, gpu_data_);
            kernel.setArg(3, static_cast<int>(data_.size()));

            solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(data_.size())
            );
            solver_->queue.finish();
        }
        return *this;
    }

    [[nodiscard]] Tensor<T> operator-(const Tensor<T> &other) const {
        Tensor<T> result(shape_, device_);
        if (device_ == DEVICE::CPU) {
            sub_vectors_simd(
                data_.data(), other.data_.data(), result.data_.data(),
                data_.size()
            );
        } else {
            result.gpu_data_ = cl::Buffer(
                solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * data_.size()
            );
            result.on_gpu_ = true;

            cl::Kernel kernel = solver_->getArithKernel("vec_sub");
            kernel.setArg(0, gpu_data_);
            kernel.setArg(1, other.gpu_data_);
            kernel.setArg(2, result.gpu_data_);
            kernel.setArg(3, static_cast<int>(data_.size()));

            solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(data_.size())
            );
            solver_->queue.finish();
        }
        return result;
    }

    Tensor<T> &operator-=(const Tensor<T> &other) {
        if (requires_grad_ || other.requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (device_ == DEVICE::CPU) {
            sub_vectors_simd(
                data_.data(), other.data_.data(), data_.data(), data_.size()
            );
        } else {
            cl::Kernel kernel = solver_->getArithKernel("vec_sub");
            kernel.setArg(0, gpu_data_);
            kernel.setArg(1, other.gpu_data_);
            kernel.setArg(2, gpu_data_);
            kernel.setArg(3, static_cast<int>(data_.size()));

            solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(data_.size())
            );
            solver_->queue.finish();
        }
        return *this;
    }

    [[nodiscard]] Tensor<T> operator/(const Tensor<T> &other) const {
        Tensor<T> result(shape_, device_);
        if (device_ == DEVICE::CPU) {
            div_vectors_simd(
                data_.data(), other.data_.data(), result.data_.data(),
                data_.size()
            );
        } else {
            result.gpu_data_ = cl::Buffer(
                solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * data_.size()
            );
            result.on_gpu_ = true;

            cl::Kernel kernel = solver_->getArithKernel("vec_div");
            kernel.setArg(0, gpu_data_);
            kernel.setArg(1, other.gpu_data_);
            kernel.setArg(2, result.gpu_data_);
            kernel.setArg(3, static_cast<int>(data_.size()));

            solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(data_.size())
            );
            solver_->queue.finish();
        }
        return result;
    }

    Tensor<T> &operator/=(const Tensor<T> &other) {
        if (requires_grad_ || other.requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (device_ == DEVICE::CPU) {
            div_vectors_simd(
                data_.data(), other.data_.data(), data_.data(), data_.size()
            );
        } else {
            cl::Kernel kernel = solver_->getArithKernel("vec_div");
            kernel.setArg(0, gpu_data_);
            kernel.setArg(1, other.gpu_data_);
            kernel.setArg(2, gpu_data_);
            kernel.setArg(3, static_cast<int>(data_.size()));

            solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(data_.size())
            );
            solver_->queue.finish();
        }
        return *this;
    }

    [[nodiscard]] T reduction() {
        if (device_ == DEVICE::CPU) {
            return reduction_simd(data_.data(), data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
    }

    [[nodiscard]] Tensor<T> relu() const {
        Tensor<T> result(shape_, data_, device_);
        if (device_ == DEVICE::CPU) {
            relu_simd(result.data_.data(), result.data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
        return result;
    }

    void relu_inplace() {
        if (requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (device_ == DEVICE::CPU) {
            relu_simd(data_.data(), data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
    }

    [[nodiscard]] Tensor<T> selu() const {
        Tensor<T> result(shape_, data_, device_);
        if (device_ == DEVICE::CPU) {
            rational_silu_simd(result.data_.data(), result.data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
        return result;
    }

    void selu_inplace() {
        if (requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (device_ == DEVICE::CPU) {
            rational_silu_simd(data_.data(), data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
    }

    [[nodiscard]] Tensor<T> sigmoid() const {
        Tensor<T> result(shape_, data_, device_);
        if (device_ == DEVICE::CPU) {
            rational_sigmoid_simd(result.data_.data(), result.data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
        return result;
    }

    void sigmoid_inplace() {
        if (requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (device_ == DEVICE::CPU) {
            rational_sigmoid_simd(data_.data(), data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
    }

    [[nodiscard]] Tensor<T> matmul(const Tensor<T> &other) const {
        if (shape_.size() != 2 || other.shape_.size() != 2) {
            throw std::runtime_error("Not 2d not implemented yet");
        }
        size_t m = shape_[0];
        size_t k1 = shape_[1];
        size_t k2 = other.shape_[0];
        if (k1 != k2) {
            throw std::runtime_error("Ill-formed shapes");
        }
        size_t n = other.shape_[1];
        Tensor<T> result(
            {m, n}, device_, requires_grad_ || other.requires_grad_
        );

        if (device_ == DEVICE::CPU) {
            for (size_t i = 0; i < m; ++i) {
                for (size_t j = 0; j < n; ++j) {
                    T sum = 0;
                    std::vector<T> col(k1);
                    for (size_t k = 0; k < k1; ++k) {
                        col[k] = other.data_[k * n + j];
                    }
                    mul_vectors_simd(
                        &data_[i * k1], col.data(), col.data(), k1
                    );

                    result.data_[i * n + j] = reduction_simd(col.data(), k1);
                }
            }
        } else {
            result.gpu_data_ = cl::Buffer(
                solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * m * n
            );
            result.on_gpu_ = true;

            cl::Kernel kernel = solver_->getMatMulKernel("matmul");
            kernel.setArg(0, gpu_data_);
            kernel.setArg(1, other.gpu_data_);
            kernel.setArg(2, result.gpu_data_);
            kernel.setArg(3, static_cast<int>(m));
            kernel.setArg(4, static_cast<int>(k1));
            kernel.setArg(5, static_cast<int>(n));

            cl::NDRange global(m, n);

            solver_->queue.enqueueNDRangeKernel(kernel, cl::NullRange, global);
            solver_->queue.finish();
        }
        return result;
    }
};
}  // namespace MyTensor
#endif