#ifndef TENSOR_HPP_
#define TENSOR_HPP_

#include <numeric>
#include <vector>
#include <memory>
#include <functional>
#include <unordered_set>
#include <array>
#include <stdexcept>
#include <iostream>
#include <algorithm>
#include "simd_scalar_activate.hpp"
#include "simd_scalar_operations.hpp"
#include "simd_scalar_reduction.hpp"
#include "GPU_Solver.hpp"

namespace MyTensor {
enum class DEVICE { GPU = 0, CPU = 1 };

template <typename T>
class Tensor {
private:
    struct Impl;
    std::shared_ptr<Impl> impl_;

    struct Impl {
        std::vector<T> data_; 
        std::vector<size_t> shape_;
        std::vector<size_t> strides_;
        DEVICE device_ = DEVICE::CPU;

        GPU_SOLVER::GPUSolver<T> *solver_ = nullptr;
        cl::Buffer gpu_data_;
        bool on_gpu_ = false;

        bool requires_grad_ = false;
        std::shared_ptr<std::vector<T>> grad_;
        std::vector<std::shared_ptr<Impl>> parents_;
        enum class OpType : int { NONE = 0, ADD = 1, SUB = 2, MUL = 3, DIV = 4, MATMUL = 5 } op_ = OpType::NONE;

        Impl() = default;

        Impl(const std::vector<size_t>& shape, DEVICE device = DEVICE::CPU)
            : shape_(shape), device_(device) {
            compute_strides();
            data_.resize(size_eval(shape));
        }

        Impl(const std::vector<size_t>& shape, const std::vector<T>& data, DEVICE device = DEVICE::CPU)
            : shape_(shape), data_(data), device_(device) {
            if (size_eval(shape) != data_.size())
                throw std::runtime_error("shape/data size mismatch");
            compute_strides();
        }

        [[nodiscard]] size_t size_eval(const std::vector<size_t> &shape) {
            return std::accumulate(
                shape.begin(), shape.end(), 1ULL, std::multiplies<size_t>()
            );
        }

        void compute_strides() {
            strides_.resize(shape_.size());
            size_t stride = 1;
            for (size_t i = shape_.size(); i >= 1; --i) {
                strides_[i - 1] = stride;
                stride *= shape_[i - 1];
            }
        }

        void to_gpu() {
            if (device_ == DEVICE::GPU && on_gpu_) return;
            if (!solver_) solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
            device_ = DEVICE::GPU;
            gpu_data_ = cl::Buffer(solver_->context, data_.begin(), data_.end(), true);
            on_gpu_ = true;
        }

        void to_cpu() {
            if (device_ != DEVICE::GPU || !on_gpu_) {
                device_ = DEVICE::CPU;
                on_gpu_ = false;
                return;
            }
            if (!solver_) solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
            device_ = DEVICE::CPU;
            solver_->queue.enqueueReadBuffer(gpu_data_, CL_TRUE, 0, sizeof(T) * data_.size(), data_.data());
            on_gpu_ = false;
        }

        void read_gpu_to_cpu_buffer(std::vector<T> &out) {
            if (device_ == DEVICE::GPU && on_gpu_) {
                if (!solver_) solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
                out.resize(data_.size());
                solver_->queue.enqueueReadBuffer(gpu_data_, CL_TRUE, 0, sizeof(T) * out.size(), out.data());
            } else {
                out = data_;
            }
        }

        void ensure_grad() {
            if (!grad_) {
                grad_ = std::make_shared<std::vector<T>>(data_.size());
                std::fill(grad_->begin(), grad_->end(), static_cast<T>(0));
            }
        }
        void zero_grad() {
            if (grad_) std::fill(grad_->begin(), grad_->end(), static_cast<T>(0));
        }
    };

    using BackwardFn = std::function<void(std::shared_ptr<Impl>&)>;

    static void backward_add(std::shared_ptr<Impl>& node) {
        size_t n = node->data_.size();
        auto a = node->parents_[0];
        auto b = node->parents_[1];
        if (a && a->requires_grad_) {
            a->ensure_grad();
            add_vectors_simd(node->grad_->data(), a->grad_->data(), a->grad_->data(), n);
        }
        if (b && b->requires_grad_) {
            b->ensure_grad();
            add_vectors_simd(node->grad_->data(), b->grad_->data(), b->grad_->data(), n);
        }
    }

    static void backward_sub(std::shared_ptr<Impl>& node) {
        size_t n = node->data_.size();
        auto a = node->parents_[0];
        auto b = node->parents_[1];
        if (a && a->requires_grad_) {
            a->ensure_grad();
            add_vectors_simd(node->grad_->data(), a->grad_->data(), a->grad_->data(), n);
        }
        if (b && b->requires_grad_) {
            b->ensure_grad();
            std::vector<T> tmp(n);
            for (size_t i = 0; i < n; ++i) tmp[i] = -(*node->grad_)[i];
            add_vectors_simd(tmp.data(), b->grad_->data(), b->grad_->data(), n);
        }
    }

    static void backward_mul(std::shared_ptr<Impl>& node) {
        size_t n = node->data_.size();
        auto a = node->parents_[0];
        auto b = node->parents_[1];
        if (!a || !b) return;

        std::vector<T> a_cpu, b_cpu;
        a->read_gpu_to_cpu_buffer(a_cpu);
        b->read_gpu_to_cpu_buffer(b_cpu);

        if (a->requires_grad_) {
            a->ensure_grad();
            std::vector<T> tmp(n);
            mul_vectors_simd(b_cpu.data(), node->grad_->data(), tmp.data(), n); // b * dz
            add_vectors_simd(tmp.data(), a->grad_->data(), a->grad_->data(), n);
        }
        if (b->requires_grad_) {
            b->ensure_grad();
            std::vector<T> tmp(n);
            mul_vectors_simd(a_cpu.data(), node->grad_->data(), tmp.data(), n); // a * dz
            add_vectors_simd(tmp.data(), b->grad_->data(), b->grad_->data(), n);
        }
    }

    static void backward_div(std::shared_ptr<Impl>& node) {
        size_t n = node->data_.size();
        auto a = node->parents_[0];
        auto b = node->parents_[1];
        if (!a || !b) return;

        std::vector<T> a_cpu, b_cpu;
        a->read_gpu_to_cpu_buffer(a_cpu);
        b->read_gpu_to_cpu_buffer(b_cpu);

        if (a->requires_grad_) {
            a->ensure_grad();
            std::vector<T> tmp(n);
            div_vectors_simd(node->grad_->data(), b_cpu.data(), tmp.data(), n); 
            add_vectors_simd(tmp.data(), a->grad_->data(), a->grad_->data(), n);
        }
        if (b->requires_grad_) {
            b->ensure_grad();
            std::vector<T> tmp(n), b2(n);
            mul_vectors_simd(b_cpu.data(), b_cpu.data(), b2.data(), n);  
            div_vectors_simd(a_cpu.data(), b2.data(), tmp.data(), n);   
            mul_vectors_simd(tmp.data(), node->grad_->data(), tmp.data(), n);
            for (size_t i = 0; i < n; ++i) tmp[i] = -tmp[i];
            add_vectors_simd(tmp.data(), b->grad_->data(), b->grad_->data(), n);
        }
    }

    inline static const std::array<BackwardFn, 6> backward_table_ = {
        [](std::shared_ptr<Impl>&){},
        [](std::shared_ptr<Impl>& node){ backward_add(node); },
        [](std::shared_ptr<Impl>& node){ backward_sub(node); },
        [](std::shared_ptr<Impl>& node){ backward_mul(node); },
        [](std::shared_ptr<Impl>& node){ backward_div(node); }
    };

    static void build_topo(std::shared_ptr<Impl> root, std::vector<std::shared_ptr<Impl>>& topo) {
        std::unordered_set<Impl*> visited;
        std::function<void(std::shared_ptr<Impl>)> dfs = [&](std::shared_ptr<Impl> node) {
            if (!node) return;
            if (visited.count(node.get())) return;
            visited.insert(node.get());
            for (auto &p : node->parents_) dfs(p);
            topo.push_back(node);
        };
        dfs(root);
    }

public:
    Tensor() = default;

    Tensor(const std::vector<size_t> &shape, DEVICE device = DEVICE::CPU, bool req = false) {
        impl_ = std::make_shared<Impl>(shape, device);
        impl_->device_ = device;
        impl_->requires_grad_ = req;
        if (device == DEVICE::GPU) {
            impl_->to_gpu();
        }
        if (req) impl_->ensure_grad();
    }

    Tensor(const std::vector<size_t> &shape, const std::vector<T> &data, DEVICE device = DEVICE::CPU, bool req = false) {
        impl_ = std::make_shared<Impl>(shape, data, device);
        impl_->device_ = device;
        impl_->requires_grad_ = req;
        if (device == DEVICE::GPU) {
            impl_->to_gpu();
        }
        if (req) impl_->ensure_grad();
    }

    Tensor(const Tensor& other) = default;
    Tensor(Tensor&& other) noexcept = default;
    Tensor& operator=(const Tensor& other) = default;
    Tensor& operator=(Tensor&& other) noexcept = default;

    void ensure_impl() const {
        if (!impl_) throw std::runtime_error("Accessing empty Tensor");
    }

    void to_gpu() { 
        ensure_impl();
        impl_->to_gpu();
    }
    void to_cpu() {
        ensure_impl();
        impl_->to_cpu();
    }

    [[nodiscard]] const std::vector<size_t> &get_shape() const {
        ensure_impl();
        return impl_->shape_;
    }

    T* data_ptr() {
        ensure_impl();
        if (impl_->device_ == DEVICE::GPU && impl_->on_gpu_) {
            impl_->to_cpu();
        }
        return impl_->data_.data();
    }
    const T* data_ptr() const {
        ensure_impl();
        if (impl_->device_ == DEVICE::GPU && impl_->on_gpu_) {
            const_cast<Impl*>(impl_.get())->to_cpu();
        }
        return impl_->data_.data();
    }

    [[nodiscard]] T &at(const std::vector<size_t> &indices) {
        ensure_impl();
        if (impl_->device_ == DEVICE::GPU && impl_->on_gpu_) {
            impl_->to_cpu();
        }
        size_t offset = 0;
        for (size_t i = 0; i < indices.size(); ++i) offset += indices[i] * impl_->strides_[i];
        return impl_->data_[offset];
    }

    [[nodiscard]] const T &at(const std::vector<size_t> &indices) const {
        ensure_impl();
        if (impl_->device_ == DEVICE::GPU && impl_->on_gpu_) {
            const_cast<Impl*>(impl_.get())->to_cpu();
        }
        size_t offset = 0;
        for (size_t i = 0; i < indices.size(); ++i) offset += indices[i] * impl_->strides_[i];
        return impl_->data_[offset];
    }

    [[nodiscard]] T &operator()(const std::vector<size_t> &indices) { return at(indices); }
    [[nodiscard]] const T &operator()(const std::vector<size_t> &indices) const { return at(indices); }

    void print_recursive(size_t dim, size_t offset) const {
        ensure_impl();
        if (impl_->device_ == DEVICE::GPU && impl_->on_gpu_) {
            const_cast<Impl*>(impl_.get())->to_cpu();
        }
        if (dim == impl_->shape_.size() - 1) {
            std::cout << "[ ";
            for (size_t i = 0; i < impl_->shape_[dim]; ++i) {
                std::cout << impl_->data_[offset + i * impl_->strides_[dim]] << " ";
            }
            std::cout << "]";
            return;
        }

        std::cout << "[";
        for (size_t i = 0; i < impl_->shape_[dim]; ++i) {
            if (i > 0) {
                std::cout << "\n";
                for (size_t k = 0; k <= dim; ++k) std::cout << " ";
            }
            print_recursive(dim + 1, offset + i * impl_->strides_[dim]);
        }
        std::cout << "]";
    }

    void print() {
        ensure_impl();
        if (impl_->device_ == DEVICE::GPU && impl_->on_gpu_) {
            impl_->to_cpu();
        }
        if (impl_->data_.empty()) {
            std::cout << "[]\n";
            return;
        }
        print_recursive(0, 0);
        std::cout << "\n";
    }

    bool requires_grad() const { ensure_impl(); return impl_->requires_grad_; }
    void set_requires_grad(bool v) { ensure_impl(); impl_->requires_grad_ = v; if (v) impl_->ensure_grad(); }

    Tensor<T> grad() const {
        ensure_impl();
        if (!impl_->grad_) return Tensor<T>();

        Tensor<T> out(impl_->shape_, impl_->grad_ ? *impl_->grad_ : std::vector<T>{});

        out.impl_->requires_grad_ = false;
        out.impl_->parents_.clear();
        out.impl_->op_ = Impl::OpType::NONE;
        return out;
    }

    void backward() {
        ensure_impl();
        if (!impl_->requires_grad_) throw std::runtime_error("Called backward() on tensor with requires_grad = false");

        impl_->ensure_grad();
        std::fill(impl_->grad_->begin(), impl_->grad_->end(), static_cast<T>(1));

        std::vector<std::shared_ptr<Impl>> topo;
        build_topo(impl_, topo);
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            auto node = *it;
            size_t op_idx = static_cast<size_t>(node->op_);
            if (op_idx >= backward_table_.size()) continue;
            auto &fn = backward_table_[op_idx];
            fn(node);
        }
    }

    void zero_grad() {
        ensure_impl();
        if (impl_->grad_) std::fill(impl_->grad_->begin(), impl_->grad_->end(), static_cast<T>(0));
    }

    Tensor<T> operator+(const Tensor<T> &other) const {
        ensure_impl(); other.ensure_impl();
        if (impl_->shape_ != other.impl_->shape_) throw std::runtime_error("Shapes must match");
        auto result_impl = std::make_shared<Impl>(impl_->shape_, impl_->device_);
        size_t n = impl_->data_.size();

        if (impl_->device_ == DEVICE::CPU) {
            add_vectors_simd(impl_->data_.data(), other.impl_->data_.data(), result_impl->data_.data(), n);
        } else {
            result_impl->solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
            result_impl->gpu_data_ = cl::Buffer(result_impl->solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * n);
            result_impl->on_gpu_ = true;
            cl::Kernel kernel = impl_->solver_->getArithKernel("vec_add");
            kernel.setArg(0, impl_->gpu_data_);
            kernel.setArg(1, other.impl_->gpu_data_);
            kernel.setArg(2, result_impl->gpu_data_);
            kernel.setArg(3, static_cast<int>(n));
            impl_->solver_->queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(n));
            impl_->solver_->queue.finish();
        }

        Tensor<T> res;
        res.impl_ = result_impl;
        bool need_grad = impl_->requires_grad_ || other.impl_->requires_grad_;
        if (need_grad) {
            res.impl_->requires_grad_ = true;
            res.impl_->parents_ = { impl_, other.impl_ };
            res.impl_->op_ = Impl::OpType::ADD;
        }
        return res;
    }

    
    Tensor<T> &operator+=(const Tensor<T> &other) {
        ensure_impl(); other.ensure_impl();
        if (impl_->requires_grad_ || other.impl_->requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (impl_->device_ == DEVICE::CPU) {
            add_vectors_simd(
                impl_->data_.data(), other.impl_->data_.data(), impl_->data_.data(), impl_->data_.size()
            );
        } else {
            cl::Kernel kernel = impl_->solver_->getArithKernel("vec_add");
            kernel.setArg(0, impl_->gpu_data_);
            kernel.setArg(1, other.impl_->gpu_data_);
            kernel.setArg(2, impl_->gpu_data_);
            kernel.setArg(3, static_cast<int>(impl_->data_.size()));

            impl_->solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(impl_->data_.size())
            );
            impl_->solver_->queue.finish();
        }
        return *this;
    }

    Tensor<T> operator-(const Tensor<T> &other) const {
        ensure_impl(); other.ensure_impl();
        if (impl_->shape_ != other.impl_->shape_) throw std::runtime_error("Shapes must match");
        auto result_impl = std::make_shared<Impl>(impl_->shape_, impl_->device_);
        size_t n = impl_->data_.size();

        if (impl_->device_ == DEVICE::CPU) {
            sub_vectors_simd(impl_->data_.data(), other.impl_->data_.data(), result_impl->data_.data(), n);
        } else {
            result_impl->solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
            result_impl->gpu_data_ = cl::Buffer(result_impl->solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * n);
            result_impl->on_gpu_ = true;
            cl::Kernel kernel = impl_->solver_->getArithKernel("vec_sub");
            kernel.setArg(0, impl_->gpu_data_);
            kernel.setArg(1, other.impl_->gpu_data_);
            kernel.setArg(2, result_impl->gpu_data_);
            kernel.setArg(3, static_cast<int>(n));
            impl_->solver_->queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(n));
            impl_->solver_->queue.finish();
        }

        Tensor<T> res;
        res.impl_ = result_impl;
        bool need_grad = impl_->requires_grad_ || other.impl_->requires_grad_;
        if (need_grad) {
            res.impl_->requires_grad_ = true;
            res.impl_->parents_ = { impl_, other.impl_ };
            res.impl_->op_ = Impl::OpType::SUB;
        }
        return res;
    }

    Tensor<T> &operator-=(const Tensor<T> &other) {
        ensure_impl(); other.ensure_impl();
        if (impl_->requires_grad_ || other.impl_->requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (impl_->device_ == DEVICE::CPU) {
            sub_vectors_simd(
                impl_->data_.data(), other.impl_->data_.data(), impl_->data_.data(), impl_->data_.size()
            );
        } else {
            cl::Kernel kernel = impl_->solver_->getArithKernel("vec_sub");
            kernel.setArg(0, impl_->gpu_data_);
            kernel.setArg(1, other.impl_->gpu_data_);
            kernel.setArg(2, impl_->gpu_data_);
            kernel.setArg(3, static_cast<int>(impl_->data_.size()));

            impl_->solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(impl_->data_.size())
            );
            impl_->solver_->queue.finish();
        }
        return *this;
    }

    Tensor<T> operator*(const Tensor<T> &other) const {
        ensure_impl(); other.ensure_impl();
        if (impl_->shape_ != other.impl_->shape_) throw std::runtime_error("Shapes must match");
        auto result_impl = std::make_shared<Impl>(impl_->shape_, impl_->device_);
        size_t n = impl_->data_.size();

        if (impl_->device_ == DEVICE::CPU) {
            mul_vectors_simd(impl_->data_.data(), other.impl_->data_.data(), result_impl->data_.data(), n);
        } else {
            result_impl->solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
            result_impl->gpu_data_ = cl::Buffer(result_impl->solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * n);
            result_impl->on_gpu_ = true;
            cl::Kernel kernel = impl_->solver_->getArithKernel("vec_mul");
            kernel.setArg(0, impl_->gpu_data_);
            kernel.setArg(1, other.impl_->gpu_data_);
            kernel.setArg(2, result_impl->gpu_data_);
            kernel.setArg(3, static_cast<int>(n));
            impl_->solver_->queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(n));
            impl_->solver_->queue.finish();
        }

        Tensor<T> res;
        res.impl_ = result_impl;
        bool need_grad = impl_->requires_grad_ || other.impl_->requires_grad_;
        if (need_grad) {
            res.impl_->requires_grad_ = true;
            res.impl_->parents_ = { impl_, other.impl_ };
            res.impl_->op_ = Impl::OpType::MUL;
        }
        return res;
    }

    Tensor<T> &operator*=(const Tensor<T> &other) {
        ensure_impl(); other.ensure_impl();
        if (impl_->requires_grad_ || other.impl_->requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (impl_->device_ == DEVICE::CPU) {
            mul_vectors_simd(
                impl_->data_.data(), other.impl_->data_.data(), impl_->data_.data(), impl_->data_.size()
            );
        } else {
            cl::Kernel kernel = impl_->solver_->getArithKernel("vec_mul");
            kernel.setArg(0, impl_->gpu_data_);
            kernel.setArg(1, other.impl_->gpu_data_);
            kernel.setArg(2, impl_->gpu_data_);
            kernel.setArg(3, static_cast<int>(impl_->data_.size()));

            impl_->solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(impl_->data_.size())
            );
            impl_->solver_->queue.finish();
        }
        return *this;
    }

    Tensor<T> operator/(const Tensor<T> &other) const {
        ensure_impl(); other.ensure_impl();
        if (impl_->shape_ != other.impl_->shape_) throw std::runtime_error("Shapes must match");
        auto result_impl = std::make_shared<Impl>(impl_->shape_, impl_->device_);
        size_t n = impl_->data_.size();

        if (impl_->device_ == DEVICE::CPU) {
            div_vectors_simd(impl_->data_.data(), other.impl_->data_.data(), result_impl->data_.data(), n);
        } else {
            result_impl->solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
            result_impl->gpu_data_ = cl::Buffer(result_impl->solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * n);
            result_impl->on_gpu_ = true;
            cl::Kernel kernel = impl_->solver_->getArithKernel("vec_div");
            kernel.setArg(0, impl_->gpu_data_);
            kernel.setArg(1, other.impl_->gpu_data_);
            kernel.setArg(2, result_impl->gpu_data_);
            kernel.setArg(3, static_cast<int>(n));
            impl_->solver_->queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(n));
            impl_->solver_->queue.finish();
        }

        Tensor<T> res;
        res.impl_ = result_impl;
        bool need_grad = impl_->requires_grad_ || other.impl_->requires_grad_;
        if (need_grad) {
            res.impl_->requires_grad_ = true;
            res.impl_->parents_ = { impl_, other.impl_ };
            res.impl_->op_ = Impl::OpType::DIV;
        }
        return res;
    }

    Tensor<T> &operator/=(const Tensor<T> &other) {
        ensure_impl(); other.ensure_impl();
        if (impl_->requires_grad_ || other.impl_->requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (impl_->device_ == DEVICE::CPU) {
            div_vectors_simd(
                impl_->data_.data(), other.impl_->data_.data(), impl_->data_.data(), impl_->data_.size()
            );
        } else {
            cl::Kernel kernel = impl_->solver_->getArithKernel("vec_div");
            kernel.setArg(0, impl_->gpu_data_);
            kernel.setArg(1, other.impl_->gpu_data_);
            kernel.setArg(2, impl_->gpu_data_);
            kernel.setArg(3, static_cast<int>(impl_->data_.size()));

            impl_->solver_->queue.enqueueNDRangeKernel(
                kernel, cl::NullRange, cl::NDRange(impl_->data_.size())
            );
            impl_->solver_->queue.finish();
        }
        return *this;
    }

    [[nodiscard]] Tensor<T> matmul(const Tensor<T> &other) const {
        ensure_impl(); other.ensure_impl();
        if (impl_->shape_.size() != 2 || other.impl_->shape_.size() != 2)
            throw std::runtime_error("Not 2d not implemented yet");
        size_t m = impl_->shape_[0];
        size_t k1 = impl_->shape_[1];
        size_t k2 = other.impl_->shape_[0];
        if (k1 != k2) throw std::runtime_error("Ill-formed shapes");
        size_t n = other.impl_->shape_[1];

        Tensor<T> result({m, n}, impl_->device_, impl_->requires_grad_ || other.impl_->requires_grad_);
        auto result_impl = std::make_shared<Impl>(std::vector<size_t>{m,n}, impl_->device_);
        result.impl_ = result_impl;

        if (impl_->device_ == DEVICE::CPU) {
            for (size_t i = 0; i < m; ++i) {
                for (size_t j = 0; j < n; ++j) {
                    std::vector<T> col(k1);
                    for (size_t k = 0; k < k1; ++k) col[k] = other.impl_->data_[k * n + j];
                    mul_vectors_simd(&impl_->data_[i * k1], col.data(), col.data(), k1);
                    result_impl->data_[i * n + j] = reduction_simd(col.data(), k1);
                }
            }
        } else {
            result_impl->solver_ = &GPU_SOLVER::GPUSolver<T>::instance();
            result_impl->gpu_data_ = cl::Buffer(result_impl->solver_->context, CL_MEM_WRITE_ONLY, sizeof(T) * m * n);
            result_impl->on_gpu_ = true;
            cl::Kernel kernel = impl_->solver_->getMatMulKernel("matmul");
            kernel.setArg(0, impl_->gpu_data_);
            kernel.setArg(1, other.impl_->gpu_data_);
            kernel.setArg(2, result_impl->gpu_data_);
            kernel.setArg(3, static_cast<int>(m));
            kernel.setArg(4, static_cast<int>(k1));
            kernel.setArg(5, static_cast<int>(n));
            cl::NDRange global(m, n);
            impl_->solver_->queue.enqueueNDRangeKernel(kernel, cl::NullRange, global);
            impl_->solver_->queue.finish();
        }

        if (impl_->requires_grad_ || other.impl_->requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }

        return result;
    }

    [[nodiscard]] T reduction() {
        ensure_impl();
        if (impl_->device_ == DEVICE::CPU) {
            return reduction_simd(impl_->data_.data(), impl_->data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
    }

    [[nodiscard]] Tensor<T> relu() const {
        ensure_impl();
        Tensor<T> result(impl_->shape_, impl_->device_, impl_->requires_grad_);
        result.impl_->data_ = impl_->data_;
        if (impl_->device_ == DEVICE::CPU) {
            relu_simd(result.impl_->data_.data(), result.impl_->data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
        if (result.impl_->requires_grad_) {
            throw std::runtime_error("Not implemented yet");
        }
        return result;
    }

    void relu_inplace() {
        ensure_impl();
        if (impl_->requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (impl_->device_ == DEVICE::CPU) {
            relu_simd(impl_->data_.data(), impl_->data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
    }

    [[nodiscard]] Tensor<T> selu() const {
        ensure_impl();
        Tensor<T> result(impl_->shape_, impl_->data_, impl_->device_, impl_->requires_grad_);
        if (impl_->device_ == DEVICE::CPU) {
            rational_silu_simd(result.impl_->data_.data(), result.impl_->data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
        return result;
    }

    void selu_inplace() {
        ensure_impl();
        if (impl_->requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (impl_->device_ == DEVICE::CPU) {
            rational_silu_simd(impl_->data_.data(), impl_->data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
    }

    [[nodiscard]] Tensor<T> sigmoid() const {
        ensure_impl();
        Tensor<T> result(impl_->shape_, impl_->data_, impl_->device_, impl_->requires_grad_);
        if (impl_->device_ == DEVICE::CPU) {
            rational_sigmoid_simd(result.impl_->data_.data(), result.impl_->data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
        return result;
    }

    void sigmoid_inplace() {
        ensure_impl();
        if (impl_->requires_grad_) {
            throw std::runtime_error("For graph not good, redo");
        }
        if (impl_->device_ == DEVICE::CPU) {
            rational_sigmoid_simd(impl_->data_.data(), impl_->data_.size());
        } else {
            throw std::runtime_error("Not implemented yet");
        }
    }
};

} // namespace MyTensor

#endif // TENSOR_HPP_
