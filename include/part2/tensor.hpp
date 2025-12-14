#ifndef TENSOR_HPP_
#define TENSOR_HPP_

#include <vector>
#include <numeric>
#include "../part1/simd_scalar_operations.hpp"
#include "../part1/simd_scalar_reduction.hpp"
#include "../part1/simd_scalar_activate.hpp"

namespace MyTensor {
    enum class DEVICE {
        GPU = 0,
        CPU = 1
    };

    template<typename T>
    class Tensor {
        private:
        DEVICE device_ = DEVICE::CPU;
        std::vector<T> data_;
        std::vector<size_t> shape_;
        std::vector<size_t> strides_;
        bool requires_grad_;

        size_t size_eval(const std::vector<size_t> &shape){
            return std::accumulate(shape.begin(), shape.end(), 1ULL, std::multiplies<size_t>());
        }
        void strides_eval(){
            strides_.resize(shape_.size());
            size_t stride = 1;
            for (size_t i = shape_.size(); i >= 1; --i) {
                strides_[i - 1] = stride;
                stride *= shape_[i - 1];
            }
        }
        public:
        Tensor(const std::vector<size_t> &shape, DEVICE device = DEVICE::CPU, bool req = false) : shape_(shape), device_(device), requires_grad_(req) {
            strides_eval();
            data_.resize(size_eval(shape));
        }
        Tensor(const std::vector<size_t>& shape, const std::vector<T>& data, DEVICE device = DEVICE::CPU, bool req = false)
        : shape_(shape), data_(data), device_(device), requires_grad_(req) {
            strides_eval();
        }
        T& at(const std::vector<size_t>& indices) {
            size_t offset = 0;
            for (size_t i = 0; i < indices.size(); ++i) {
                offset += indices[i] * strides_[i];
            }
            return data_[offset];
        }    
        const T& at(const std::vector<size_t>& indices) const {
            size_t offset = 0;
            for (size_t i = 0; i < indices.size(); ++i) {
                offset += indices[i] * strides_[i];
            }
            return data_[offset];
        }
        T& operator()(const std::vector<size_t>& indices) {
            return at(indices);
        }

        const T& operator()(const std::vector<size_t>& indices) const {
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
                    for (size_t k = 0; k <= dim; ++k)
                        std::cout << " ";
                }
                print_recursive(dim + 1, offset + i * strides_[dim]);
            }
            std::cout << "]";
        }
        void print() const {
            if (data_.empty()) {
                std::cout << "[]\n";
                return;
            }
            print_recursive(0, 0);
            std::cout << "\n";
        }
        Tensor<T> operator+(const Tensor<T>& other) const {
            Tensor<T> result(shape_, device_);
            if (device_ == DEVICE::CPU){
                add_vectors_simd(data_.data(), other.data_.data(), result.data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }           
            return result;
        }
        Tensor<T>& operator+=(const Tensor<T>& other) {
            if (requires_grad_ || other.requires_grad_){
                throw std::runtime_error("For graph not good, redo");
            }
            if (device_ == DEVICE::CPU){
                add_vectors_simd(data_.data(), other.data_.data(), data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }
            return *this;
        }
        Tensor<T> operator*(const Tensor<T>& other) const {
            Tensor<T> result(shape_, device_);
            if (device_ == DEVICE::CPU){
                mul_vectors_simd(data_.data(), other.data_.data(), result.data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }           
            return result;
        }
        Tensor<T>& operator*=(const Tensor<T>& other) {
            if (requires_grad_ || other.requires_grad_){
                throw std::runtime_error("For graph not good, redo");
            }
            if (device_ == DEVICE::CPU){
                mul_vectors_simd(data_.data(), other.data_.data(), data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }           
            return *this;
        }
        Tensor<T> operator-(const Tensor<T>& other) const {
            Tensor<T> result(shape_, device_);
            if (device_ == DEVICE::CPU){
                sub_vectors_simd(data_.data(), other.data_.data(), result.data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }           
            return result;
        }
        Tensor<T>& operator-=(const Tensor<T>& other) {
            if (requires_grad_ || other.requires_grad_){
                throw std::runtime_error("For graph not good, redo");
            }
            if (device_ == DEVICE::CPU){
                sub_vectors_simd(data_.data(), other.data_.data(), data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }           
            return *this;
        }
        Tensor<T> operator/(const Tensor<T>& other) const {
            Tensor<T> result(shape_, device_);
            if (device_ == DEVICE::CPU){
                div_vectors_simd(data_.data(), other.data_.data(), result.data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }           
            return result;
        }
        Tensor<T>& operator/=(const Tensor<T>& other) {
            if (requires_grad_ || other.requires_grad_){
                throw std::runtime_error("For graph not good, redo");
            }
            if (device_ == DEVICE::CPU){
                div_vectors_simd(data_.data(), other.data_.data(), data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }           
            return *this;
        }
        T reduction() {
            if (device_ == DEVICE::CPU){
                return reduction_simd(data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }
        }
        Tensor<T> relu() const {
            Tensor<T> result(shape_, data_, device_);
            if (device_ == DEVICE::CPU) {
                relu_simd(result.data_.data(), result.data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }
            return result;
        }
        void relu_inplace() {
            if (requires_grad_){
                throw std::runtime_error("For graph not good, redo");
            }
            if (device_ == DEVICE::CPU) {
                relu_simd(data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }
        }   
        Tensor<T> selu() const {
            Tensor<T> result(shape_, data_, device_);
            if (device_ == DEVICE::CPU) {
                rational_silu_simd(result.data_.data(), result.data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }
            return result;
        }
        void selu_inplace() {
            if (requires_grad_){
                throw std::runtime_error("For graph not good, redo");
            }
            if (device_ == DEVICE::CPU) {
                rational_silu_simd(data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }
        }   
        Tensor<T> sigmoid() const {
            Tensor<T> result(shape_, data_, device_);
            if (device_ == DEVICE::CPU) {
                rational_sigmoid_simd(result.data_.data(), result.data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }
            return result;
        }
        void sigmoid_inplace() {
            if (requires_grad_){
                throw std::runtime_error("For graph not good, redo");
            }
            if (device_ == DEVICE::CPU) {
                rational_sigmoid_simd(data_.data(), data_.size());
            } else {
                throw std::runtime_error("Not implemented yet");
            }
        }   
    };
}
#endif