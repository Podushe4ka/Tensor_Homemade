#ifndef SIMD_SCALAR_OPERATIONS_HPP_
#define SIMD_SCALAR_OPERATIONS_HPP_

#include <hwy/highway.h>

namespace hn = hwy::HWY_NAMESPACE;
template <typename T>
using VecT = typename hn::Vec<hn::ScalableTag<T>>;
template <typename T>
using OpPtr = VecT<T> (*)(VecT<T>, VecT<T>);

template<typename T>
void operate_vectors_simd(const T* a, const T* b, T* c, size_t n, OpPtr<T> op) {
    using D = hn::ScalableTag<T>;
    constexpr D d;
    const size_t lanes = hn::Lanes(d);
    size_t i = 0;
    for(; i + lanes <= n; i += lanes) {
        auto av = hn::LoadU(d, &a[i]);
        auto bv = hn::LoadU(d, &b[i]);
        auto cv = op(av, bv);
        hn::StoreU(cv, d, &c[i]);
    }
    const auto remain = n - i;
    if (remain > 0) {
        auto av = hn::LoadN(d, &a[i], remain);
        auto bv = hn::LoadN(d, &b[i], remain);
        auto cv = op(av, bv);
        hn::StoreN(cv, d, &c[i], remain);
    }
}

template<typename T>
void add_vectors_simd(const T* a, const T* b, T* c, size_t n) {
    operate_vectors_simd(a,b,c,n, hn::Add);
}

template<typename T>
void mul_vectors_simd(const T* a, const T* b, T* c, size_t n) {
    operate_vectors_simd(a,b,c,n, hn::Mul);
}

template<typename T>
void div_vectors_simd(const T* a, const T* b, T* c, size_t n) {
    operate_vectors_simd(a,b,c,n, hn::Div);
}

template<typename T>
void sub_vectors_simd(const T* a, const T* b, T* c, size_t n) {
    operate_vectors_simd(a,b,c,n, hn::Sub);
}

template<typename T>
void add_vectors_scalar(const T* a, const T* b, T* c, size_t n){
    for (size_t i = 0; i < n; ++i){
        c[i] = a[i] + b[i];
    }
}

template<typename T>
void mul_vectors_scalar(const T* a, const T* b, T* c, size_t n){
    for (size_t i = 0; i < n; ++i){
        c[i] = a[i] * b[i];
    }
}

template<typename T>
void sub_vectors_scalar(const T* a, const T* b, T* c, size_t n){
    for (size_t i = 0; i < n; ++i){
        c[i] = a[i] - b[i];
    }
}

template<typename T>
void div_vectors_scalar(const T* a, const T* b, T* c, size_t n){
    for (size_t i = 0; i < n; ++i){
        c[i] = a[i] / b[i];
    }
}

#endif