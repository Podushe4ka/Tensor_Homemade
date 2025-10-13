#ifndef SIMD_SCALAR_ACTIVATE_HPP_
#define SIMD_SCALAR_ACTIVATE_HPP_

#include <cmath>
#include <hwy/highway.h>

namespace hn = hwy::HWY_NAMESPACE;
template<typename T>
T relu_scalar(T x) {
  return x > T(0) ? x : T(0);
}

template<typename T>
T sigmoid_scalar(T x) {
  return T(1) / (T(1) + std::exp(-x));
}

template<typename T>
T silu_scalar(T x) {
  return x * sigmoid_scalar<T>(x);
}

template<typename T>
void relu_simd(T*a, size_t n){
    using D = hn::ScalableTag<T>;
    constexpr D d;
    const size_t lanes = hn::Lanes(d);
    const auto vcheck = hn::Zero(d);
    size_t i = 0;
    for(; i + lanes <= n; i += lanes){
        auto v = hn::LoadU(d, &a[i]);
        auto vrelu = hn::Max(v, vcheck);
        hn::StoreU(vrelu, d, &a[i]);
    }
    for(; i < n; ++i) {
        a[i] = relu_scalar<T>(a[i]);
    }
}

template<typename T>
void rational_sigmoid_simd(T*a, size_t n){ // 1/2 * (1 + x/(1+|x|))
    using D = hn::ScalableTag<T>;
    constexpr D d;
    const size_t lanes = hn::Lanes(d);
    const auto ones = hn::Set(d, T(1));
    const auto twos = hn::Set(d, T(2));
    size_t i = 0;
    for(; i + lanes <= n; i += lanes){
        auto v = hn::LoadU(d, &a[i]);
        auto denom = ones + hn::Abs(v);
        auto frac = v / denom + ones;
        auto cv = frac / twos;
        hn::StoreU(cv, d, &a[i]);
    }
    for(; i < n; ++i) {
        a[i] = (1+a[i]/(1+std::abs(a[i])))/2;
    }
}

template<typename T>
void rational_silu_simd(T*a, size_t n){ // 1/2 * (1 + x/(1+|x|)) * x
    using D = hn::ScalableTag<T>;
    constexpr D d;
    const size_t lanes = hn::Lanes(d);
    const auto ones = hn::Set(d, T(1));
    const auto twos = hn::Set(d, T(2));
    size_t i = 0;
    for(; i + lanes <= n; i += lanes){
        auto v = hn::LoadU(d, &a[i]);
        auto denom = ones + hn::Abs(v);
        auto frac = v / denom + ones;
        auto cv = (frac / twos) * v;
        hn::StoreU(cv, d, &a[i]);
    }
    for(; i < n; ++i) {
        a[i] = a[i]*(1+a[i]/(1+std::abs(a[i])))/2;
    }
}

#endif