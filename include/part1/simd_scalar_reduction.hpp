#ifndef SIMD_SCALAR_REDUCTION_HPP_
#define SIMD_SCALAR_REDUCTION_HPP_

#include <hwy/highway.h>

namespace hn = hwy::HWY_NAMESPACE;
template<typename T>
T reduction_simd(const T* a, size_t n) {
    using D = hn::ScalableTag<T>;
    constexpr D d;
    const size_t lanes = hn::Lanes(d);
    size_t i = 0;
    auto v_sum = hn::Zero(d);
    for(; i + lanes <= n; i += lanes) {
        auto bv = hn::LoadU(d, &a[i]);
        v_sum += bv;
    }
    T sum = hn::ReduceSum(d, v_sum);
    for (; i < n; ++i) {
        sum += a[i];
    }
    return sum;
}

template<typename T>
T reduction_scalar(const T* a, size_t n) {
    T sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += a[i];
    }
    return sum;
}
#endif