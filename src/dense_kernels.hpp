/***************************************************************************
 *            src/dense_kernels.hpp
 *
 *  Copyright  2026  Luca Geretti
 *
 ****************************************************************************/

/*
 *  This file is part of Ariadne ANN.
 *
 *  Ariadne ANN is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Ariadne ANN is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne ANN. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file src/dense_kernels.hpp
 *  @brief Private, checked binary64 dense row kernels for the native CPU.
 *
 *  These are checked reference and candidate primitives, adapted from the dot-product,
 *  matrix-vector and rank-one operation families of the BLAS
 *  (@cite Lawson1977BasicLinearAlgebra, @cite Dongarra1988ExtendedBLAS).
 *  They do not call a BLAS library or implement the general BLAS contract:
 *  ANN requires a fixed accumulation order and a finite result after each
 *  arithmetic step. Future optimized implementations must preserve it.
 */
#ifndef ARIADNE_ANN_DENSE_KERNELS_HPP
#define ARIADNE_ANN_DENSE_KERNELS_HPP

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#endif

namespace Ariadne::NeuralCpu::DenseKernel {

inline double finite_product(double lhs, double rhs) {
    const double value = lhs * rhs;
    if (!std::isfinite(value))
        throw std::overflow_error("Non-finite neural gradient product");
    return value;
}

inline double finite_fma(double lhs, double rhs, double initial) {
    const double value = std::fma(lhs, rhs, initial);
    if (!std::isfinite(value))
        throw std::overflow_error("Non-finite neural arithmetic result");
    return value;
}

/** @brief Ordered row dot product starting from a finite bias.
 *
 *  Specialization of the dot product (@cite Lawson1977BasicLinearAlgebra)
 *  for a row of a dense matrix-vector product (@cite Dongarra1988ExtendedBLAS).
 *  Each feature contributes exactly one checked FMA in increasing index
 *  order; no reassociation, multiple accumulators or separate final bias.
 *  @pre Equal-sized contiguous rows, with finite elements and bias.
 */
inline double affine_row(std::span<const double> weights,
                         std::span<const double> input, double bias) {
    double sum = bias;
    for (std::size_t i = 0; i < weights.size(); ++i)
        sum = finite_fma(weights[i], input[i], sum);
    return sum;
}

/** @brief Write or reduce a separately rounded, finite derivative.
 *  Do not fuse a weight product with the batch reduction.
 */
template<bool Accumulate>
inline void write_gradient(double& destination, double derivative) {
    if constexpr (Accumulate)
        destination = finite_fma(1.0, derivative, destination);
    else
        destination = derivative;
}

/** @brief Fused row contribution of a rank-one gradient and transposed matvec.
 *
 *  The two operations correspond to the rank-one update and transposed
 *  matrix-vector families in @cite Dongarra1988ExtendedBLAS. This
 *  ANN-specific scalar fusion also retains the checked backpropagation
 *  arithmetic (@cite Rumelhart1986Backpropagation).
 *
 *  For each feature in increasing index order, round and check the
 *  parameter product, write/reduce it, then update the previous adjoint
 *  by a checked FMA. Call rows in increasing output order to preserve
 *  adjoint accumulation order; call samples in increasing sample order
 *  to preserve parameter reduction order. Accumulate=false overwrites
 *  the gradient row, not the previous adjoint. No allocation or dispatch.
 *  @pre All four spans have equal length; writable destinations are
 *  disjoint from each other and from both read-only spans. The input
 *  values, weights, delta and existing accumulators are finite.
 *  @throws std::overflow_error on a nonfinite product or accumulation;
 *  operation-local destinations may then contain partial results.
 */
template<bool Accumulate>
inline void reverse_row_scalar(std::span<const double> weights,
                        std::span<const double> input, double delta,
                        std::span<double> gradient,
                        std::span<double> previous) {
    for (std::size_t i = 0; i < weights.size(); ++i) {
        write_gradient<Accumulate>(gradient[i], finite_product(delta, input[i]));
        previous[i] = finite_fma(weights[i], delta, previous[i]);
    }
}


/** @brief Test every lane of a small portable tile without short-circuiting. */
inline bool all_finite(const std::array<double, 4>& values) {
    bool finite = true;
    for (double value: values)
        finite &= std::isfinite(value);
    return finite;
}

/** @brief Four independent feature lanes of the checked reverse row.
 *
 *  This is an ANN-specific portable microkernel of the rank-one and
 *  transposed matrix-vector contributions (@cite Dongarra1988ExtendedBLAS,
 *  @cite Rumelhart1986Backpropagation). It is not a horizontal reduction.
 *  Group the independent operations by phase to expose lane parallelism
 *  to the compiler, without changing any lane's arithmetic. Keep product
 *  rounding/checks separate from gradient accumulation. All intermediate
 *  products and both kinds of accumulated results must be finite.
 *  The first failing diagnostic may differ from the scalar feature order;
 *  all failures throw overflow_error and discard the operation's result.
 *  @pre Each pointer covers four elements; the row's nonaliasing
 *  preconditions apply. No alignment beyond that of double is required.
 */
template<bool Accumulate>
inline void reverse_tile4(const double* weights, const double* input,
                          double delta, double* gradient, double* previous) {
    std::array<double, 4> derivatives;
    for (std::size_t lane = 0; lane < derivatives.size(); ++lane)
        derivatives[lane] = delta * input[lane];
    if (!all_finite(derivatives))
        throw std::overflow_error("Non-finite neural gradient product");

    if constexpr (Accumulate) {
        for (std::size_t lane = 0; lane < derivatives.size(); ++lane)
            derivatives[lane] = std::fma(1.0, derivatives[lane], gradient[lane]);
        if (!all_finite(derivatives))
            throw std::overflow_error("Non-finite neural arithmetic result");
    }

    std::array<double, 4> adjoints;
    for (std::size_t lane = 0; lane < adjoints.size(); ++lane)
        adjoints[lane] = std::fma(weights[lane], delta, previous[lane]);
    if (!all_finite(adjoints))
        throw std::overflow_error("Non-finite neural arithmetic result");

    for (std::size_t lane = 0; lane < derivatives.size(); ++lane) {
        gradient[lane] = derivatives[lane];
        previous[lane] = adjoints[lane];
    }
}

/** @brief Portable candidate using four-feature tiles and a scalar tail.
 *  Same shape, aliasing and checked arithmetic contract as
 *  reverse_row_scalar. Row and sample order are unchanged.
 *  No explicit ISA instructions, allocation or horizontal reduction.
 */
template<bool Accumulate>
inline void reverse_row_portable(std::span<const double> weights,
                                 std::span<const double> input, double delta,
                                 std::span<double> gradient,
                                 std::span<double> previous) {
    std::size_t offset = 0u;
    for (; weights.size() - offset >= 4u; offset += 4u)
        reverse_tile4<Accumulate>(weights.data() + offset, input.data() + offset,
                                  delta, gradient.data() + offset,
                                  previous.data() + offset);
    reverse_row_scalar<Accumulate>(weights.subspan(offset), input.subspan(offset),
                                   delta, gradient.subspan(offset),
                                   previous.subspan(offset));
}

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)

inline constexpr bool neon_available = true;

/** @brief Both binary64 lanes must be finite.
 *
 *  An ordered absolute comparison with the largest finite double
 *  rejects infinities and NaNs. Reduce only the integer comparison
 *  mask, never the floating-point arithmetic lanes.
 *  Intrinsics follow @cite ArmNeonIntrinsicsReference.
 */
inline bool neon_all_finite(float64x2_t values) {
    const auto mask = vcaleq_f64(values, vdupq_n_f64(std::numeric_limits<double>::max()));
    return vminvq_u32(vreinterpretq_u32_u64(mask)) != 0u;
}

/** @brief AArch64 Advanced SIMD reverse row, two binary64 features per vector.
 *
 *  Independent feature lanes of the rank-one and transposed matvec
 *  contributions (@cite Dongarra1988ExtendedBLAS), specialized for
 *  the checked ANN reverse sweep (@cite Rumelhart1986Backpropagation).
 *  Use the FMUL and FMLA intrinsics specified by
 *  @cite ArmNeonIntrinsicsReference. Keep each product separately
 *  rounded and checked before any reduction. Check the reduced
 *  gradient and the input-adjoint FMA as well. There is no horizontal
 *  floating-point reduction, reassociation or change in row/sample
 *  order. The scalar tail has the same arithmetic and span contract.
 *  The first failing diagnostic may differ between independent lanes;
 *  all overflow failures discard the operation-local result.
 *  @pre Same span lengths, finite operands and nonaliasing destinations
 *  as reverse_row_scalar; no special vector alignment required.
 */
template<bool Accumulate>
inline void reverse_row_neon(std::span<const double> weights,
                             std::span<const double> input, double delta,
                             std::span<double> gradient,
                             std::span<double> previous) {
    const auto delta_vector = vdupq_n_f64(delta);
    std::size_t offset = 0u;
    for (; weights.size() - offset >= 2u; offset += 2u) {
        auto derivatives = vmulq_f64(delta_vector, vld1q_f64(input.data() + offset));
        if (!neon_all_finite(derivatives))
            throw std::overflow_error("Non-finite neural gradient product");

        if constexpr (Accumulate) {
            derivatives = vfmaq_f64(vld1q_f64(gradient.data() + offset),
                                    vdupq_n_f64(1.0), derivatives);
            if (!neon_all_finite(derivatives))
                throw std::overflow_error("Non-finite neural arithmetic result");
        }

        const auto adjoints = vfmaq_f64(vld1q_f64(previous.data() + offset),
                                        vld1q_f64(weights.data() + offset),
                                        delta_vector);
        if (!neon_all_finite(adjoints))
            throw std::overflow_error("Non-finite neural arithmetic result");
        vst1q_f64(gradient.data() + offset, derivatives);
        vst1q_f64(previous.data() + offset, adjoints);
    }
    reverse_row_scalar<Accumulate>(weights.subspan(offset), input.subspan(offset),
                                   delta, gradient.subspan(offset),
                                   previous.subspan(offset));
}

#else

// Microsoft ARM64 uses a different intrinsic header. Keep the candidate
// unavailable there until that toolchain is explicitly implemented and tested.
inline constexpr bool neon_available = false;

/** @brief Reject explicit requests when this candidate is not compiled. */
template<bool Accumulate>
inline void reverse_row_neon(std::span<const double>, std::span<const double>,
                             double, std::span<double>, std::span<double>) {
    throw std::invalid_argument("ARM64 NEON reverse kernel unavailable in this build");
}

#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)

/** @brief Runtime AVX and FMA availability, including OS vector state.
 *  GCC/Clang's x86 feature detector reports AVX only with OS support
 *  for saving XMM/YMM state. Both AVX and FMA must be available.
 *  No AVX instructions execute in this baseline-ISA entry point.
 */
inline bool avx_fma_available() {
    return __builtin_cpu_supports("avx") && __builtin_cpu_supports("fma");
}

namespace Detail {

/** @brief Ordered absolute comparison of four binary64 lanes.
 *  See @cite IntelIntrinsicsGuide for the AVX comparison and mask
 *  intrinsics. Only the comparison mask is reduced.
 */
__attribute__((target("avx,fma")))
inline bool avx_all_finite(__m256d values) {
    const auto magnitude = _mm256_andnot_pd(_mm256_set1_pd(-0.0), values);
    const auto mask = _mm256_cmp_pd(
        magnitude, _mm256_set1_pd(std::numeric_limits<double>::max()), _CMP_LE_OQ);
    return _mm256_movemask_pd(mask) == 15;
}

/** @brief AVX+FMA reverse contribution over four independent features.
 *
 *  ANN-specific checked adaptation of the rank-one and transposed
 *  matrix-vector operations (@cite Dongarra1988ExtendedBLAS) used in
 *  backpropagation (@cite Rumelhart1986Backpropagation). Vector
 *  multiplication and fused multiply-add follow @cite IntelIntrinsicsGuide.
 *  The product is separately rounded and checked before accumulation.
 *  Every gradient sum and adjoint is checked; no horizontal floating-point
 *  reduction. Unaligned loads/stores and scalar remainder preserve the
 *  reference row contract. Independent lane failures may be reported in
 *  a different order; operation-local partial results never escape.
 *  @pre AVX and FMA available at runtime, as checked by the entry point.
 */
template<bool Accumulate>
__attribute__((target("avx,fma"), noinline))
inline void reverse_row_avx_fma_impl(std::span<const double> weights,
                                     std::span<const double> input, double delta,
                                     std::span<double> gradient,
                                     std::span<double> previous) {
    const auto delta_vector = _mm256_set1_pd(delta);
    std::size_t offset = 0u;
    for (; weights.size() - offset >= 4u; offset += 4u) {
        auto derivatives = _mm256_mul_pd(delta_vector, _mm256_loadu_pd(input.data() + offset));
        if (!avx_all_finite(derivatives))
            throw std::overflow_error("Non-finite neural gradient product");

        if constexpr (Accumulate) {
            derivatives = _mm256_fmadd_pd(_mm256_set1_pd(1.0), derivatives,
                                          _mm256_loadu_pd(gradient.data() + offset));
            if (!avx_all_finite(derivatives))
                throw std::overflow_error("Non-finite neural arithmetic result");
        }

        const auto adjoints = _mm256_fmadd_pd(_mm256_loadu_pd(weights.data() + offset),
                                              delta_vector,
                                              _mm256_loadu_pd(previous.data() + offset));
        if (!avx_all_finite(adjoints))
            throw std::overflow_error("Non-finite neural arithmetic result");
        _mm256_storeu_pd(gradient.data() + offset, derivatives);
        _mm256_storeu_pd(previous.data() + offset, adjoints);
    }
    reverse_row_scalar<Accumulate>(weights.subspan(offset), input.subspan(offset),
                                   delta, gradient.subspan(offset),
                                   previous.subspan(offset));
}

} // namespace Detail

/** @brief Explicit checked candidate; unavailable ISA is an error.
 *  The target-specific function is not inlined into the baseline caller.
 *  The runtime guard applies even when called outside the benchmark.
 */
template<bool Accumulate>
inline void reverse_row_avx_fma(std::span<const double> weights,
                                std::span<const double> input, double delta,
                                std::span<double> gradient,
                                std::span<double> previous) {
    if (!avx_fma_available())
        throw std::invalid_argument("x86 AVX+FMA reverse kernel unavailable on this CPU/OS");
    Detail::reverse_row_avx_fma_impl<Accumulate>(weights, input, delta, gradient, previous);
}

#else

// Keep MSVC baseline builds free of translation-unit-wide /arch:AVX
// requirements. A separately compiled MSVC candidate is a future increment.
inline constexpr bool avx_fma_available() { return false; }

/** @brief Reject explicit requests when this candidate is not compiled. */
template<bool Accumulate>
inline void reverse_row_avx_fma(std::span<const double>, std::span<const double>,
                                double, std::span<double>, std::span<double>) {
    throw std::invalid_argument("x86 AVX+FMA reverse kernel unavailable in this build");
}

#endif

/** @brief Selected native reverse implementation.
 *  Retain the scalar production path until candidates are qualified.
 */
template<bool Accumulate>
inline void reverse_row(std::span<const double> weights,
                        std::span<const double> input, double delta,
                        std::span<double> gradient,
                        std::span<double> previous) {
    reverse_row_scalar<Accumulate>(weights, input, delta, gradient, previous);
}

} // namespace Ariadne::NeuralCpu::DenseKernel
#endif // ARIADNE_ANN_DENSE_KERNELS_HPP
