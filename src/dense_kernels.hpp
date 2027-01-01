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

/** @brief Reference affine matrix-vector product, without activation.
 *  Canonical row-major weights; one bias and destination per output.
 *  @pre weights.size() == input.size() * biases.size(), and
 *  output.size() == biases.size(); dimensions are representable,
 *  operands finite and output disjoint from all read-only spans.
 *  These private preconditions apply to all affine_rows candidates.
 */
inline void affine_rows_scalar(std::span<const double> weights,
                               std::span<const double> input,
                               std::span<const double> biases,
                               std::span<double> output) {
    for (std::size_t row = 0; row < biases.size(); ++row)
        output[row] = affine_row(weights.subspan(row * input.size(), input.size()),
                                 input, biases[row]);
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

/** @brief Checked addition of one already-rounded gradient contribution.
 *  Unit-coefficient AXPY specialization (@cite Lawson1977BasicLinearAlgebra).
 *  The reference uses the original checked FMA with multiplier one.
 *  Equal-sized nonaliasing spans contain finite binary64 values.
 *  Each parameter is independent; callers preserve sample order.
 */
inline void accumulate_gradient_scalar(std::span<double> destination,
                                       std::span<const double> contribution) {
    for (std::size_t p = 0u; p < destination.size(); ++p)
        write_gradient<true>(destination[p], contribution[p]);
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

/** @brief Four independent output accumulators of a matrix-vector product.
 *
 *  ANN-specific adaptation of the matrix-vector operation
 *  (@cite Dongarra1988ExtendedBLAS). Process each feature in increasing
 *  order in every output's own bias-initialized accumulator. Check
 *  every intermediate FMA result, not just the final dot product.
 *  Unlike splitting a single dot product, this independent-row
 *  interleaving does not alter rounding within an output.
 *  No packing, allocation, or horizontal reduction.
 *  @pre Same as affine_rows_scalar.
 *  @throws std::overflow_error on any nonfinite intermediate; the
 *  first failing diagnostic may differ between independent outputs.
 */
inline void affine_rows_portable(std::span<const double> weights,
                                 std::span<const double> input,
                                 std::span<const double> biases,
                                 std::span<double> output) {
    const auto width = input.size();
    std::size_t row = 0u;
    for (; biases.size() - row >= 4u; row += 4u) {
        std::array<double, 4> sums{biases[row], biases[row + 1u],
                                   biases[row + 2u], biases[row + 3u]};
        for (std::size_t i = 0; i < width; ++i) {
            for (std::size_t lane = 0; lane < sums.size(); ++lane)
                sums[lane] = std::fma(weights[(row + lane) * width + i], input[i], sums[lane]);
            if (!all_finite(sums))
                throw std::overflow_error("Non-finite neural arithmetic result");
        }
        for (std::size_t lane = 0; lane < sums.size(); ++lane)
            output[row + lane] = sums[lane];
    }
    affine_rows_scalar(weights.subspan(row * width), input,
                       biases.subspan(row), output.subspan(row));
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

/** @brief Checked unit-coefficient AXPY across two independent parameters.
 *  Uses FMLA and the existing lane finiteness test
 *  (@cite ArmNeonIntrinsicsReference, @cite Lawson1977BasicLinearAlgebra).
 *  No horizontal sum; each parameter receives the original FMA.
 */
inline void accumulate_gradient_neon(std::span<double> destination,
                                     std::span<const double> contribution) {
    const auto one = vdupq_n_f64(1.0);
    std::size_t offset = 0u;
    for (; destination.size() - offset >= 2u; offset += 2u) {
        const auto sums = vfmaq_f64(vld1q_f64(destination.data() + offset),
                                   one, vld1q_f64(contribution.data() + offset));
        if (!neon_all_finite(sums))
            throw std::overflow_error("Non-finite neural arithmetic result");
        vst1q_f64(destination.data() + offset, sums);
    }
    accumulate_gradient_scalar(destination.subspan(offset), contribution.subspan(offset));
}

/** @brief Two independent output accumulators in AArch64 Advanced SIMD.
 *  Checked matrix-vector adaptation (@cite Dongarra1988ExtendedBLAS)
 *  using lane assembly and FMLA from @cite ArmNeonIntrinsicsReference.
 *  Weights remain in their canonical row-major layout; lane assembly
 *  has a cost that must be measured before choosing this candidate.
 *  Each lane retains the scalar feature order and intermediate check.
 *  @pre Same as affine_rows_scalar.
 */
inline void affine_rows_neon(std::span<const double> weights,
                             std::span<const double> input,
                             std::span<const double> biases,
                             std::span<double> output) {
    const auto width = input.size();
    std::size_t row = 0u;
    for (; biases.size() - row >= 2u; row += 2u) {
        auto sums = vld1q_f64(biases.data() + row);
        for (std::size_t i = 0; i < width; ++i) {
            const auto coefficients = vsetq_lane_f64(
                weights[(row + 1u) * width + i],
                vdupq_n_f64(weights[row * width + i]), 1);
            sums = vfmaq_f64(sums, coefficients, vdupq_n_f64(input[i]));
            if (!neon_all_finite(sums))
                throw std::overflow_error("Non-finite neural arithmetic result");
        }
        vst1q_f64(output.data() + row, sums);
    }
    affine_rows_scalar(weights.subspan(row * width), input,
                       biases.subspan(row), output.subspan(row));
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

/** @brief Reject explicit forward requests when NEON is unavailable. */
inline void affine_rows_neon(std::span<const double>, std::span<const double>,
                             std::span<const double>, std::span<double>) {
    throw std::invalid_argument("ARM64 NEON forward kernel unavailable in this build");
}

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

/** @brief Checked hardware scalar FMA, without a libm call.
 *  The scalar FMA intrinsic follows @cite IntelIntrinsicsGuide.
 *  Only the low binary64 lane is used. Retain the intermediate
 *  finiteness check and the original fused rounding semantics.
 *  @pre AVX+FMA available at runtime.
 */
__attribute__((target("avx,fma"), always_inline))
inline double finite_fma_hardware(double lhs, double rhs, double initial) {
    const double value = _mm_cvtsd_f64(
        _mm_fmadd_sd(_mm_set_sd(lhs), _mm_set_sd(rhs), _mm_set_sd(initial)));
    if (!std::isfinite(value))
        throw std::overflow_error("Non-finite neural arithmetic result");
    return value;
}

/** @brief Scalar hardware-FMA control of the ordered affine rows.
 *  Same dot-product order, bias initialization and finite checks as
 *  affine_rows_scalar (@cite Lawson1977BasicLinearAlgebra,
 *  @cite Dongarra1988ExtendedBLAS). Unlike the packed AVX candidate,
 *  each output is computed independently with scalar FMA instructions.
 *  This separates hardware FMA from explicit lane parallelism.
 *  @pre AVX+FMA available at runtime and affine_rows_scalar preconditions.
 */
__attribute__((target("avx,fma"), noinline))
inline void affine_rows_scalar_fma_impl(std::span<const double> weights,
                                         std::span<const double> input,
                                         std::span<const double> biases,
                                         std::span<double> output) {
    const auto width = input.size();
    for (std::size_t row = 0; row < biases.size(); ++row) {
        double sum = biases[row];
        for (std::size_t i = 0; i < width; ++i)
            sum = finite_fma_hardware(weights[row * width + i], input[i], sum);
        output[row] = sum;
    }
}

/** @brief Scalar hardware-FMA control of the checked reverse row.
 *  The same rank-one/transposed matvec contributions
 *  (@cite Dongarra1988ExtendedBLAS, @cite Rumelhart1986Backpropagation)
 *  as reverse_row_scalar, with scalar hardware FMA
 *  (@cite IntelIntrinsicsGuide). Keep each separately rounded
 *  gradient product and check, followed by the original reduction
 *  and adjoint FMA. No packed arithmetic is requested.
 *  @pre AVX+FMA available at runtime and reverse_row_scalar preconditions.
 */
template<bool Accumulate>
__attribute__((target("avx,fma"), noinline))
inline void reverse_row_scalar_fma_impl(std::span<const double> weights,
                                         std::span<const double> input, double delta,
                                         std::span<double> gradient,
                                         std::span<double> previous) {
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const double derivative = finite_product(delta, input[i]);
        if constexpr (Accumulate)
            gradient[i] = finite_fma_hardware(1.0, derivative, gradient[i]);
        else
            gradient[i] = derivative;
        previous[i] = finite_fma_hardware(weights[i], delta, previous[i]);
    }
}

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

/** @brief Checked unit-coefficient AXPY across four independent parameters.
 *  Uses the existing runtime-guarded FMA target and finiteness mask
 *  (@cite IntelIntrinsicsGuide, @cite Lawson1977BasicLinearAlgebra).
 *  Unaligned spans and scalar tail preserve the reference operation.
 */
__attribute__((target("avx,fma"), noinline))
inline void accumulate_gradient_avx_fma_impl(std::span<double> destination,
                                             std::span<const double> contribution) {
    const auto one = _mm256_set1_pd(1.0);
    std::size_t offset = 0u;
    for (; destination.size() - offset >= 4u; offset += 4u) {
        const auto sums = _mm256_fmadd_pd(one, _mm256_loadu_pd(contribution.data() + offset),
                                         _mm256_loadu_pd(destination.data() + offset));
        if (!avx_all_finite(sums))
            throw std::overflow_error("Non-finite neural arithmetic result");
        _mm256_storeu_pd(destination.data() + offset, sums);
    }
    accumulate_gradient_scalar(destination.subspan(offset), contribution.subspan(offset));
}

/** @brief Four independent output accumulators in x86 AVX+FMA.
 *  Checked matrix-vector adaptation (@cite Dongarra1988ExtendedBLAS)
 *  using lane assembly and packed FMA (@cite IntelIntrinsicsGuide).
 *  No gather ISA requirement, packing or horizontal reduction.
 *  @pre AVX+FMA available at runtime and affine_rows_scalar preconditions.
 */
__attribute__((target("avx,fma"), noinline))
inline void affine_rows_avx_fma_impl(std::span<const double> weights,
                                      std::span<const double> input,
                                      std::span<const double> biases,
                                      std::span<double> output) {
    const auto width = input.size();
    std::size_t row = 0u;
    for (; biases.size() - row >= 4u; row += 4u) {
        auto sums = _mm256_loadu_pd(biases.data() + row);
        for (std::size_t i = 0; i < width; ++i) {
            const auto coefficients = _mm256_set_pd(
                weights[(row + 3u) * width + i], weights[(row + 2u) * width + i],
                weights[(row + 1u) * width + i], weights[row * width + i]);
            sums = _mm256_fmadd_pd(coefficients, _mm256_set1_pd(input[i]), sums);
            if (!avx_all_finite(sums))
                throw std::overflow_error("Non-finite neural arithmetic result");
        }
        _mm256_storeu_pd(output.data() + row, sums);
    }
    affine_rows_scalar(weights.subspan(row * width), input,
                       biases.subspan(row), output.subspan(row));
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

/** @brief Explicit scalar hardware-FMA forward control, runtime guarded. */
inline void affine_rows_scalar_fma(std::span<const double> weights,
                                    std::span<const double> input,
                                    std::span<const double> biases,
                                    std::span<double> output) {
    if (!avx_fma_available())
        throw std::invalid_argument("x86 scalar hardware FMA unavailable on this CPU/OS");
    Detail::affine_rows_scalar_fma_impl(weights, input, biases, output);
}

/** @brief Explicit scalar hardware-FMA reverse control, runtime guarded. */
template<bool Accumulate>
inline void reverse_row_scalar_fma(std::span<const double> weights,
                                    std::span<const double> input, double delta,
                                    std::span<double> gradient,
                                    std::span<double> previous) {
    if (!avx_fma_available())
        throw std::invalid_argument("x86 scalar hardware FMA unavailable on this CPU/OS");
    Detail::reverse_row_scalar_fma_impl<Accumulate>(weights, input, delta, gradient, previous);
}

/** @brief Scalar-row forward path compiled in the guarded AVX+FMA target context.
 *  For one to three outputs, affine_rows_avx_fma_impl skips its packed
 *  four-row loop and executes the scalar tail. This preserves the
 *  measured hardware-FMA code generation without claiming SIMD lanes.
 */
inline void affine_rows_scalar_target_fma(std::span<const double> weights,
                                           std::span<const double> input,
                                           std::span<const double> biases,
                                           std::span<double> output) {
    if (output.size() > 3u)
        throw std::invalid_argument("x86 scalar target FMA accepts at most three outputs");
    if (!avx_fma_available())
        throw std::invalid_argument("x86 scalar target FMA unavailable on this CPU/OS");
    Detail::affine_rows_avx_fma_impl(weights, input, biases, output);
}

/** @brief Explicit forward candidate, guarded before entering AVX code. */
inline void affine_rows_avx_fma(std::span<const double> weights,
                                 std::span<const double> input,
                                 std::span<const double> biases,
                                 std::span<double> output) {
    if (!avx_fma_available())
        throw std::invalid_argument("x86 AVX+FMA forward kernel unavailable on this CPU/OS");
    Detail::affine_rows_avx_fma_impl(weights, input, biases, output);
}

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

/** @brief Reject explicit scalar hardware-FMA requests on unsupported builds. */
inline void affine_rows_scalar_fma(std::span<const double>, std::span<const double>,
                                    std::span<const double>, std::span<double>) {
    throw std::invalid_argument("x86 scalar hardware FMA unavailable in this build");
}

template<bool Accumulate>
inline void reverse_row_scalar_fma(std::span<const double>, std::span<const double>,
                                    double, std::span<double>, std::span<double>) {
    throw std::invalid_argument("x86 scalar hardware FMA unavailable in this build");
}

/** @brief Reject scalar target-FMA requests on unsupported builds. */
inline void affine_rows_scalar_target_fma(std::span<const double>, std::span<const double>,
                                           std::span<const double>, std::span<double>) {
    throw std::invalid_argument("x86 scalar target FMA unavailable in this build");
}

/** @brief Reject explicit forward requests when AVX+FMA is unavailable. */
inline void affine_rows_avx_fma(std::span<const double>, std::span<const double>,
                                 std::span<const double>, std::span<double>) {
    throw std::invalid_argument("x86 AVX+FMA forward kernel unavailable in this build");
}

/** @brief Reject explicit requests when this candidate is not compiled. */
template<bool Accumulate>
inline void reverse_row_avx_fma(std::span<const double>, std::span<const double>,
                                double, std::span<double>, std::span<double>) {
    throw std::invalid_argument("x86 AVX+FMA reverse kernel unavailable in this build");
}

#endif

using GradientAccumulationKernel = void (*)(std::span<double>, std::span<const double>);

/** @brief Select the checked contribution kernel once per reverse operation.
 *  Reuse the existing ISA guards, not a new CPU backend or tuning rule.
 *  Scalar fallback handles unsupported builds and short ranges; vector
 *  tails retain scalar checks. No change to ordering across samples.
 */
inline GradientAccumulationKernel select_gradient_accumulation(std::size_t width) {
    (void)width;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)
    if (width >= 2u)
        return &accumulate_gradient_neon;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (width >= 4u && avx_fma_available())
        return &Detail::accumulate_gradient_avx_fma_impl;
#endif
    return &accumulate_gradient_scalar;
}

/** @brief Native forward selection at the dense-layer boundary.
 *
 *  ARM64: NEON for at least two outputs; for wide (>=127 feature)
 *  layers, use portable four-output groups followed by a NEON/scalar
 *  remainder. The crossover is a provisional M2 Ultra result.
 *  x86-64: AVX+FMA for four or more outputs; one to three outputs
 *  use the measured scalar tail compiled in the guarded AVX+FMA target
 *  context. Other builds retain the scalar reference.
 *  The selected implementation is chosen once per layer, not per
 *  feature or output. All candidates preserve each output's feature
 *  order and checked intermediate arithmetic.
 */
inline void affine_rows_native(std::span<const double> weights,
                               std::span<const double> input,
                               std::span<const double> biases,
                               std::span<double> output) {
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)
    if (input.size() >= 127u && output.size() >= 4u) {
        const std::size_t grouped_rows = output.size() - output.size() % 4u;
        affine_rows_portable(weights.first(grouped_rows * input.size()), input,
                             biases.first(grouped_rows), output.first(grouped_rows));
        const std::size_t remainder = output.size() - grouped_rows;
        if (remainder >= 2u)
            affine_rows_neon(weights.subspan(grouped_rows * input.size()), input,
                             biases.subspan(grouped_rows), output.subspan(grouped_rows));
        else if (remainder != 0u)
            affine_rows_scalar(weights.subspan(grouped_rows * input.size()), input,
                               biases.subspan(grouped_rows), output.subspan(grouped_rows));
        return;
    }
    if (output.size() >= 2u) {
        affine_rows_neon(weights, input, biases, output);
        return;
    }
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (avx_fma_available() && !output.empty()) {
        // The target function runs packed four-row groups when available;
        // one to three rows take its measured scalar hardware-FMA tail.
        Detail::affine_rows_avx_fma_impl(weights, input, biases, output);
        return;
    }
#endif
    affine_rows_scalar(weights, input, biases, output);
}

/** @brief Function pointer selected once for a reverse dense layer. */
template<bool Accumulate>
using ReverseRowKernel = void (*)(std::span<const double>, std::span<const double>,
                                  double, std::span<double>, std::span<double>);

/** @brief Select a checked reverse kernel once per layer.
 *
 *  ARM64 uses NEON for at least two input features. GCC/Clang x86-64
 *  uses scalar hardware FMA below width 4 and packed AVX+FMA from
 *  width 4, after CPU and OS feature detection. The x86 crossover is
 *  measured on the Xeon W-2155/GCC 13 build.
 *  The x86 selector returns the target-specific implementation only
 *  after checking availability; callers must not cache the pointer
 *  beyond this operation. This avoids repeated feature detection for
 *  every output neuron.
 */
template<bool Accumulate>
inline ReverseRowKernel<Accumulate> select_reverse_row(std::size_t width) {
    (void)width; // Scalar fallback builds do not otherwise inspect the layer width.
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)
    if (width >= 2u)
        return &reverse_row_neon<Accumulate>;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (avx_fma_available()) {
        if (width >= 4u)
            return &Detail::reverse_row_avx_fma_impl<Accumulate>;
        if (width >= 1u)
            return &Detail::reverse_row_scalar_fma_impl<Accumulate>;
    }
#endif
    return &reverse_row_scalar<Accumulate>;
}

/** @brief Selected native reverse implementation.
 *  Standalone callers pay one selection per row; the engine selects once
 *  per layer through select_reverse_row and calls the returned kernel.
 */
template<bool Accumulate>
inline void reverse_row(std::span<const double> weights,
                        const std::span<const double> input, double delta,
                        std::span<double> gradient,
                        std::span<double> previous) {
    select_reverse_row<Accumulate>(weights.size())(weights, input, delta, gradient, previous);
}

} // namespace Ariadne::NeuralCpu::DenseKernel
#endif // ARIADNE_ANN_DENSE_KERNELS_HPP
