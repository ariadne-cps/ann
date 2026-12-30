/***************************************************************************
 *            src/packed_affine.hpp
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

/** @file src/packed_affine.hpp
 *  @brief Experimental bounded packed affine panels, with E5 arithmetic.
 */
#ifndef ARIADNE_ANN_PACKED_AFFINE_HPP
#define ARIADNE_ANN_PACKED_AFFINE_HPP

#include "dense_kernels.hpp"

namespace Ariadne::NeuralCpu::DenseKernel {

/** @brief Checked element count for a caller-owned packed panel. */
inline std::size_t packed_affine_elements(std::size_t width, std::size_t rows) {
    if (rows != 0u && width > std::numeric_limits<std::size_t>::max() / rows)
        throw std::length_error("Packed affine panel size overflow");
    return width * rows;
}

/** @brief Copy a bounded canonical row range to feature-major order.
 *
 *  Packing and independent output microtiles are adapted from
 *  @cite Goto2008AnatomyGEMM and @cite VanZee2015BLIS.
 *  No arithmetic, allocation or padding is performed.
 *  @pre Source and destination spans do not overlap.
 */
inline void pack_affine_panel(std::span<const double> weights,
                              std::size_t width, std::size_t rows,
                              std::size_t first, std::size_t count,
                              std::span<double> packed) {
    if (weights.size() != packed_affine_elements(width, rows) ||
        first > rows || count > rows - first ||
        packed.size() != packed_affine_elements(width, count))
        throw std::invalid_argument("Invalid packed affine panel dimensions");
    for (std::size_t feature = 0; feature < width; ++feature)
        for (std::size_t lane = 0; lane < count; ++lane)
            packed[feature * count + lane] = weights[(first + lane) * width + feature];
}

inline void check_packed_affine_dimensions(std::span<const double> packed,
                                          std::span<const double> input,
                                          std::span<const double> biases,
                                          std::span<double> output) {
    if (output.size() != biases.size() ||
        packed.size() != packed_affine_elements(input.size(), biases.size()))
        throw std::invalid_argument("Invalid packed affine compute dimensions");
}

namespace Detail {

/** @brief Scalar remainder with the original panel stride. */
inline void packed_affine_tail(std::span<const double> packed,
                              std::span<const double> input,
                              std::span<const double> biases,
                              std::span<double> output, std::size_t first) {
    for (std::size_t row = first; row < biases.size(); ++row) {
        double sum = biases[row];
        for (std::size_t feature = 0; feature < input.size(); ++feature)
            sum = finite_fma(packed[feature * biases.size() + row], input[feature], sum);
        output[row] = sum;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
/** @brief Four independent checked output lanes using contiguous AVX loads.
 *  @cite IntelIntrinsicsGuide; microkernel decomposition after
 *  @cite VanZee2015BLIS, with ANN-specific ordered checked FMA.
 *  @pre AVX+FMA availability has been checked.
 */
__attribute__((target("avx,fma"), noinline))
inline void packed_affine_avx_impl(std::span<const double> packed,
                                   std::span<const double> input,
                                   std::span<const double> biases,
                                   std::span<double> output) {
    const auto rows = biases.size();
    std::size_t row = 0u;
    for (; rows - row >= 4u; row += 4u) {
        auto sums = _mm256_loadu_pd(biases.data() + row);
        for (std::size_t feature = 0; feature < input.size(); ++feature) {
            sums = _mm256_fmadd_pd(_mm256_loadu_pd(packed.data() + feature * rows + row),
                                   _mm256_set1_pd(input[feature]), sums);
            if (!avx_all_finite(sums))
                throw std::overflow_error("Non-finite neural arithmetic result");
        }
        _mm256_storeu_pd(output.data() + row, sums);
    }
    packed_affine_tail(packed, input, biases, output, row);
}
#endif

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)
/** @brief Two independent checked output lanes using contiguous NEON loads.
 *  @cite ArmNeonIntrinsicsReference and @cite VanZee2015BLIS.
 */
inline void packed_affine_neon_impl(std::span<const double> packed,
                                    std::span<const double> input,
                                    std::span<const double> biases,
                                    std::span<double> output) {
    const auto rows = biases.size();
    std::size_t row = 0u;
    for (; rows - row >= 2u; row += 2u) {
        auto sums = vld1q_f64(biases.data() + row);
        for (std::size_t feature = 0; feature < input.size(); ++feature) {
            sums = vfmaq_f64(sums, vld1q_f64(packed.data() + feature * rows + row),
                              vdupq_n_f64(input[feature]));
            if (!neon_all_finite(sums))
                throw std::overflow_error("Non-finite neural arithmetic result");
        }
        vst1q_f64(output.data() + row, sums);
    }
    packed_affine_tail(packed, input, biases, output, row);
}
#endif

} // namespace Detail

/** @brief Portable packed oracle; four independent ordered accumulators.
 *  @pre All operands finite and output disjoint from read-only spans.
 *  As in E5, operation-local results must be discarded on exception.
 */
inline void affine_panel_packed_scalar(std::span<const double> packed,
                                       std::span<const double> input,
                                       std::span<const double> biases,
                                       std::span<double> output) {
    check_packed_affine_dimensions(packed, input, biases, output);
    const auto rows = biases.size();
    std::size_t row = 0u;
    for (; rows - row >= 4u; row += 4u) {
        std::array<double, 4> sums{biases[row], biases[row + 1u],
                                   biases[row + 2u], biases[row + 3u]};
        for (std::size_t feature = 0; feature < input.size(); ++feature)
            for (std::size_t lane = 0; lane < sums.size(); ++lane)
                sums[lane] = finite_fma(packed[feature * rows + row + lane],
                                        input[feature], sums[lane]);
        for (std::size_t lane = 0; lane < sums.size(); ++lane)
            output[row + lane] = sums[lane];
    }
    Detail::packed_affine_tail(packed, input, biases, output, row);
}

/** @brief Guarded packed experiment, not a production shape selector.
 *  Same finite-operand and disjoint-span contract as the scalar oracle.
 *  Each lane starts from its bias, visits increasing features, and
 *  checks finiteness after every FMA; no horizontal reduction.
 */
inline void affine_panel_packed_candidate(std::span<const double> packed,
                                          std::span<const double> input,
                                          std::span<const double> biases,
                                          std::span<double> output) {
    check_packed_affine_dimensions(packed, input, biases, output);
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(_MSC_VER)
    Detail::packed_affine_neon_impl(packed, input, biases, output);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (avx_fma_available())
        Detail::packed_affine_avx_impl(packed, input, biases, output);
    else
        affine_panel_packed_scalar(packed, input, biases, output);
#else
    affine_panel_packed_scalar(packed, input, biases, output);
#endif
}

} // namespace Ariadne::NeuralCpu::DenseKernel
#endif // ARIADNE_ANN_PACKED_AFFINE_HPP
