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
 *  These are scalar reference primitives, adapted from the dot-product,
 *  matrix-vector and rank-one operation families of the BLAS
 *  (@cite Lawson1977BasicLinearAlgebra, @cite Dongarra1988ExtendedBLAS).
 *  They do not call a BLAS library or implement the general BLAS contract:
 *  ANN requires a fixed accumulation order and a finite result after each
 *  arithmetic step. Future optimized implementations must preserve it.
 */
#ifndef ARIADNE_ANN_DENSE_KERNELS_HPP
#define ARIADNE_ANN_DENSE_KERNELS_HPP

#include <cmath>
#include <span>
#include <stdexcept>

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
inline void reverse_row(std::span<const double> weights,
                        std::span<const double> input, double delta,
                        std::span<double> gradient,
                        std::span<double> previous) {
    for (std::size_t i = 0; i < weights.size(); ++i) {
        write_gradient<Accumulate>(gradient[i], finite_product(delta, input[i]));
        previous[i] = finite_fma(weights[i], delta, previous[i]);
    }
}

} // namespace Ariadne::NeuralCpu::DenseKernel
#endif // ARIADNE_ANN_DENSE_KERNELS_HPP
