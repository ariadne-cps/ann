/***************************************************************************
 *            tests/test_derivatives.cpp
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

/** @file tests/test_derivatives.cpp
 *  @brief Test input and parameter gradients.
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "logging/test_runner.hpp"

#include "ariadne-ann.hpp"
#include "ariadne-testing.hpp"
#include "../src/dense_kernels.hpp"
#include "../src/packed_affine.hpp"
#include "../src/batch_forward.hpp"
#include "../src/forward_trace.hpp"
#include "threading/concurrency_budget.hpp"
#include "threading/thread_manager.hpp"
#include "threading/thread_pool.hpp"

using namespace Ariadne;

class TestDerivatives : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    static NeuralExecutionSession affine_session() {
        return NeuralExecutionSession(NeuralParameterSnapshot(
            NeuralNetwork(2, {
                                 {2, NeuralActivation::Identity}
        }),
            {2.0, 3.0, -1.0, 4.0, 5.0, 6.0}));
    }

    void test_affine_vjp_and_jacobian() {
        auto session = affine_session();
        auto result = session.differentiate({1.0, 2.0}, {7.0, -2.0});
        ARIADNE_TESTING_EXPECT_EQUAL(result.input_gradient.size(), std::size_t{2});
        ARIADNE_TESTING_EXPECT_EQUAL(result.input_gradient.at(0), 16.0);
        ARIADNE_TESTING_EXPECT_EQUAL(result.input_gradient.at(1), 13.0);
        const std::vector<double> expected{7.0, 14.0, -2.0, -4.0, 7.0, -2.0};
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_gradient.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_gradient.at(i), expected.at(i));

        auto jacobian = session.input_jacobian({1.0, 2.0});
        ARIADNE_TESTING_EXPECT_EQUAL(jacobian.size(), std::size_t{2});
        ARIADNE_TESTING_EXPECT_EQUAL(jacobian.at(0).at(0), 2.0);
        ARIADNE_TESTING_EXPECT_EQUAL(jacobian.at(0).at(1), 3.0);
        ARIADNE_TESTING_EXPECT_EQUAL(jacobian.at(1).at(0), -1.0);
        ARIADNE_TESTING_EXPECT_EQUAL(jacobian.at(1).at(1), 4.0);
        ARIADNE_TESTING_EXPECT_EQUAL(session.export_snapshot().values().at(0), 2.0);
    }

    void test_batch_sum_mean_and_empty() {
        auto session = affine_session();
        auto sum = session.differentiate_batch(
            {
                {1.0, 2.0},
                {3.0, 4.0}
        },
            {{7.0, -2.0}, {1.0, 1.0}});
        const std::vector<double> expected{10.0, 18.0, 1.0, 0.0, 8.0, -1.0};
        ARIADNE_TESTING_EXPECT_EQUAL(sum.input_gradients.size(), std::size_t{2});
        ARIADNE_TESTING_EXPECT_EQUAL(sum.input_gradients.at(0).at(0), 16.0);
        ARIADNE_TESTING_EXPECT_EQUAL(sum.input_gradients.at(0).at(1), 13.0);
        ARIADNE_TESTING_EXPECT_EQUAL(sum.input_gradients.at(1).at(0), 1.0);
        ARIADNE_TESTING_EXPECT_EQUAL(sum.input_gradients.at(1).at(1), 7.0);
        for (std::size_t i = 0; i < expected.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(sum.parameter_gradient.at(i), expected.at(i));

        auto mean = session.differentiate_batch(
            {
                {1.0, 2.0},
                {3.0, 4.0}
        },
            {{7.0, -2.0}, {1.0, 1.0}},
            NeuralGradientReduction::Mean);
        for (std::size_t i = 0; i < expected.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(mean.parameter_gradient.at(i), expected.at(i) / 2.0);
        ARIADNE_TESTING_EXPECT_EQUAL(mean.input_gradients.at(0).at(0), 8.0);
        ARIADNE_TESTING_EXPECT_EQUAL(mean.input_gradients.at(1).at(1), 3.5);
        auto empty = session.differentiate_batch({}, {});
        ARIADNE_TESTING_EXPECT_EQUAL(empty.input_gradients.size(), std::size_t{0});
        for (double x: empty.parameter_gradient)
            ARIADNE_TESTING_EXPECT_EQUAL(x, 0.0);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      session.differentiate_batch({}, {}, NeuralGradientReduction::Mean));
    }

    void test_variable_width_trace_batch_reuse() {
        // Alternating wider/narrower layers exercise all trace offsets.
        // Distinct samples and cotangents expose a stale or misindexed row.
        NeuralNetwork network(3, {{5, NeuralActivation::Tanh},
                                   {2, NeuralActivation::Softplus},
                                   {4, NeuralActivation::Relu},
                                   {1, NeuralActivation::Sigmoid},
                                   {2, NeuralActivation::Identity}});
        const NeuralExecutionSession session(neural_initialize_parameters(network, 73u));
        const std::vector<std::vector<double>> inputs{{0.25, -0.5, 1.0},
                                                       {-0.75, 0.0, 0.5},
                                                       {1.0, 0.125, -1.0}};
        const std::vector<std::vector<double>> cotangents{{1.0, -0.25},
                                                           {0.0, 0.0},
                                                           {0.0, 1.0}};
        for (const auto reduction: {NeuralGradientReduction::Sum, NeuralGradientReduction::Mean}) {
            const double divisor = reduction == NeuralGradientReduction::Mean
                                     ? static_cast<double>(inputs.size()) : 1.0;
            const auto batch = session.differentiate_batch(inputs, cotangents, reduction);
            std::vector<double> expected(network.parameter_count(), 0.0);
            for (std::size_t n = 0; n < inputs.size(); ++n) {
                const auto single = session.differentiate(inputs[n], cotangents[n]);
                for (std::size_t i = 0; i < single.input_gradient.size(); ++i)
                    ARIADNE_TESTING_EXPECT_EQUAL(batch.input_gradients[n][i],
                                                 single.input_gradient[i] / divisor);
                for (std::size_t p = 0; p < expected.size(); ++p)
                    expected[p] = std::fma(1.0, single.parameter_gradient[p], expected[p]);
            }
            for (std::size_t p = 0; p < expected.size(); ++p)
                ARIADNE_TESTING_EXPECT_EQUAL(batch.parameter_gradient[p], expected[p] / divisor);
            const auto repeated = session.differentiate_batch(inputs, cotangents, reduction);
            ARIADNE_TESTING_PROVE(repeated.input_gradients == batch.input_gradients);
            ARIADNE_TESTING_PROVE(repeated.parameter_gradient == batch.parameter_gradient);
        }
    }

    void test_direct_accumulation_rounding_and_failures() {
        const NeuralExecutionSession session(NeuralParameterSnapshot(
            NeuralNetwork(1, {{1, NeuralActivation::Identity}}), {0.0, 0.0}));

        // The second weight product rounds to 1 before reduction.
        // Fusing the product directly with -1 would give -2^-54 instead.
        const double eps = std::ldexp(1.0, -27);
        const auto rounded = session.differentiate_batch(
            {{1.0}, {1.0 + eps}}, {{-1.0}, {1.0 - eps}});
        ARIADNE_TESTING_EXPECT_EQUAL(rounded.parameter_gradient[0], 0.0);
        ARIADNE_TESTING_EXPECT_EQUAL(rounded.parameter_gradient[1], -eps);

        // Each parameter must receive samples in their original order.
        const auto ordered = session.differentiate_batch(
            {{1.0}, {1.0}, {1.0}}, {{1e16}, {1.0}, {-1e16}});
        ARIADNE_TESTING_EXPECT_EQUAL(ordered.parameter_gradient[0], 0.0);
        ARIADNE_TESTING_EXPECT_EQUAL(ordered.parameter_gradient[1], 0.0);

        // Standalone VJP writes the derivative, whereas batch VJP
        // reduces it into an initially positive zero, even for B=1.
        const auto single = session.differentiate({1.0}, {-0.0});
        const auto batch = session.differentiate_batch({{1.0}}, {{-0.0}});
        for (std::size_t p = 0; p < single.parameter_gradient.size(); ++p) {
            ARIADNE_TESTING_PROVE(std::signbit(single.parameter_gradient[p]));
            ARIADNE_TESTING_EXPECT_EQUAL(batch.parameter_gradient[p], 0.0);
            ARIADNE_TESTING_PROVE(!std::signbit(batch.parameter_gradient[p]));
        }

        // A nonfinite individual product must throw, even if a fused
        // accumulation with an earlier sample would yield a finite value.
        ARIADNE_TESTING_EXPECT_THROWS(
            std::overflow_error,
            session.differentiate_batch({{1e308}, {1e308}}, {{-1.0}, {2.0}}));
        // Finite individual products may still overflow the sum. Mean
        // retains the existing sum-then-divide semantics.
        for (const auto reduction: {NeuralGradientReduction::Sum, NeuralGradientReduction::Mean}) {
            ARIADNE_TESTING_EXPECT_THROWS(
                std::overflow_error,
                session.differentiate_batch({{1e308}, {1e308}}, {{1.0}, {1.0}}, reduction));
        }
        // A failure cannot contaminate the next call on the same session.
        const auto recovered = session.differentiate_batch({{2.0}}, {{3.0}});
        ARIADNE_TESTING_EXPECT_EQUAL(recovered.parameter_gradient[0], 6.0);
        ARIADNE_TESTING_EXPECT_EQUAL(recovered.parameter_gradient[1], 3.0);
    }

    void test_checked_gradient_accumulation() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        const double tiny = std::numeric_limits<double>::denorm_min();
        const std::vector<double> initial{0.0, -0.0, -0.0, 1e16, -1.0, tiny,
                                          -tiny, 1.0, -1e16, 2.0, 0.0};
        const std::vector<double> contributions{-0.0, -0.0, 0.0, 1.0, 1.0, -tiny,
                                                -tiny, 0.25, 1e16, -3.0, tiny};
        for (std::size_t width = 0u; width <= initial.size(); ++width) {
            // Exercise unaligned subranges, vector bodies and every tail.
            for (std::size_t start = 0u; start + width <= initial.size(); ++start) {
                auto expected = initial;
                auto actual = initial;
                const auto source = std::span<const double>(contributions).subspan(start, width);
                Kernel::accumulate_gradient_scalar(
                    std::span<double>(expected).subspan(start, width), source);
                const auto accumulate = Kernel::select_gradient_accumulation(width);
                accumulate(std::span<double>(actual).subspan(start, width), source);
                for (std::size_t p = 0u; p < actual.size(); ++p)
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual[p]),
                                                 std::bit_cast<std::uint64_t>(expected[p]));
            }
        }
        // Every independent lane and scalar tail must reject a nonfinite
        // intermediate even when a later sample would cancel the sum.
        for (std::size_t failing = 0u; failing < initial.size(); ++failing) {
            std::vector<double> destination(initial.size(), 0.0);
            std::vector<double> contribution(initial.size(), 0.0);
            destination[failing] = std::numeric_limits<double>::max();
            contribution[failing] = std::numeric_limits<double>::max();
            const auto accumulate = Kernel::select_gradient_accumulation(destination.size());
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                accumulate(destination, contribution));
        }
    }

    void test_checked_dense_row_primitives() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        const std::vector<double> weights{2.0, -3.0, 4.0};
        const std::vector<double> input{1.0, 2.0, -1.0};
        ARIADNE_TESTING_EXPECT_EQUAL(Kernel::affine_row(weights, input, 5.0), -3.0);

        // A bias is the initial accumulator, not an independent final add.
        const std::vector<double> ones{1.0, 1.0};
        const std::vector<double> cancel{-1e16, 1.0};
        ARIADNE_TESTING_EXPECT_EQUAL(Kernel::affine_row(ones, cancel, 1e16), 1.0);
        const std::vector<double> large{1e308, -1e308};
        ARIADNE_TESTING_EXPECT_THROWS(
            std::overflow_error, Kernel::affine_row(ones, large, 1e308));

        std::vector<double> gradient{9.0, 9.0, 9.0};
        std::vector<double> previous{1.0, -1.0, 2.0};
        Kernel::reverse_row<false>(weights, input, 2.0, gradient, previous);
        ARIADNE_TESTING_PROVE((gradient == std::vector<double>{2.0, 4.0, -2.0}));
        ARIADNE_TESTING_PROVE((previous == std::vector<double>{5.0, -7.0, 10.0}));
        Kernel::reverse_row<true>(weights, input, -1.0, gradient, previous);
        ARIADNE_TESTING_PROVE((gradient == std::vector<double>{1.0, 2.0, -1.0}));
        ARIADNE_TESTING_PROVE((previous == std::vector<double>{3.0, -4.0, 6.0}));

        // Widths not divisible by common SIMD lane counts are intentional.
        // A derivative product must be checked before its reduction.
        const std::vector<double> zero{0.0};
        const std::vector<double> huge{1e308};
        std::vector<double> reduced{-1e308};
        std::vector<double> adjoint{0.0};
        ARIADNE_TESTING_EXPECT_THROWS(
            std::overflow_error, Kernel::reverse_row<true>(zero, huge, 2.0, reduced, adjoint));
        // Finite products but an overflowing adjoint must also be rejected.
        reduced[0] = 0.0;
        ARIADNE_TESTING_EXPECT_THROWS(
            std::overflow_error, Kernel::reverse_row<false>(huge, zero, 2.0, reduced, adjoint));
    }

    using ReverseRowFunction = void (*)(std::span<const double>, std::span<const double>,
                                        double, std::span<double>, std::span<double>);

    void check_reverse_candidate_equivalence(ReverseRowFunction write,
                                             ReverseRowFunction accumulate) {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        const double eps = std::ldexp(1.0, -27);
        const double tiny = std::numeric_limits<double>::denorm_min();
        const std::vector<double> data{0.0, -0.0, 1.0 + eps, -1.0,
                                       tiny, -tiny, 1e300, -1e-300, 0.375};
        // Include empty, short, exact tile and nonmultiple widths.
        // Offset all spans by one element and preserve end sentinels.
        for (std::size_t width: {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u,
                                 15u, 16u, 17u, 31u, 32u, 127u, 128u}) {
            std::vector<double> weights(width + 2u), input(width + 2u);
            for (std::size_t i = 0; i < width + 2u; ++i) {
                weights[i] = data[(i + 3u) % data.size()];
                input[i] = data[i % data.size()];
            }
            const auto w = std::span<const double>(weights).subspan(1u, width);
            const auto x = std::span<const double>(input).subspan(1u, width);
            const auto compare = [&]<bool Accumulate> {
                std::vector<double> scalar_gradient(width + 2u, -1.0);
                std::vector<double> scalar_previous(width + 2u, -0.0);
                auto candidate_gradient = scalar_gradient;
                auto candidate_previous = scalar_previous;
                for (double delta: {1.0 - eps, -0.0, -0.5, 0.25}) {
                    Kernel::reverse_row_scalar<Accumulate>(
                        w, x, delta,
                        std::span<double>(scalar_gradient).subspan(1u, width),
                        std::span<double>(scalar_previous).subspan(1u, width));
                    (Accumulate ? accumulate : write)(
                        w, x, delta,
                        std::span<double>(candidate_gradient).subspan(1u, width),
                        std::span<double>(candidate_previous).subspan(1u, width));
                    for (std::size_t i = 0; i < width + 2u; ++i) {
                        ARIADNE_TESTING_EXPECT_EQUAL(
                            std::bit_cast<std::uint64_t>(scalar_gradient[i]),
                            std::bit_cast<std::uint64_t>(candidate_gradient[i]));
                        ARIADNE_TESTING_EXPECT_EQUAL(
                            std::bit_cast<std::uint64_t>(scalar_previous[i]),
                            std::bit_cast<std::uint64_t>(candidate_previous[i]));
                    }
                }
            };
            compare.template operator()<false>();
            compare.template operator()<true>();
        }
        // Force separate gradient-product rounding AND a truly fused
        // adjoint update, on complete tiles and the scalar tail.
        const std::vector<double> factors(9u, 1.0 + eps);
        std::vector<double> gradient(9u, -1.0), previous(9u, -1.0);
        accumulate(factors, factors, 1.0 - eps, gradient, previous);
        for (std::size_t i = 0; i < factors.size(); ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(gradient[i]),
                                         std::bit_cast<std::uint64_t>(0.0));
            ARIADNE_TESTING_EXPECT_EQUAL(previous[i], -std::ldexp(1.0, -54));
        }
    }

    void check_reverse_candidate_overflow(ReverseRowFunction write,
                                          ReverseRowFunction accumulate) {
        // Exercise every lane of complete tiles and the scalar tail.
        for (std::size_t bad = 0; bad < 9u; ++bad) {
            std::vector<double> weights(9u, 0.0), input(9u, 0.0);
            std::vector<double> gradient(9u, 0.0), previous(9u, 0.0);
            input[bad] = 1e308;
            gradient[bad] = -1e308;
            // Overflow in the product must not be hidden by reduction.
            ARIADNE_TESTING_EXPECT_THROWS(
                std::overflow_error,
                accumulate(weights, input, 2.0, gradient, previous));
            ARIADNE_TESTING_EXPECT_THROWS(
                std::overflow_error,
                write(weights, input, 2.0, gradient, previous));
            // Finite product but nonfinite accumulated gradient.
            gradient.assign(9u, 0.0);
            previous.assign(9u, 0.0);
            gradient[bad] = 1e308;
            ARIADNE_TESTING_EXPECT_THROWS(
                std::overflow_error,
                accumulate(weights, input, 1.0, gradient, previous));
            // Finite gradient but nonfinite previous adjoint.
            input.assign(9u, 0.0);
            gradient.assign(9u, 0.0);
            previous.assign(9u, 0.0);
            weights[bad] = 1e308;
            ARIADNE_TESTING_EXPECT_THROWS(
                std::overflow_error,
                write(weights, input, 2.0, gradient, previous));
        }
    }

    void test_portable_reverse_tile_equivalence() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        check_reverse_candidate_equivalence(Kernel::reverse_row_portable<false>,
                                            Kernel::reverse_row_portable<true>);
    }

    void test_portable_reverse_tile_overflow() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        check_reverse_candidate_overflow(Kernel::reverse_row_portable<false>,
                                         Kernel::reverse_row_portable<true>);
    }

    void test_neon_reverse_tile() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        if constexpr (Kernel::neon_available) {
            check_reverse_candidate_equivalence(Kernel::reverse_row_neon<false>,
                                                Kernel::reverse_row_neon<true>);
            check_reverse_candidate_overflow(Kernel::reverse_row_neon<false>,
                                             Kernel::reverse_row_neon<true>);
        } else {
            // An unsupported explicit candidate must not silently run scalar.
            ARIADNE_TESTING_EXPECT_THROWS(
                std::invalid_argument, Kernel::reverse_row_neon<false>({}, {}, 0.0, {}, {}));
        }
    }

    void test_avx_fma_reverse_tile() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        if (Kernel::avx_fma_available()) {
            check_reverse_candidate_equivalence(Kernel::reverse_row_avx_fma<false>,
                                                Kernel::reverse_row_avx_fma<true>);
            check_reverse_candidate_overflow(Kernel::reverse_row_avx_fma<false>,
                                             Kernel::reverse_row_avx_fma<true>);
        } else {
            ARIADNE_TESTING_EXPECT_THROWS(
                std::invalid_argument, Kernel::reverse_row_avx_fma<false>({}, {}, 0.0, {}, {}));
        }
    }

    using AffineRowsFunction = void (*)(std::span<const double>, std::span<const double>,
                                        std::span<const double>, std::span<double>);

    void check_affine_rows_candidate(AffineRowsFunction candidate) {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        const double eps = std::ldexp(1.0, -27);
        const double tiny = std::numeric_limits<double>::denorm_min();
        const std::vector<double> data{0.0, -0.0, 1.0 + eps, -1.0, tiny,
                                       -tiny, 1e100, -1e-100, 0.375};
        for (std::size_t width: {0u, 1u, 2u, 3u, 7u, 16u, 31u, 127u}) {
            for (std::size_t rows: {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 17u}) {
                std::vector<double> weights(width * rows + 2u), input(width + 2u);
                std::vector<double> biases(rows + 2u);
                for (std::size_t i = 0; i < weights.size(); ++i)
                    weights[i] = data[(i + 3u) % data.size()];
                for (std::size_t i = 0; i < input.size(); ++i)
                    input[i] = data[i % data.size()];
                for (std::size_t i = 0; i < biases.size(); ++i)
                    biases[i] = data[(i + 1u) % data.size()];
                const auto w = std::span<const double>(weights).subspan(1u, width * rows);
                const auto x = std::span<const double>(input).subspan(1u, width);
                const auto b = std::span<const double>(biases).subspan(1u, rows);
                std::vector<double> expected(rows + 2u, -0.0);
                auto actual = expected;
                Kernel::affine_rows_scalar(w, x, b, std::span<double>(expected).subspan(1u, rows));
                candidate(w, x, b, std::span<double>(actual).subspan(1u, rows));
                for (std::size_t i = 0; i < actual.size(); ++i)
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual[i]),
                                                 std::bit_cast<std::uint64_t>(expected[i]));
            }
        }

        // Every output must start at its bias and preserve feature order.
        const std::vector<double> cancel{-1e16, 1.0};
        const std::vector<double> ones(18u, 1.0);
        std::vector<double> biases(9u, 1e16), result(9u, 0.0);
        candidate(ones, cancel, biases, result);
        for (double value: result)
            ARIADNE_TESTING_EXPECT_EQUAL(value, 1.0);

        const std::vector<double> factors(9u, 1.0 + eps);
        const std::vector<double> factor_input{1.0 - eps};
        biases.assign(9u, -1.0);
        candidate(factors, factor_input, biases, result);
        for (double value: result)
            ARIADNE_TESTING_EXPECT_EQUAL(value, -std::ldexp(1.0, -54));

        // Final exact value could be finite, but an intermediate in
        // any vector lane or scalar tail must still cause failure.
        const std::vector<double> large{1e308, -1e308};
        for (std::size_t bad = 0; bad < result.size(); ++bad) {
            biases.assign(9u, 0.0);
            biases[bad] = 1e308;
            ARIADNE_TESTING_EXPECT_THROWS(
                std::overflow_error, candidate(ones, large, biases, result));
        }
    }

    void test_scalar_hardware_fma() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        if (Kernel::avx_fma_available()) {
            check_affine_rows_candidate(Kernel::affine_rows_scalar_fma);
            // Exercise the AVX-target scalar tail only with zero to three outputs.
            const double tiny = std::numeric_limits<double>::denorm_min();
            const std::vector<double> data{0.0, -0.0, 1.0 + std::ldexp(1.0, -27),
                                           -1.0, tiny, -tiny, 0.375};
            for (std::size_t width: {0u, 1u, 2u, 3u, 7u, 16u, 31u}) {
                for (std::size_t rows: {0u, 1u, 2u, 3u}) {
                    std::vector<double> weights(width * rows + 2u);
                    std::vector<double> input(width + 2u);
                    std::vector<double> biases(rows + 2u);
                    for (std::size_t i = 0; i < weights.size(); ++i)
                        weights[i] = data[(i + 2u) % data.size()];
                    for (std::size_t i = 0; i < input.size(); ++i)
                        input[i] = data[(i + 1u) % data.size()];
                    for (std::size_t i = 0; i < biases.size(); ++i)
                        biases[i] = data[(i + 3u) % data.size()];
                    const auto w = std::span<const double>(weights).subspan(1u, width * rows);
                    const auto x = std::span<const double>(input).subspan(1u, width);
                    const auto b = std::span<const double>(biases).subspan(1u, rows);
                    std::vector<double> expected(rows + 2u, -0.0);
                    auto actual = expected;
                    Kernel::affine_rows_scalar(w, x, b,
                                               std::span<double>(expected).subspan(1u, rows));
                    Kernel::affine_rows_scalar_target_fma(
                        w, x, b, std::span<double>(actual).subspan(1u, rows));
                    for (std::size_t i = 0; i < actual.size(); ++i)
                        ARIADNE_TESTING_EXPECT_EQUAL(
                            std::bit_cast<std::uint64_t>(actual[i]),
                            std::bit_cast<std::uint64_t>(expected[i]));
                }
            }
            std::vector<double> too_many_outputs(4u);
            ARIADNE_TESTING_EXPECT_THROWS(
                std::invalid_argument,
                Kernel::affine_rows_scalar_target_fma({}, {}, {}, too_many_outputs));
            check_reverse_candidate_equivalence(Kernel::reverse_row_scalar_fma<false>,
                                                Kernel::reverse_row_scalar_fma<true>);
            check_reverse_candidate_overflow(Kernel::reverse_row_scalar_fma<false>,
                                             Kernel::reverse_row_scalar_fma<true>);
        } else {
            ARIADNE_TESTING_EXPECT_THROWS(
                std::invalid_argument, Kernel::affine_rows_scalar_fma({}, {}, {}, {}));
            ARIADNE_TESTING_EXPECT_THROWS(
                std::invalid_argument, Kernel::affine_rows_scalar_target_fma({}, {}, {}, {}));
            ARIADNE_TESTING_EXPECT_THROWS(
                std::invalid_argument, Kernel::affine_rows_scalar_target_fma({}, {}, {}, {}));
            ARIADNE_TESTING_EXPECT_THROWS(
                std::invalid_argument, Kernel::reverse_row_scalar_fma<false>({}, {}, 0.0, {}, {}));
        }
    }

    void test_native_kernel_dispatch() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        check_affine_rows_candidate(Kernel::affine_rows_native);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
        // The measured Xeon crossover is between widths three and four.
        if (Kernel::avx_fma_available()) {
            ARIADNE_TESTING_PROVE(
                Kernel::select_reverse_row<false>(0u) == &Kernel::reverse_row_scalar<false>);
            ARIADNE_TESTING_PROVE(
                Kernel::select_reverse_row<true>(0u) == &Kernel::reverse_row_scalar<true>);
            for (std::size_t width: {1u, 2u, 3u}) {
                ARIADNE_TESTING_PROVE(
                    Kernel::select_reverse_row<false>(width) ==
                    &Kernel::Detail::reverse_row_scalar_fma_impl<false>);
                ARIADNE_TESTING_PROVE(
                    Kernel::select_reverse_row<true>(width) ==
                    &Kernel::Detail::reverse_row_scalar_fma_impl<true>);
            }
            for (std::size_t width: {4u, 5u, 6u, 7u, 8u}) {
                ARIADNE_TESTING_PROVE(
                    Kernel::select_reverse_row<false>(width) ==
                    &Kernel::Detail::reverse_row_avx_fma_impl<false>);
                ARIADNE_TESTING_PROVE(
                    Kernel::select_reverse_row<true>(width) ==
                    &Kernel::Detail::reverse_row_avx_fma_impl<true>);
            }
        } else {
            for (std::size_t width: {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
                ARIADNE_TESTING_PROVE(
                    Kernel::select_reverse_row<false>(width) ==
                    &Kernel::reverse_row_scalar<false>);
                ARIADNE_TESTING_PROVE(
                    Kernel::select_reverse_row<true>(width) ==
                    &Kernel::reverse_row_scalar<true>);
            }
        }
#endif
        const double eps = std::ldexp(1.0, -27);
        const std::vector<double> data{0.0, -0.0, 1.0 + eps, -1.0,
                                       std::numeric_limits<double>::denorm_min(), 0.375};
        for (std::size_t width: {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 31u, 127u}) {
            std::vector<double> weights(width + 2u), input(width + 2u);
            for (std::size_t i = 0; i < width + 2u; ++i) {
                weights[i] = data[i % data.size()];
                input[i] = data[(i + 2u) % data.size()];
            }
            const auto w = std::span<const double>(weights).subspan(1u, width);
            const auto x = std::span<const double>(input).subspan(1u, width);
            for (bool accumulate: {false, true}) {
                std::vector<double> expected_gradient(width + 2u, -1.0);
                std::vector<double> expected_previous(width + 2u, -0.0);
                auto actual_gradient = expected_gradient;
                auto actual_previous = expected_previous;
                for (double delta: {1.0 - eps, -0.0, -0.5, 0.25}) {
                    if (accumulate) {
                        Kernel::reverse_row_scalar<true>(
                            w, x, delta,
                            std::span<double>(expected_gradient).subspan(1u, width),
                            std::span<double>(expected_previous).subspan(1u, width));
                        Kernel::select_reverse_row<true>(width)(
                            w, x, delta,
                            std::span<double>(actual_gradient).subspan(1u, width),
                            std::span<double>(actual_previous).subspan(1u, width));
                    } else {
                        Kernel::reverse_row_scalar<false>(
                            w, x, delta,
                            std::span<double>(expected_gradient).subspan(1u, width),
                            std::span<double>(expected_previous).subspan(1u, width));
                        Kernel::select_reverse_row<false>(width)(
                            w, x, delta,
                            std::span<double>(actual_gradient).subspan(1u, width),
                            std::span<double>(actual_previous).subspan(1u, width));
                    }
                    for (std::size_t i = 0; i < width + 2u; ++i) {
                        ARIADNE_TESTING_EXPECT_EQUAL(
                            std::bit_cast<std::uint64_t>(expected_gradient[i]),
                            std::bit_cast<std::uint64_t>(actual_gradient[i]));
                        ARIADNE_TESTING_EXPECT_EQUAL(
                            std::bit_cast<std::uint64_t>(expected_previous[i]),
                            std::bit_cast<std::uint64_t>(actual_previous[i]));
                    }
                }
            }
        }
    }

    void test_independent_forward_accumulators() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        check_affine_rows_candidate(Kernel::affine_rows_portable);
        if constexpr (Kernel::neon_available)
            check_affine_rows_candidate(Kernel::affine_rows_neon);
        else
            ARIADNE_TESTING_EXPECT_THROWS(
                std::invalid_argument, Kernel::affine_rows_neon({}, {}, {}, {}));
        if (Kernel::avx_fma_available())
            check_affine_rows_candidate(Kernel::affine_rows_avx_fma);
        else
            ARIADNE_TESTING_EXPECT_THROWS(
                std::invalid_argument, Kernel::affine_rows_avx_fma({}, {}, {}, {}));
    }

    void test_packed_affine_candidates() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        using Function = void (*)(std::span<const double>, std::span<const double>,
                                  std::span<const double>, std::span<double>);
        // Reuse the complete E5 bitwise, fused-rounding and overflow oracle.
        check_affine_rows_candidate(+[](std::span<const double> w,
                                       std::span<const double> x,
                                       std::span<const double> b,
                                       std::span<double> y) {
            std::vector<double> scratch(Kernel::packed_affine_elements(x.size(), b.size()));
            Kernel::pack_affine_panel(w, x.size(), b.size(), 0u, b.size(), scratch);
            Kernel::affine_panel_packed_scalar(scratch, x, b, y);
        });
        check_affine_rows_candidate(+[](std::span<const double> w,
                                       std::span<const double> x,
                                       std::span<const double> b,
                                       std::span<double> y) {
            std::vector<double> scratch(Kernel::packed_affine_elements(x.size(), b.size()));
            Kernel::pack_affine_panel(w, x.size(), b.size(), 0u, b.size(), scratch);
            Kernel::affine_panel_packed_candidate(scratch, x, b, y);
        });

        const std::vector<double> weights{1., 2., 3., 4., 5., 6., 7., 8., 9., 10.};
        const std::vector<double> biases{0., 1., 2., 3., 4.};
        std::vector<double> scratch(6u);
        Kernel::pack_affine_panel(weights, 2u, 5u, 1u, 3u, scratch);
        const std::vector<double> expected_pack{3., 5., 7., 4., 6., 8.};
        for (std::size_t j = 0; j < scratch.size(); ++j)
            ARIADNE_TESTING_EXPECT_EQUAL(scratch[j], expected_pack[j]);
        for (Function compute: {&Kernel::affine_panel_packed_scalar,
                                &Kernel::affine_panel_packed_candidate}) {
            for (double value: {-1., 0., 1., 2.}) {
                const std::vector<double> input{value, -value};
                std::vector<double> actual(3u), expected(3u);
                Kernel::affine_rows_native(std::span<const double>(weights).subspan(2u, 6u),
                    input, std::span<const double>(biases).subspan(1u, 3u), expected);
                compute(scratch, input, std::span<const double>(biases).subspan(1u, 3u), actual);
                for (std::size_t j = 0; j < actual.size(); ++j)
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual[j]),
                                                 std::bit_cast<std::uint64_t>(expected[j]));
            }
        }
        std::vector<double> output(3u);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            Kernel::pack_affine_panel(weights, 2u, 5u, 4u, 3u, scratch));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            Kernel::pack_affine_panel(weights, 2u, 5u, 1u, 2u, scratch));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            Kernel::affine_panel_packed_candidate(scratch, {}, biases, output));
        ARIADNE_TESTING_EXPECT_THROWS(std::length_error,
            Kernel::packed_affine_elements(std::numeric_limits<std::size_t>::max(), 2u));
    }

    void test_packed_affine_pair() {
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        const double tiny = std::numeric_limits<double>::denorm_min();
        const double eps = std::ldexp(1.0, -27);
        const std::vector<double> data{0.0, -0.0, 1.0 + eps, -1.0,
                                      tiny, -tiny, 1e100, -1e-100, 0.375};
        for (std::size_t width: {0u, 1u, 2u, 7u, 31u, 127u}) {
            for (std::size_t rows: {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 17u}) {
                std::vector<double> weights(width * rows), biases(rows);
                std::vector<double> input0(width), input1(width);
                for (std::size_t i = 0; i < weights.size(); ++i)
                    weights[i] = data[(i + 3u) % data.size()];
                for (std::size_t i = 0; i < rows; ++i)
                    biases[i] = data[(i + 1u) % data.size()];
                for (std::size_t i = 0; i < width; ++i) {
                    input0[i] = data[i % data.size()];
                    input1[i] = data[(i + 4u) % data.size()];
                }
                std::vector<double> packed(width * rows);
                Kernel::pack_affine_panel(weights, width, rows, 0u, rows, packed);
                std::vector<double> y0(rows + 2u, -0.0), y1(rows + 2u, -0.0);
                auto expected0 = y0, expected1 = y1;
                Kernel::affine_rows_scalar(weights, input0, biases,
                    std::span<double>(expected0).subspan(1u, rows));
                Kernel::affine_rows_scalar(weights, input1, biases,
                    std::span<double>(expected1).subspan(1u, rows));
                Kernel::affine_panel_packed_pair(packed, input0, input1, biases,
                    std::span<double>(y0).subspan(1u, rows),
                    std::span<double>(y1).subspan(1u, rows));
                for (std::size_t i = 0; i < y0.size(); ++i) {
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(y0[i]),
                                                 std::bit_cast<std::uint64_t>(expected0[i]));
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(y1[i]),
                                                 std::bit_cast<std::uint64_t>(expected1[i]));
                }
            }
        }

        // Cancellation after a nonfinite intermediate must not hide overflow.
        // Move the bad weight through every vector lane and scalar fringe,
        // and make either of the two samples fail independently.
        constexpr std::size_t rows = 13u;
        const std::vector<double> large{1e308, -1e308};
        const std::vector<double> small{0.0, 0.0};
        std::vector<double> biases(rows, 1e308), y0(rows), y1(rows);
        std::vector<double> weights(2u * rows), packed(weights.size());
        for (std::size_t bad = 0; bad < rows; ++bad) {
            for (double& weight: weights) weight = 0.0;
            weights[2u * bad] = weights[2u * bad + 1u] = 1.0;
            Kernel::pack_affine_panel(weights, 2u, rows, 0u, rows, packed);
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                Kernel::affine_panel_packed_pair(packed, large, small, biases, y0, y1));
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                Kernel::affine_panel_packed_pair(packed, small, large, biases, y0, y1));
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            Kernel::affine_panel_packed_pair(packed, large, {}, biases, y0, y1));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            Kernel::affine_panel_packed_pair(packed, small, small, biases, y0, {}));
    }

    void test_batch_forward_layer() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        namespace Kernel = Ariadne::NeuralCpu::DenseKernel;
        using Rows = std::vector<std::vector<double>>;
        Batch::ForwardPanelScratch scratch;
        std::size_t retained = 0u;
        // Decreasing and increasing layer dimensions reuse one workspace;
        // the odd last panel and last sample must both be computed.
        for (std::size_t width: {17u, 3u, 29u}) {
            constexpr std::size_t rows = 19u;
            const std::size_t panel = 8u;
            std::vector<double> weights(width * rows), biases(rows);
            for (std::size_t i = 0; i < weights.size(); ++i)
                weights[i] = (static_cast<double>(i % 13u) - 6.0) / 8.0;
            for (std::size_t i = 0; i < rows; ++i)
                biases[i] = (static_cast<double>(i % 7u) - 3.0) / 4.0;
            for (std::size_t samples: {0u, 1u, 3u, 4u}) {
                Rows input(samples, std::vector<double>(width));
                for (std::size_t n = 0; n < samples; ++n)
                    for (std::size_t k = 0; k < width; ++k)
                        input[n][k] = (static_cast<double>((k + 3u * n) % 11u) - 5.0) / 16.0;
                Rows reference(samples, std::vector<double>(rows));
                const auto activate = [](double x) { return std::tanh(x); };
                const auto activate_row = [&](std::span<const double> affine,
                                              std::span<double> output) {
                    for (std::size_t j = 0; j < affine.size(); ++j)
                        output[j] = activate(affine[j]);
                };
                for (std::size_t n = 0; n < samples; ++n)
                    Kernel::affine_rows_scalar(weights, input[n], biases, reference[n]);
                for (auto path: {Batch::BatchAffinePath::Direct,
                                 Batch::BatchAffinePath::PackedPair}) {
                    for (bool traced: {false, true}) {
                        Rows output(samples, std::vector<double>(rows, -0.0));
                        Rows pre(samples, std::vector<double>(rows, -0.0));
                        Batch::forward_batch_layer(weights, biases, width, samples,
                            [&](std::size_t n) { return std::span<const double>(input[n]); },
                            [&](std::size_t n) { return std::span<double>(traced ? pre[n] : output[n]); },
                            [&](std::size_t n) { return std::span<double>(output[n]); },
                            activate_row, path, panel, scratch);
                        if (path == Batch::BatchAffinePath::PackedPair && samples != 0u)
                            retained = std::max(retained, width * panel);
                        ARIADNE_TESTING_EXPECT_EQUAL(scratch.retained_elements(), retained);
                        for (std::size_t n = 0; n < samples; ++n) {
                            for (std::size_t j = 0; j < rows; ++j) {
                                ARIADNE_TESTING_EXPECT_EQUAL(
                                    std::bit_cast<std::uint64_t>(output[n][j]),
                                    std::bit_cast<std::uint64_t>(activate(reference[n][j])));
                                ARIADNE_TESTING_EXPECT_EQUAL(
                                    std::bit_cast<std::uint64_t>(pre[n][j]),
                                    std::bit_cast<std::uint64_t>(traced ? reference[n][j] : -0.0));
                            }
                        }
                    }
                }
            }
        }

        const std::vector<double> weights{1.0, 1.0}, biases{1e308};
        Rows input{{0.0, 0.0}, {0.0, 0.0}, {1e308, -1e308}};
        Rows output(3u, std::vector<double>(1u));
        const auto x = [&](std::size_t n) { return std::span<const double>(input[n]); };
        const auto y = [&](std::size_t n) { return std::span<double>(output[n]); };
        const auto identity = [](std::span<const double> affine,
                                 std::span<double> result) {
            if (affine.data() != result.data())
                std::copy(affine.begin(), affine.end(), result.begin());
        };
        for (auto path: {Batch::BatchAffinePath::Direct, Batch::BatchAffinePath::PackedPair}) {
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                Batch::forward_batch_layer(weights, biases, 2u, 3u, x, y, y,
                                           identity, path, 1u, scratch));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::forward_batch_layer(weights, biases, 1u, 3u, x, y, y,
                                           identity, path, 1u, scratch));
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            Batch::forward_batch_layer(weights, biases, 2u, 3u, x, y, y,
                identity, Batch::BatchAffinePath::PackedPair, 0u, scratch));
        input[2].clear();
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            Batch::forward_batch_layer(weights, biases, 2u, 3u, x, y, y,
                identity, Batch::BatchAffinePath::PackedPair, 1u, scratch));
    }


    void test_parallel_sample_major_inference() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        const NeuralNetwork network(3u, {{5u, NeuralActivation::Tanh},
                                         {7u, NeuralActivation::Softplus},
                                         {4u, NeuralActivation::Relu},
                                         {3u, NeuralActivation::Sigmoid},
                                         {2u, NeuralActivation::Identity}});
        const auto model = neural_initialize_parameters(network, 123u);
        std::vector<std::vector<double>> inputs;
        for (std::size_t row_index = 0u; row_index < 17u; ++row_index)
            inputs.push_back({static_cast<double>(row_index) / 8.0 - 1.0,
                              -0.0, 0.125 * static_cast<double>(row_index % 5u)});
        const auto expected = Batch::infer_batch_sample_major(model, inputs);
        const auto compare = [&](const std::vector<std::vector<double>>& actual) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t row_index = 0u; row_index < expected.size(); ++row_index) {
                ARIADNE_TESTING_EXPECT_EQUAL(actual.at(row_index).size(), expected[row_index].size());
                for (std::size_t col_index = 0u; col_index < expected[row_index].size(); ++col_index)
                    ARIADNE_TESTING_EXPECT_EQUAL(
                        std::bit_cast<std::uint64_t>(actual.at(row_index).at(col_index)),
                        std::bit_cast<std::uint64_t>(expected[row_index][col_index]));
            }
        };
        for (std::size_t worker_count: {0u, 1u, 3u}) {
            ThreadPool scheduler(worker_count);
            for (std::size_t block_rows: {1u, 4u, 32u}) {
                for (std::size_t lane_limit: {1u, 2u, 4u})
                    compare(Batch::infer_batch_parallel_sample_major(
                        model, inputs, scheduler, block_rows, lane_limit));
            }
            ConcurrencyBudget spawn_budget(1u);
            {
                auto held_permit = spawn_budget.try_acquire();
                ARIADNE_TESTING_PROVE(held_permit.has_value());
                compare(Batch::infer_batch_parallel_sample_major(
                    model, inputs, scheduler, 1u, 4u, &spawn_budget));
                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{0});
            }
            compare(Batch::infer_batch_parallel_sample_major(
                model, inputs, scheduler, 1u, 4u, &spawn_budget));
            ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
            ARIADNE_TESTING_PROVE(Batch::infer_batch_parallel_sample_major(
                model, {}, scheduler, 4u, 4u).empty());
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_parallel_sample_major(model, inputs, scheduler, 0u, 4u));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_parallel_sample_major(model, inputs, scheduler, 4u, 0u));
            auto invalid_inputs = inputs;
            invalid_inputs.back().pop_back();
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_parallel_sample_major(model, invalid_inputs, scheduler, 1u, 4u));
            invalid_inputs = inputs;
            invalid_inputs.back()[0] = std::numeric_limits<double>::infinity();
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_parallel_sample_major(model, invalid_inputs, scheduler, 1u, 4u));

            const NeuralParameterSnapshot large(
                NeuralNetwork(1u, {{1u, NeuralActivation::Identity}}), {1e308, 0.0});
            std::vector<std::vector<double>> overflow_inputs(17u, {0.0});
            overflow_inputs.back()[0] = 2.0;
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                Batch::infer_batch_parallel_sample_major(
                    large, overflow_inputs, scheduler, 1u, 4u, &spawn_budget));
            ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
            ARIADNE_TESTING_EXPECT_EQUAL(scheduler.queue_size(), std::size_t{0});
            // Failure must not poison scheduler or independent results.
            compare(Batch::infer_batch_parallel_sample_major(
                model, inputs, scheduler, 1u, 4u, &spawn_budget));
        }
    }

    void test_managed_parallel_sample_major_inference() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        const NeuralNetwork network(3u, {{5u, NeuralActivation::Tanh},
                                         {7u, NeuralActivation::Softplus},
                                         {2u, NeuralActivation::Identity}});
        const auto model = neural_initialize_parameters(network, 123u);
        std::vector<std::vector<double>> inputs;
        for (std::size_t row_index = 0u; row_index < 17u; ++row_index)
            inputs.push_back({static_cast<double>(row_index) / 8.0 - 1.0, -0.0, 0.125});
        const auto expected = Batch::infer_batch_sample_major(model, inputs);
        const auto compare = [&](const std::vector<std::vector<double>>& actual) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t row_index = 0u; row_index < expected.size(); ++row_index) {
                ARIADNE_TESTING_EXPECT_EQUAL(actual.at(row_index).size(), expected[row_index].size());
                for (std::size_t col_index = 0u; col_index < expected[row_index].size(); ++col_index)
                    ARIADNE_TESTING_EXPECT_EQUAL(
                        std::bit_cast<std::uint64_t>(actual.at(row_index).at(col_index)),
                        std::bit_cast<std::uint64_t>(expected[row_index][col_index]));
            }
        };
        auto& scheduler = ThreadManager::instance();
        const auto previous_workers = scheduler.concurrency();
        ConcurrencyBudget spawn_budget(1u);
        const auto run = [&] {
            return Batch::infer_batch_parallel_sample_major(
                model, inputs, scheduler, 1u, 4u, spawn_budget);
        };
        try {
            scheduler.set_concurrency(0u);
            compare(run());
            ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
            if (scheduler.maximum_concurrency() != 0u) {
                // With one managed worker, the outer task occupies the
                // only worker. Its inner fork must join cooperatively.
                // The caller waits on a normal future, without helping.
                scheduler.set_concurrency(1u);
                compare(run());
                {
                    auto held_permit = spawn_budget.try_acquire();
                    ARIADNE_TESTING_PROVE(held_permit.has_value());
                    auto nested = scheduler.enqueue(run);
                    compare(nested.get());
                    ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{0});
                }
                {
                    auto nested = scheduler.enqueue(run);
                    compare(nested.get());
                }
                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});

                const NeuralParameterSnapshot large(
                    NeuralNetwork(1u, {{1u, NeuralActivation::Identity}}), {1e308, 0.0});
                std::vector<std::vector<double>> overflow_inputs(17u, {0.0});
                overflow_inputs.back()[0] = 2.0;
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    Batch::infer_batch_parallel_sample_major(
                        large, overflow_inputs, scheduler, 1u, 4u, spawn_budget));
                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
                // Caller-only and simultaneous caller/child failure.
                overflow_inputs.back()[0] = 0.0;
                overflow_inputs.front()[0] = 2.0;
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    Batch::infer_batch_parallel_sample_major(
                        large, overflow_inputs, scheduler, 1u, 4u, spawn_budget));
                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
                overflow_inputs.back()[0] = 2.0;
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    Batch::infer_batch_parallel_sample_major(
                        large, overflow_inputs, scheduler, 1u, 4u, spawn_budget));
                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
                compare(run());
            }
        } catch (...) {
            scheduler.set_concurrency(previous_workers);
            throw;
        }
        scheduler.set_concurrency(previous_workers);
    }

    void test_managed_parallel_layer_batch_inference() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        using Rows = std::vector<std::vector<double>>;
        const NeuralNetwork network(7u, {{19u, NeuralActivation::Tanh},
                                         {3u, NeuralActivation::Softplus},
                                         {23u, NeuralActivation::Relu},
                                         {11u, NeuralActivation::Sigmoid},
                                         {9u, NeuralActivation::Identity}});
        const auto model = neural_initialize_parameters(network, 73u);
        auto& scheduler = ThreadManager::instance();
        const auto previous_workers = scheduler.concurrency();
        ConcurrencyBudget spawn_budget(1u);
        const auto compare = [&](const Rows& actual, const Rows& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t n = 0; n < expected.size(); ++n) {
                ARIADNE_TESTING_EXPECT_EQUAL(actual.at(n).size(), expected[n].size());
                for (std::size_t j = 0; j < expected[n].size(); ++j)
                    ARIADNE_TESTING_EXPECT_EQUAL(
                        std::bit_cast<std::uint64_t>(actual.at(n).at(j)),
                        std::bit_cast<std::uint64_t>(expected[n][j]));
            }
        };
        try {
            for (std::size_t workers: {0u, 1u}) {
                if (workers > scheduler.maximum_concurrency())
                    continue;
                scheduler.set_concurrency(workers);
                for (std::size_t samples: {0u, 1u, 3u, 17u, 18u}) {
                    Rows inputs(samples, std::vector<double>(7u));
                    for (std::size_t n = 0; n < samples; ++n)
                        for (std::size_t j = 0; j < 7u; ++j)
                            inputs[n][j] = (static_cast<double>((j + 3u * n) % 17u) - 8.0) / 8.0;
                    for (auto path: {Batch::BatchAffinePath::Direct,
                                     Batch::BatchAffinePath::PackedPair}) {
                        const auto expected = Batch::infer_batch_with_path(model, inputs, path, 4u);
                        for (std::size_t grain: {1u, 5u, 32u}) {
                            compare(Batch::infer_batch_parallel_with_path(
                                model, inputs, path, 4u, scheduler, grain, 4u, spawn_budget), expected);
                            ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
                        }
                        if (workers != 0u && samples == 17u) {
                            {
                                auto permit = spawn_budget.try_acquire();
                                ARIADNE_TESTING_PROVE(permit.has_value());
                                compare(Batch::infer_batch_parallel_with_path(
                                    model, inputs, path, 4u, scheduler, 1u, 4u, spawn_budget), expected);
                                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{0});
                            }
                            auto nested = scheduler.enqueue([&] {
                                return Batch::infer_batch_parallel_with_path(
                                    model, inputs, path, 4u, scheduler, 1u, 4u, spawn_budget);
                            });
                            compare(nested.get(), expected);
                        }
                    }
                }
            }
            const auto path = Batch::BatchAffinePath::PackedPair;
            const NeuralParameterSnapshot large(
                NeuralNetwork(1u, {{1u, NeuralActivation::Identity},
                                   {1u, NeuralActivation::Identity}}),
                {1.0, 0.0, 1e308, 0.0});
            Rows inputs(17u, {0.0});
            const auto expected = Batch::infer_batch_with_path(large, inputs, path, 1u);
            for (std::size_t failing_row: {0u, 16u}) {
                inputs[failing_row][0] = 2.0;
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    Batch::infer_batch_parallel_with_path(
                        large, inputs, path, 1u, scheduler, 1u, 4u, spawn_budget));
                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
                inputs[failing_row][0] = 0.0;
                compare(Batch::infer_batch_parallel_with_path(
                    large, inputs, path, 1u, scheduler, 1u, 4u, spawn_budget), expected);
            }
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_parallel_with_path(
                    large, inputs, path, 1u, scheduler, 0u, 4u, spawn_budget));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_parallel_with_path(
                    large, inputs, path, 1u, scheduler, 1u, 0u, spawn_budget));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_parallel_with_path(
                    large, inputs, path, 0u, scheduler, 1u, 4u, spawn_budget));
            inputs.back().clear();
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_parallel_with_path(
                    large, inputs, path, 1u, scheduler, 1u, 4u, spawn_budget));
            ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
        } catch (...) {
            scheduler.set_concurrency(previous_workers);
            throw;
        }
        scheduler.set_concurrency(previous_workers);
    }

    void test_batch_candidate_policy() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        const auto network = [](std::size_t inputs, std::size_t w0,
                                std::size_t w1, std::size_t outputs) {
            return NeuralNetwork(inputs, {{w0, NeuralActivation::Tanh},
                                          {w1, NeuralActivation::Tanh},
                                          {outputs, NeuralActivation::Identity}});
        };
        const auto small = network(2u, 32u, 32u, 1u);
        for (std::size_t batch: {0u, 1u, 3u, 4u, 6u, 7u, 9u, 257u, 258u})
            ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(small, batch, true), 0u);
        for (std::size_t batch: {8u, 10u, 16u, 64u, 256u})
            ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(small, batch, true), 16u);
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(small, 16u, false), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(network(1u,32u,32u,1u), 16u, true), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(network(65u,32u,32u,1u), 16u, true), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(network(2u,31u,32u,1u), 16u, true), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(network(2u,32u,513u,1u), 16u, true), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(network(2u,32u,32u,17u), 16u, true), 0u);
        const auto large = network(64u, 512u, 512u, 16u);
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(large, 64u, true), 16u);
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(large, 66u, true), 0u);
        const auto mixed = network(7u, 33u, 65u, 9u);
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(mixed, 8u, true), 16u);
        const NeuralNetwork shallow(32u, {{32u, NeuralActivation::Identity}});
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(shallow, 16u, true), 0u);
        const NeuralNetwork deep(32u, {{32u, NeuralActivation::Tanh},
                                      {32u, NeuralActivation::Tanh},
                                      {32u, NeuralActivation::Tanh},
                                      {32u, NeuralActivation::Tanh},
                                      {1u, NeuralActivation::Identity}});
        ARIADNE_TESTING_EXPECT_EQUAL(Batch::candidate_packed_panel_rows(deep, 16u, true), 0u);
        const auto snapshot = neural_initialize_parameters(mixed, 123u);
        for (std::size_t batch: {7u, 8u, 9u, 10u}) {
            std::vector<std::vector<double>> inputs(batch, std::vector<double>(7u));
            for (std::size_t n = 0; n < batch; ++n)
                for (std::size_t k = 0; k < 7u; ++k)
                    inputs[n][k] = (static_cast<double>((k + n) % 13u) - 6.0) / 8.0;
            const auto expected = Batch::infer_batch_sample_major(snapshot, inputs);
            const auto actual = Batch::infer_batch_candidate(snapshot, inputs);
            const auto production = NeuralExecutionSession(snapshot).infer_batch(inputs);
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            ARIADNE_TESTING_EXPECT_EQUAL(production.size(), expected.size());
            for (std::size_t n = 0; n < expected.size(); ++n) {
                ARIADNE_TESTING_EXPECT_EQUAL(actual.at(n).size(), expected[n].size());
                ARIADNE_TESTING_EXPECT_EQUAL(production.at(n).size(), expected[n].size());
                for (std::size_t j = 0; j < expected[n].size(); ++j) {
                    const auto reference = std::bit_cast<std::uint64_t>(expected[n][j]);
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual.at(n).at(j)),
                                                 reference);
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(production.at(n).at(j)),
                                                 reference);
                }
            }
        }
    }

    void test_layer_batch_inference() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        using Rows = std::vector<std::vector<double>>;
        const NeuralNetwork network(7, {{19, NeuralActivation::Tanh},
                                        {3, NeuralActivation::Softplus},
                                        {23, NeuralActivation::Relu},
                                        {11, NeuralActivation::Sigmoid},
                                        {9, NeuralActivation::Identity}});
        const auto snapshot = neural_initialize_parameters(network, 73u);
        const NeuralExecutionSession session(snapshot);
        const NeuralNetwork single_network(7, {{9, NeuralActivation::Identity}});
        const auto single = neural_initialize_parameters(single_network, 91u);
        const NeuralExecutionSession single_session(single);
        for (std::size_t count: {0u, 1u, 3u, 16u}) {
            Rows input(count, std::vector<double>(7u));
            for (std::size_t n = 0; n < count; ++n)
                for (std::size_t k = 0; k < input[n].size(); ++k)
                    input[n][k] = (static_cast<double>((k + 3u * n) % 17u) - 8.0) / 8.0;
            const auto compare = [&](const NeuralParameterSnapshot& model,
                                     const NeuralExecutionSession& baseline) {
                const auto expected = baseline.infer_batch(input);
                for (auto path: {Batch::BatchAffinePath::Direct,
                                 Batch::BatchAffinePath::PackedPair}) {
                    for (std::size_t panel: {4u, 8u, 16u}) {
                        const auto actual = Batch::infer_batch_with_path(model, input, path, panel);
                        ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
                        for (std::size_t n = 0; n < expected.size(); ++n) {
                            ARIADNE_TESTING_EXPECT_EQUAL(actual.at(n).size(), expected[n].size());
                            for (std::size_t j = 0; j < expected[n].size(); ++j)
                                ARIADNE_TESTING_EXPECT_EQUAL(
                                    std::bit_cast<std::uint64_t>(actual.at(n).at(j)),
                                    std::bit_cast<std::uint64_t>(expected[n][j]));
                        }
                    }
                }
            };
            compare(snapshot, session);
            compare(single, single_session);
        }

        // A later hidden layer must still detect overflow in the odd sample.
        const NeuralParameterSnapshot huge(
            NeuralNetwork(1, {{1, NeuralActivation::Identity}, {1, NeuralActivation::Identity}}),
            {1.0, 0.0, 2.0, 0.0});
        const Rows overflow{{0.0}, {1.0}, {1e308}};
        const Rows wrong_width{{0.0}, {1.0, 2.0}};
        const Rows nonfinite{{0.0}, {std::numeric_limits<double>::infinity()}};
        for (auto path: {Batch::BatchAffinePath::Direct, Batch::BatchAffinePath::PackedPair}) {
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                Batch::infer_batch_with_path(huge, overflow, path, 4u));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_with_path(huge, wrong_width, path, 4u));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::infer_batch_with_path(huge, nonfinite, path, 4u));
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            Batch::infer_batch_with_path(huge, {}, Batch::BatchAffinePath::PackedPair, 0u));
    }

    void test_smooth_multilayer_finite_difference() {
        NeuralNetwork network(2, {
                                     {2,    NeuralActivation::Tanh},
                                     {1, NeuralActivation::Sigmoid}
        });
        std::vector<double> parameters{0.7, -0.2, 0.3, 0.6, 0.1, -0.3,
                                       1.4, -0.8, 0.2};
        NeuralExecutionSession session(NeuralParameterSnapshot(network, parameters));
        std::vector<double> input{0.4, -0.6};
        auto gradient = session.differentiate(input, {1.0});
        const double step = 1e-6;
        for (std::size_t i = 0; i < input.size(); ++i) {
            auto plus = input;
            auto minus = input;
            plus[i] += step;
            minus[i] -= step;
            const double oracle =
                (session.infer(plus).at(0) - session.infer(minus).at(0)) / (2.0 * step);
            ARIADNE_TESTING_PROVE(std::abs(gradient.input_gradient.at(i) - oracle) < 1e-6);
        }
        for (std::size_t p = 0; p < parameters.size(); ++p) {
            auto plus = parameters;
            auto minus = parameters;
            plus[p] += step;
            minus[p] -= step;
            NeuralExecutionSession greater(NeuralParameterSnapshot(network, plus));
            NeuralExecutionSession lesser(NeuralParameterSnapshot(network, minus));
            const double oracle =
                (greater.infer(input).at(0) - lesser.infer(input).at(0)) / (2.0 * step);
            ARIADNE_TESTING_PROVE(std::abs(gradient.parameter_gradient.at(p) - oracle) < 1e-6);
        }
    }




    void test_batch_activation_epilogue() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        using Rows = std::vector<std::vector<double>>;
        // Nonuniform final panel and odd sample tail. Identity omission
        // is valid only for aliased destinations; the callback must not run.
        const std::vector<double> weights{1.0, -1.0, 2.0, -2.0, 0.0};
        const std::vector<double> biases{0.0, -0.0, 1.0, -1.0, -0.0};
        const Rows inputs{{-1.0}, {0.0}, {2.0}};
        const auto x = [&](std::size_t n) { return std::span<const double>(inputs[n]); };
        Batch::ForwardPanelScratch scratch;
        for (auto path: {Batch::BatchAffinePath::Direct, Batch::BatchAffinePath::PackedPair}) {
            Rows values(inputs.size(), std::vector<double>(biases.size()));
            Rows pre(inputs.size(), std::vector<double>(biases.size()));
            const auto y = [&](std::size_t n) { return std::span<double>(values[n]); };
            const auto a = [&](std::size_t n) { return std::span<double>(pre[n]); };
            std::size_t calls = 0u;
            const auto relu = [&](std::span<const double> affine, std::span<double> out) {
                ++calls;
                ARIADNE_TESTING_EXPECT_EQUAL(affine.size(), out.size());
                ARIADNE_TESTING_PROVE(affine.size() <=
                    (path == Batch::BatchAffinePath::PackedPair ? 2u : biases.size()));
                for (std::size_t j = 0; j < affine.size(); ++j)
                    out[j] = affine[j] > 0.0 ? affine[j] : 0.0;
            };
            Batch::forward_batch_layer(weights, biases, 1u, inputs.size(),
                x, a, y, relu, path, 2u, scratch);
            ARIADNE_TESTING_EXPECT_EQUAL(calls,
                inputs.size() * (path == Batch::BatchAffinePath::PackedPair ? 3u : 1u));
            for (std::size_t n = 0; n < inputs.size(); ++n) {
                for (std::size_t j = 0; j < biases.size(); ++j) {
                    const double affine = std::fma(weights[j], inputs[n][0], biases[j]);
                    const double expected = affine > 0.0 ? affine : 0.0;
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(pre[n][j]),
                        std::bit_cast<std::uint64_t>(affine));
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(values[n][j]),
                        std::bit_cast<std::uint64_t>(expected));
                }
            }
            calls = 0u;
            Batch::forward_batch_layer(weights, biases, 1u, inputs.size(),
                x, y, y, relu, path, 2u, scratch, true);
            ARIADNE_TESTING_EXPECT_EQUAL(calls, std::size_t{0});
            for (std::size_t n = 0; n < inputs.size(); ++n)
                for (std::size_t j = 0; j < biases.size(); ++j)
                    ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(values[n][j]),
                        std::bit_cast<std::uint64_t>(std::fma(weights[j], inputs[n][0], biases[j])));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::forward_batch_layer(weights, biases, 1u, inputs.size(),
                    x, a, y, relu, path, 2u, scratch, true));
        }
        // Saturating activation cannot hide a late nonfinite affine FMA.
        const std::vector<double> large_weights{0.0, 0.0, 1e308};
        const std::vector<double> zero_biases(3u, 0.0);
        const Rows late_inputs{{0.0}, {0.0}, {-2.0}};
        Rows values(3u, std::vector<double>(3u));
        const auto late_x = [&](std::size_t n) { return std::span<const double>(late_inputs[n]); };
        const auto y = [&](std::size_t n) { return std::span<double>(values[n]); };
        const auto relu = [](std::span<const double> affine, std::span<double> out) {
            for (std::size_t j = 0; j < affine.size(); ++j)
                out[j] = affine[j] > 0.0 ? affine[j] : 0.0;
        };
        for (auto path: {Batch::BatchAffinePath::Direct, Batch::BatchAffinePath::PackedPair})
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                Batch::forward_batch_layer(large_weights, zero_biases, 1u, late_inputs.size(),
                    late_x, y, y, relu, path, 2u, scratch));
    }


    void test_bounded_reusable_trace_storage() {
        namespace Detail = Ariadne::NeuralCpu::Detail;
        const NeuralNetwork network(1u, {{1u, NeuralActivation::Identity}});
        std::vector<double> storage;
        {
            Detail::ForwardTraceBatch first(network, 8u, &storage);
            ARIADNE_TESTING_PROVE(first.sample(0).data() == storage.data());
            for (std::size_t n = 0; n < 8u; ++n)
                first.sample(n)[0] = static_cast<double>(n + 1u);
        }
        const auto* address = storage.data();
        const auto retained_trace_values = storage.capacity();
        {
            Detail::ForwardTraceBatch smaller(network, 3u, &storage);
            ARIADNE_TESTING_PROVE(smaller.sample(0).data() == address);
            ARIADNE_TESTING_EXPECT_EQUAL(storage.capacity(), retained_trace_values);
            ARIADNE_TESTING_EXPECT_EQUAL(storage.size(), std::size_t{3});
            // Reuse is not a promise of zeroed old values.
            ARIADNE_TESTING_EXPECT_EQUAL(smaller.sample(2)[0], 3.0);
        }
        {
            Detail::ForwardTraceBatch same_capacity(network, 8u, &storage);
            ARIADNE_TESTING_PROVE(same_capacity.sample(0).data() == address);
        }
        {
            Detail::ForwardTraceBatch oversized(
                network, Detail::ForwardTraceBatch::retained_value_limit + 1u, &storage);
            ARIADNE_TESTING_EXPECT_EQUAL(storage.capacity(), std::size_t{0});
            oversized.sample(Detail::ForwardTraceBatch::retained_value_limit)[0] = 4.0;
            ARIADNE_TESTING_EXPECT_EQUAL(
                oversized.sample(Detail::ForwardTraceBatch::retained_value_limit)[0], 4.0);
        }
        {
            Detail::ForwardTraceBatch again(network, 2u, &storage);
            ARIADNE_TESTING_PROVE(again.sample(0).data() == storage.data());
            ARIADNE_TESTING_PROVE(storage.capacity() <= Detail::ForwardTraceBatch::retained_value_limit);
        }
    }

    void test_activation_aware_trace_layout() {
        namespace Detail = Ariadne::NeuralCpu::Detail;
        const NeuralNetwork network(3u, {{5u, NeuralActivation::Tanh},
                                         {2u, NeuralActivation::Softplus},
                                         {4u, NeuralActivation::Relu},
                                         {1u, NeuralActivation::Sigmoid},
                                         {3u, NeuralActivation::Softplus},
                                         {2u, NeuralActivation::Identity}});
        Detail::ForwardTraceBatch trace(network, 3u);
        // 17 activation elements and 5 retained Softplus preactivations.
        constexpr std::size_t stride = 22u;
        for (std::size_t n = 0; n < 3u; ++n) {
            auto row = trace.sample(n);
            ARIADNE_TESTING_EXPECT_EQUAL(row.size(), stride);
            std::size_t offset = 0u;
            for (std::size_t i = 0; i < network.layers().size(); ++i) {
                const auto& layer = network.layers()[i];
                const auto act = trace.activation(row, i, layer.outputs);
                const auto pre = trace.preactivation(row, i, layer.outputs);
                const auto affine = trace.affine_destination(row, i, layer.outputs);
                ARIADNE_TESTING_PROVE(act.data() == row.data() + offset);
                ARIADNE_TESTING_EXPECT_EQUAL(act.size(), layer.outputs);
                offset += layer.outputs;
                if (layer.activation == NeuralActivation::Softplus) {
                    ARIADNE_TESTING_EXPECT_EQUAL(pre.size(), layer.outputs);
                    ARIADNE_TESTING_PROVE(pre.data() == row.data() + offset);
                    ARIADNE_TESTING_PROVE(affine.data() == pre.data());
                    offset += layer.outputs;
                    std::fill(pre.begin(), pre.end(), -static_cast<double>(n + 1u));
                } else {
                    ARIADNE_TESTING_PROVE(pre.empty());
                    ARIADNE_TESTING_PROVE(affine.data() == act.data());
                }
                std::fill(act.begin(), act.end(), static_cast<double>(n + 1u));
            }
            ARIADNE_TESTING_EXPECT_EQUAL(offset, stride);
        }
        const auto& readonly = trace;
        for (std::size_t n = 0; n < 3u; ++n) {
            const auto row = readonly.sample(n);
            for (std::size_t i = 0; i < network.layers().size(); ++i) {
                const auto& layer = network.layers()[i];
                for (double value: readonly.activation(row, i, layer.outputs))
                    ARIADNE_TESTING_EXPECT_EQUAL(value, static_cast<double>(n + 1u));
                for (double value: readonly.preactivation(row, i, layer.outputs))
                    ARIADNE_TESTING_EXPECT_EQUAL(value, -static_cast<double>(n + 1u));
            }
        }
        ARIADNE_TESTING_EXPECT_THROWS(std::length_error,
            Detail::ForwardTraceBatch(network, std::numeric_limits<std::size_t>::max()));
    }

    void test_activation_row_scalar_contract() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        const double tiny = std::numeric_limits<double>::denorm_min();
        const double normal = std::numeric_limits<double>::min();
        const double large = std::numeric_limits<double>::max();
        const std::vector<double> biases{
            -large, -1000.0, -1.0, -normal, -tiny, -0.0, 0.0,
            tiny, normal, 1.0, 1000.0, large};
        const auto reference = [](NeuralActivation activation, double v) {
            switch (activation) {
                case NeuralActivation::Identity: return v;
                case NeuralActivation::Relu: return v > 0.0 ? v : 0.0;
                case NeuralActivation::Tanh: return std::tanh(v);
                case NeuralActivation::Sigmoid: {
                    if (v >= 0.0)
                        return 1.0 / (1.0 + std::exp(-v));
                    const double e = std::exp(v);
                    return e / (1.0 + e);
                }
                case NeuralActivation::Softplus:
                    return v > 0.0 ? v + std::log1p(std::exp(-v))
                                   : std::log1p(std::exp(v));
                default: throw std::invalid_argument("Unknown test activation");
            }
        };
        const auto reference_derivative = [&](NeuralActivation activation, double pre, double act) {
            switch (activation) {
                case NeuralActivation::Identity: return 1.0;
                case NeuralActivation::Relu: return pre > 0.0 ? 1.0 : 0.0;
                case NeuralActivation::Tanh: return 1.0 - act * act;
                case NeuralActivation::Sigmoid: return act * (1.0 - act);
                case NeuralActivation::Softplus: return reference(NeuralActivation::Sigmoid, pre);
                default: throw std::invalid_argument("Unknown test activation");
            }
        };
        const std::vector<std::vector<double>> inputs{{1.0}, {1.0}, {1.0}};
        std::vector<std::vector<double>> cotangents(inputs.size(),
                                                   std::vector<double>(biases.size()));
        for (std::size_t n = 0; n < inputs.size(); ++n) {
            for (std::size_t j = 0; j < biases.size(); ++j) {
                constexpr double seeds[]{-0.0, 0.0, -2.0, 1.0};
                cotangents[n][j] = seeds[(n + j) % 4u];
            }
        }
        for (auto activation: {NeuralActivation::Identity, NeuralActivation::Relu,
                               NeuralActivation::Tanh, NeuralActivation::Sigmoid,
                               NeuralActivation::Softplus}) {
            // Ordered FMA(-0, 1, bias) retains a negative-zero bias.
            std::vector<double> parameters(biases.size(), -0.0);
            parameters.insert(parameters.end(), biases.begin(), biases.end());
            const NeuralParameterSnapshot snapshot(
                NeuralNetwork(1u, {{biases.size(), activation}}), parameters);
            const NeuralExecutionSession session(snapshot);
            const auto single = session.infer(inputs[0]);
            const auto sample_major = session.infer_batch(inputs);
            const auto direct = Batch::infer_batch_with_path(
                snapshot, inputs, Batch::BatchAffinePath::Direct, 4u);
            const auto packed = Batch::infer_batch_with_path(
                snapshot, inputs, Batch::BatchAffinePath::PackedPair, 4u);
            const auto sum = session.differentiate_batch(inputs, cotangents);
            const auto mean = session.differentiate_batch(inputs, cotangents,
                                                          NeuralGradientReduction::Mean);
            std::vector<NeuralGradientResult> singles;
            for (std::size_t n = 0; n < inputs.size(); ++n)
                singles.push_back(session.differentiate(inputs[n], cotangents[n]));
            for (std::size_t j = 0; j < biases.size(); ++j) {
                const double affine = std::fma(-0.0, 1.0, biases[j]);
                const double act = reference(activation, affine);
                const auto expected = std::bit_cast<std::uint64_t>(act);
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(single.at(j)), expected);
                const double local = reference_derivative(activation, affine, act);
                double reduced = 0.0;
                for (std::size_t n = 0; n < inputs.size(); ++n) {
                    const double delta = cotangents[n][j] * local;
                    reduced = std::fma(1.0, delta, reduced);
                    for (const auto index: {j, biases.size() + j}) {
                        // Each input is +1, so weight and bias gradients
                        // have exactly the same bits, including signed zero.
                        ARIADNE_TESTING_EXPECT_EQUAL(
                            std::bit_cast<std::uint64_t>(singles[n].parameter_gradient.at(index)),
                            std::bit_cast<std::uint64_t>(delta));
                    }
                    ARIADNE_TESTING_EXPECT_EQUAL(
                        std::bit_cast<std::uint64_t>(sample_major.at(n).at(j)), expected);
                    ARIADNE_TESTING_EXPECT_EQUAL(
                        std::bit_cast<std::uint64_t>(direct.at(n).at(j)), expected);
                    ARIADNE_TESTING_EXPECT_EQUAL(
                        std::bit_cast<std::uint64_t>(packed.at(n).at(j)), expected);
                }
                for (const auto index: {j, biases.size() + j}) {
                    ARIADNE_TESTING_EXPECT_EQUAL(
                        std::bit_cast<std::uint64_t>(sum.parameter_gradient.at(index)),
                        std::bit_cast<std::uint64_t>(reduced));
                    ARIADNE_TESTING_EXPECT_EQUAL(
                        std::bit_cast<std::uint64_t>(mean.parameter_gradient.at(index)),
                        std::bit_cast<std::uint64_t>(reduced / static_cast<double>(inputs.size())));
                }
            }
        }
    }

    void test_relu_kink_and_stable_derivatives() {
        NeuralExecutionSession relu(NeuralParameterSnapshot(
            NeuralNetwork(1, {
                                 {1, NeuralActivation::Relu}
        }),
            {1.0, 0.0}));
        auto at_zero = relu.differentiate({0.0}, {3.0});
        ARIADNE_TESTING_EXPECT_EQUAL(at_zero.input_gradient.at(0), 0.0);
        ARIADNE_TESTING_EXPECT_EQUAL(at_zero.parameter_gradient.at(0), 0.0);
        ARIADNE_TESTING_EXPECT_EQUAL(at_zero.parameter_gradient.at(1), 0.0);
        auto above = relu.differentiate({2.0}, {3.0});
        ARIADNE_TESTING_EXPECT_EQUAL(above.input_gradient.at(0), 3.0);
        ARIADNE_TESTING_EXPECT_EQUAL(above.parameter_gradient.at(0), 6.0);
        ARIADNE_TESTING_EXPECT_EQUAL(above.parameter_gradient.at(1), 3.0);
        for (auto act: {NeuralActivation::Softplus, NeuralActivation::Sigmoid,
                        NeuralActivation::Tanh}) {
            NeuralExecutionSession session(NeuralParameterSnapshot(
                NeuralNetwork(1, {
                                     {1, act}
            }),
                {1.0, 0.0}));
            for (double x: {-1000.0, 1000.0}) {
                auto gradient = session.differentiate({x}, {1.0});
                ARIADNE_TESTING_PROVE(std::isfinite(gradient.input_gradient.at(0)));
                ARIADNE_TESTING_PROVE(std::isfinite(gradient.parameter_gradient.at(0)));
            }
        }
    }

    void test_invalid_shapes_and_nonfinite_gradients() {
        auto session = affine_session();
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      session.differentiate({1.0}, {1.0, 1.0}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      session.differentiate({1.0, 2.0}, {1.0}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      session.differentiate({1.0, 2.0}, {1.0, std::numeric_limits<double>::infinity()}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      session.differentiate_batch({
                                                                      {1.0, 2.0}
        },
                                                                  {}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      session.differentiate_batch({
                                                                      {1.0, 2.0}
        },
                                                                  {{1.0}}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      session.differentiate_batch({}, {}, static_cast<NeuralGradientReduction>(77)));
        NeuralExecutionSession large(NeuralParameterSnapshot(
            NeuralNetwork(1, {
                                 {1, NeuralActivation::Identity}
        }),
            {1e308, 0.0}));
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                                      large.differentiate({1.0}, {1e308}));
        // Every forward value is finite, but delta * activation overflows:
        // the weight gradient is 1e308 * 1e308.
        NeuralExecutionSession huge(NeuralParameterSnapshot(
            NeuralNetwork(1, {
                                 {1, NeuralActivation::Identity}
        }),
            {1.0, 0.0}));
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                                      huge.differentiate({1e308}, {1e308}));
    }
};

int main(int argc, char** argv) {
    // Register the shared Logging thread registry before any test pool
    // creates workers, as in the Threading parallel test suite.
    (void)ThreadManager::instance();
    ARIADNE_TESTING_SUITE("derivatives");
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_affine_vjp_and_jacobian);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_batch_sum_mean_and_empty);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_variable_width_trace_batch_reuse);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_direct_accumulation_rounding_and_failures);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_checked_dense_row_primitives);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_checked_gradient_accumulation);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_portable_reverse_tile_equivalence);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_portable_reverse_tile_overflow);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_neon_reverse_tile);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_avx_fma_reverse_tile);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_independent_forward_accumulators);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_packed_affine_candidates);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_packed_affine_pair);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_batch_forward_layer);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_layer_batch_inference);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_parallel_sample_major_inference);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_managed_parallel_sample_major_inference);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_managed_parallel_layer_batch_inference);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_batch_candidate_policy);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_scalar_hardware_fma);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_native_kernel_dispatch);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_smooth_multilayer_finite_difference);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_batch_activation_epilogue);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_bounded_reusable_trace_storage);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_activation_aware_trace_layout);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_activation_row_scalar_contract);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_relu_kink_and_stable_derivatives);
    ARIADNE_TESTING_ADD_TEST(TestDerivatives, test_invalid_shapes_and_nonfinite_gradients);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
