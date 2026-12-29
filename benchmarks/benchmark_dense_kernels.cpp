/***************************************************************************
 *            benchmarks/benchmark_dense_kernels.cpp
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

/** @file benchmarks/benchmark_dense_kernels.cpp
 *  @brief Allocation-free hot-row timing of the native checked dense kernels.
 */
#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/dense_kernels.hpp"
#include "ariadne-benchmarking.hpp"
#include "threading/thread_manager.hpp"
#include "threading/threading_command_line_interface.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;
namespace Kernel = Ariadne::NeuralCpu::DenseKernel;

enum class ReverseImplementation { Selected, Scalar, Portable, Neon, AvxFma, ScalarFma };
enum class ForwardGroup { None, Scalar, Portable, Neon, AvxFma, ScalarFma };

struct Options {
    unsigned width = 0u;
    unsigned samples = 11u;
    unsigned iterations = 4096u;
    ReverseImplementation implementation = ReverseImplementation::Selected;
    ForwardGroup forward_group = ForwardGroup::None;
    unsigned forward_outputs = 4u;
};

// Bounded dyadic data make the oracle exact, including across all
// repetitions. Vary a scalar argument to avoid measuring an invariant row.
double coefficient(std::size_t iteration) {
    return static_cast<double>(iteration % 7u + 1u) / 8.0;
}

// Same output count and workload for every candidate. Normalize by
// individual output rows, not group calls, and verify every row outside timing.
template<ForwardGroup Group>
void run_forward_group(std::size_t width, const Bench::Runner& runner, const Options& options) {
    const std::size_t rows = options.forward_outputs;
    const std::string operation = "affine_group" + std::to_string(rows);
    std::vector<double> weights(rows * width), input(width);
    std::vector<double> biases(rows), output(rows), checksum(rows), tail(rows);
    for (std::size_t i = 0; i < width; ++i)
        input[i] = (static_cast<double>(i % 11u) - 5.0) / 16.0;
    for (std::size_t row = 0; row < rows; ++row) {
        biases[row] = static_cast<double>(row + 1u) / 8.0;
        tail[row] = biases[row];
        for (std::size_t i = 0; i < width; ++i) {
            weights[row * width + i] = (static_cast<double>((i + 3u * row) % 13u) - 6.0) / 16.0;
            if (i != 0u)
                tail[row] += weights[row * width + i] * input[i];
        }
    }
    double coefficient_sum = 0.0;
    for (std::size_t n = 0; n < options.iterations; ++n)
        coefficient_sum += coefficient(n);

    const auto row_calls = rows * options.iterations;
    const auto times = runner.run(operation.c_str(), options.samples, [&] {
        std::fill(checksum.begin(), checksum.end(), 0.0);
    }, [&] {
        for (std::size_t n = 0; n < options.iterations; ++n) {
            input.front() = coefficient(n);
            if constexpr (Group == ForwardGroup::Scalar)
                Kernel::affine_rows_scalar(weights, input, biases, output);
            else if constexpr (Group == ForwardGroup::Portable)
                Kernel::affine_rows_portable(weights, input, biases, output);
            else if constexpr (Group == ForwardGroup::Neon)
                Kernel::affine_rows_neon(weights, input, biases, output);
            else if constexpr (Group == ForwardGroup::AvxFma)
                Kernel::affine_rows_avx_fma(weights, input, biases, output);
            else if constexpr (Group == ForwardGroup::ScalarFma)
                Kernel::affine_rows_scalar_fma(weights, input, biases, output);
            for (std::size_t row = 0; row < rows; ++row)
                checksum[row] += output[row];
            Bench::keep_alive(output.front());
        }
        Bench::keep_alive(checksum.front());
    }, [&] {
        for (std::size_t row = 0; row < rows; ++row) {
            const double expected =
                static_cast<double>(options.iterations) * tail[row] +
                weights[row * width] * coefficient_sum;
            const double last = tail[row] + weights[row * width] * coefficient(options.iterations - 1u);
            if (checksum[row] != expected || output[row] != last)
                throw std::runtime_error("incorrect affine group benchmark result");
        }
    }, static_cast<double>(row_calls));
    const auto stats = Bench::summarize(times);
    std::cout << width << ',' << operation << ',' << row_calls << ','
              << stats.median << ',' << stats.minimum << ',' << stats.maximum << ','
              << stats.mad << ',' << stats.p95 << ',' << stats.count << ','
              << runner.warmups() << ",1\n";
}

void run(std::size_t width, const Bench::Runner& runner, const Options& options) {
    switch (options.forward_group) {
        case ForwardGroup::None:
            break;
        case ForwardGroup::Scalar:
            run_forward_group<ForwardGroup::Scalar>(width, runner, options);
            return;
        case ForwardGroup::Portable:
            run_forward_group<ForwardGroup::Portable>(width, runner, options);
            return;
        case ForwardGroup::Neon:
            run_forward_group<ForwardGroup::Neon>(width, runner, options);
            return;
        case ForwardGroup::AvxFma:
            run_forward_group<ForwardGroup::AvxFma>(width, runner, options);
            return;
        case ForwardGroup::ScalarFma:
            run_forward_group<ForwardGroup::ScalarFma>(width, runner, options);
            return;
        default:
            throw std::invalid_argument("Unknown forward group implementation");
    }
    std::vector<double> weights(width), input(width);
    for (std::size_t i = 0; i < width; ++i) {
        weights[i] = (static_cast<double>(i % 13u) - 6.0) / 16.0;
        input[i] = (static_cast<double>(i % 11u) - 5.0) / 16.0;
    }
    const double original_first = input.front();
    const double bias = 0.125;
    double tail_dot = bias;
    for (std::size_t i = 1; i < width; ++i)
        tail_dot += weights[i] * input[i];
    double coefficient_sum = 0.0;
    for (std::size_t n = 0; n < options.iterations; ++n)
        coefficient_sum += coefficient(n);

    const auto report = [&](const char* operation, auto prepare, auto work, auto verify) {
        const auto times = runner.run(operation, options.samples, prepare, work, verify,
                                      static_cast<double>(options.iterations));
        const auto stats = Bench::summarize(times);
        std::cout << width << ',' << operation << ',' << options.iterations << ','
                  << stats.median << ',' << stats.minimum << ',' << stats.maximum << ','
                  << stats.mad << ',' << stats.p95 << ',' << stats.count << ','
                  << runner.warmups() << ",1\n";
    };

    double checksum = 0.0;
    double last = 0.0;
    const double expected_checksum =
        static_cast<double>(options.iterations) * tail_dot + weights.front() * coefficient_sum;
    const double expected_last =
        tail_dot + weights.front() * coefficient(options.iterations - 1u);
    report("affine_row", [&] { checksum = 0.0; last = 0.0; }, [&] {
        for (std::size_t n = 0; n < options.iterations; ++n) {
            input.front() = coefficient(n);
            last = Kernel::affine_row(weights, input, bias);
            checksum += last;
            Bench::keep_alive(last);
        }
        Bench::keep_alive(checksum);
    }, [&] {
        if (checksum != expected_checksum || last != expected_last)
            throw std::runtime_error("incorrect affine row benchmark result");
    });
    input.front() = original_first;

    std::vector<double> gradient(width), previous(width);
    const auto prepare_reverse = [&] {
        std::fill(gradient.begin(), gradient.end(), 0.125);
        std::fill(previous.begin(), previous.end(), -0.25);
    };
    const auto work_reverse = [&]<bool Accumulate, ReverseImplementation Implementation> {
        for (std::size_t n = 0; n < options.iterations; ++n) {
            const double delta = coefficient(n);
            if constexpr (Implementation == ReverseImplementation::Portable)
                Kernel::reverse_row_portable<Accumulate>(weights, input, delta, gradient, previous);
            else if constexpr (Implementation == ReverseImplementation::Neon)
                Kernel::reverse_row_neon<Accumulate>(weights, input, delta, gradient, previous);
            else if constexpr (Implementation == ReverseImplementation::AvxFma)
                Kernel::reverse_row_avx_fma<Accumulate>(weights, input, delta, gradient, previous);
            else if constexpr (Implementation == ReverseImplementation::ScalarFma)
                Kernel::reverse_row_scalar_fma<Accumulate>(weights, input, delta, gradient, previous);
            else if constexpr (Implementation == ReverseImplementation::Scalar)
                Kernel::reverse_row_scalar<Accumulate>(weights, input, delta, gradient, previous);
            else
                Kernel::reverse_row<Accumulate>(weights, input, delta, gradient, previous);
            // Keep each row's observable writes in the timed operation.
            Bench::keep_alive(gradient.front());
            Bench::keep_alive(previous.front());
        }
    };
    const auto verify_reverse = [&](bool accumulate) {
        for (std::size_t i = 0; i < width; ++i) {
            const double expected_gradient = accumulate
                ? 0.125 + coefficient_sum * input[i]
                : coefficient(options.iterations - 1u) * input[i];
            const double expected_previous = -0.25 + coefficient_sum * weights[i];
            if (gradient[i] != expected_gradient || previous[i] != expected_previous)
                throw std::runtime_error("incorrect reverse row benchmark result");
        }
    };
    const auto report_reverse = [&]<ReverseImplementation Implementation> {
        report("reverse_write", prepare_reverse,
               [&] { work_reverse.template operator()<false, Implementation>(); },
               [&] { verify_reverse(false); });
        report("reverse_accumulate", prepare_reverse,
               [&] { work_reverse.template operator()<true, Implementation>(); },
               [&] { verify_reverse(true); });
    };
    switch (options.implementation) {
        case ReverseImplementation::Selected:
            report_reverse.template operator()<ReverseImplementation::Selected>();
            break;
        case ReverseImplementation::Scalar:
            report_reverse.template operator()<ReverseImplementation::Scalar>();
            break;
        case ReverseImplementation::Portable:
            report_reverse.template operator()<ReverseImplementation::Portable>();
            break;
        case ReverseImplementation::Neon:
            report_reverse.template operator()<ReverseImplementation::Neon>();
            break;
        case ReverseImplementation::AvxFma:
            report_reverse.template operator()<ReverseImplementation::AvxFma>();
            break;
        case ReverseImplementation::ScalarFma:
            report_reverse.template operator()<ReverseImplementation::ScalarFma>();
            break;
        default:
            throw std::invalid_argument("Unknown reverse implementation");
    }
}
} // namespace

int main(int argc, const char* argv[]) {
    try {
        Options options;
        List<ArgumentParser> parsers;
        parsers.append(make_valued_argument_parser(
            "", "width", "Select one feature width (1..4096)",
            [&options](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 4096u)
                    throw std::invalid_argument("width out of range");
                return [&options, n] { options.width = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "n", "samples", "Measured trials (3..51)",
            [&options](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n < 3u || n > 51u)
                    throw std::invalid_argument("sample count out of range");
                return [&options, n] { options.samples = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "iterations", "Row calls per measured trial (1..1000000)",
            [&options](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 1000000u)
                    throw std::invalid_argument("iteration count out of range");
                return [&options, n] { options.iterations = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "reverse-kernel", "Reverse implementation: selected, scalar, portable, neon, avx-fma, scalar-fma (when available)",
            [&options](const String& value) -> VoidFunction {
                const std::string name(value);
                if (name == "selected")
                    return [&options] { options.implementation = ReverseImplementation::Selected; };
                if (name == "scalar")
                    return [&options] { options.implementation = ReverseImplementation::Scalar; };
                if (name == "portable")
                    return [&options] { options.implementation = ReverseImplementation::Portable; };
                if (name == "neon") {
                    if (!Kernel::neon_available)
                        throw std::invalid_argument("ARM64 NEON reverse kernel unavailable in this build");
                    return [&options] { options.implementation = ReverseImplementation::Neon; };
                }
                if (name == "avx-fma") {
                    if (!Kernel::avx_fma_available())
                        throw std::invalid_argument("x86 AVX+FMA reverse kernel unavailable");
                    return [&options] { options.implementation = ReverseImplementation::AvxFma; };
                }
                if (name == "scalar-fma") {
                    if (!Kernel::avx_fma_available())
                        throw std::invalid_argument("x86 scalar hardware FMA unavailable");
                    return [&options] { options.implementation = ReverseImplementation::ScalarFma; };
                }
                throw std::invalid_argument("unknown reverse implementation");
            }));
        parsers.append(make_valued_argument_parser(
            "", "forward-group", "Measure affine groups only: scalar, portable, neon, avx-fma, scalar-fma",
            [&options](const String& value) -> VoidFunction {
                const std::string name(value);
                if (name == "scalar")
                    return [&options] { options.forward_group = ForwardGroup::Scalar; };
                if (name == "portable")
                    return [&options] { options.forward_group = ForwardGroup::Portable; };
                if (name == "neon") {
                    if (!Kernel::neon_available)
                        throw std::invalid_argument("ARM64 NEON forward kernel unavailable");
                    return [&options] { options.forward_group = ForwardGroup::Neon; };
                }
                if (name == "avx-fma") {
                    if (!Kernel::avx_fma_available())
                        throw std::invalid_argument("x86 AVX+FMA forward kernel unavailable");
                    return [&options] { options.forward_group = ForwardGroup::AvxFma; };
                }
                if (name == "scalar-fma") {
                    if (!Kernel::avx_fma_available())
                        throw std::invalid_argument("x86 scalar hardware FMA unavailable");
                    return [&options] { options.forward_group = ForwardGroup::ScalarFma; };
                }
                throw std::invalid_argument("unknown forward group implementation");
            }));
        parsers.append(make_valued_argument_parser(
            "", "forward-outputs", "Affine group output count (1..4, default 4)",
            [&options](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 4u)
                    throw std::invalid_argument("forward output count out of range");
                return [&options, n] { options.forward_outputs = n; };
            }));
        Bench::CommandLine cli;
        ThreadManager::instance();
        cli.add(threading_command_line_contribution());
        cli.add(CommandLineContribution("ann-dense-kernel-benchmark", parsers));
        if (!cli.acquire(argc, argv))
            return 0;
        if (ThreadManager::instance().concurrency() != 0u)
            throw std::invalid_argument("Sequential kernel benchmark: use --concurrency 0");

        if (options.forward_group != ForwardGroup::None &&
            options.implementation != ReverseImplementation::Selected)
            throw std::invalid_argument("Choose either forward-group or reverse-kernel");
        if (options.forward_group == ForwardGroup::None && options.forward_outputs != 4u)
            throw std::invalid_argument("forward-outputs requires forward-group");
        const char* group_name = options.forward_group == ForwardGroup::ScalarFma ? "scalar-fma" :
                                 options.forward_group == ForwardGroup::AvxFma ? "avx-fma" :
                                 options.forward_group == ForwardGroup::Neon ? "neon" :
                                 options.forward_group == ForwardGroup::Portable ? "portable" :
                                 options.forward_group == ForwardGroup::Scalar ? "scalar" : "none";
        if (options.forward_group != ForwardGroup::None)
            std::cerr << "forward_group," << group_name << '\n';
        const char* implementation = options.implementation == ReverseImplementation::ScalarFma
                                         ? "scalar-fma" :
                                     options.implementation == ReverseImplementation::AvxFma
                                         ? "avx-fma" :
                                     options.implementation == ReverseImplementation::Neon
                                         ? "neon" :
                                     options.implementation == ReverseImplementation::Portable
                                         ? "portable" :
                                     options.implementation == ReverseImplementation::Scalar
                                         ? "scalar" : "selected";
        if (options.forward_group == ForwardGroup::None)
            std::cerr << "reverse_kernel," << implementation << '\n';
        const Bench::Runner runner(cli.warmups(), 1u);
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        std::cout << "width,operation,iterations,median_ns_per_row,min_ns_per_row,"
                     "max_ns_per_row,mad_ns_per_row,p95_ns_per_row,samples,warmups,workers\n";
        if (options.width != 0u) {
            run(options.width, runner, options);
        } else {
            const std::size_t widths[] = {1u, 2u, 3u, 4u, 7u, 8u, 12u, 16u,
                                          31u, 32u, 63u, 64u, 127u, 128u,
                                          255u, 256u, 511u, 512u, 1024u};
            for (const auto width: widths)
                run(width, runner, options);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark_dense_kernels: " << error.what() << '\n';
        return 1;
    }
}
