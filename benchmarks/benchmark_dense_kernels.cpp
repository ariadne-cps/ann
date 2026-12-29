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

enum class ReverseImplementation { Selected, Scalar, Portable, Neon, AvxFma };

struct Options {
    unsigned width = 0u;
    unsigned samples = 11u;
    unsigned iterations = 4096u;
    ReverseImplementation implementation = ReverseImplementation::Selected;
};

// Bounded dyadic data make the oracle exact, including across all
// repetitions. Vary a scalar argument to avoid measuring an invariant row.
double coefficient(std::size_t iteration) {
    return static_cast<double>(iteration % 7u + 1u) / 8.0;
}

void run(std::size_t width, const Bench::Runner& runner, const Options& options) {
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
            "", "reverse-kernel", "Reverse implementation: selected, scalar, portable, neon, avx-fma (when available)",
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
                throw std::invalid_argument("unknown reverse implementation");
            }));
        Bench::CommandLine cli;
        ThreadManager::instance();
        cli.add(threading_command_line_contribution());
        cli.add(CommandLineContribution("ann-dense-kernel-benchmark", parsers));
        if (!cli.acquire(argc, argv))
            return 0;
        if (ThreadManager::instance().concurrency() != 0u)
            throw std::invalid_argument("Sequential kernel benchmark: use --concurrency 0");

        const char* implementation = options.implementation == ReverseImplementation::AvxFma
                                         ? "avx-fma" :
                                     options.implementation == ReverseImplementation::Neon
                                         ? "neon" :
                                     options.implementation == ReverseImplementation::Portable
                                         ? "portable" :
                                     options.implementation == ReverseImplementation::Scalar
                                         ? "scalar" : "selected";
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
