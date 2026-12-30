/***************************************************************************
 *            benchmarks/benchmark_packed_affine.cpp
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

/** @file benchmarks/benchmark_packed_affine.cpp
 *  @brief Full-layer E5 versus bounded E6 packing, with panel diagnostics.
 */
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/packed_affine.hpp"
#include "ariadne-benchmarking.hpp"
#include "threading/thread_manager.hpp"
#include "threading/threading_command_line_interface.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;
namespace Kernel = Ariadne::NeuralCpu::DenseKernel;

enum class Mode { Direct, Packed, PackedPair, PackOnly, ComputeOnly, ComputePair };

struct Options {
    unsigned inputs = 128u;
    unsigned outputs = 128u;
    unsigned batch = 16u;
    unsigned panel = 16u;
    unsigned samples = 7u;
    unsigned iterations = 1u;
    Mode mode = Mode::Direct;
};

const char* mode_name(Mode mode) {
    switch (mode) {
        case Mode::Direct: return "direct";
        case Mode::Packed: return "packed";
        case Mode::PackedPair: return "packed-pair";
        case Mode::PackOnly: return "pack-only";
        case Mode::ComputeOnly: return "compute-only";
        case Mode::ComputePair: return "compute-pair";
        default: throw std::logic_error("Invalid affine benchmark mode");
    }
}

void run(const Options& o, const Bench::Runner& runner) {
    const std::size_t width = o.inputs, rows = o.outputs, batch = o.batch;
    const std::size_t panel = std::min<std::size_t>(o.panel, rows);
    const bool diagnostic = o.mode == Mode::PackOnly || o.mode == Mode::ComputeOnly ||
                            o.mode == Mode::ComputePair;
    const std::size_t result_rows = diagnostic ? panel : rows;
    const std::size_t scratch_size = o.mode == Mode::Direct ? 0u : width * panel;
    std::vector<double> weights(width * rows), biases(rows), inputs(width * batch);
    std::vector<double> scratch(scratch_size);
    std::vector<double> output(o.mode == Mode::PackOnly ? 0u : result_rows * batch);
    std::vector<double> expected(output.size());
    for (std::size_t r = 0; r < rows; ++r) {
        biases[r] = (static_cast<double>(r % 7u) - 3.0) / 8.0;
        for (std::size_t k = 0; k < width; ++k)
            weights[r * width + k] =
                (static_cast<double>((k + 3u * r) % 13u) - 6.0) / 16.0;
    }
    for (std::size_t n = 0; n < batch; ++n)
        for (std::size_t k = 0; k < width; ++k)
            inputs[n * width + k] =
                (static_cast<double>((k + 5u * n) % 11u) - 5.0) / 16.0;

    const auto w = std::span<const double>(weights);
    const auto b = std::span<const double>(biases);
    const auto x = [&](std::size_t n) {
        return std::span<const double>(inputs).subspan(n * width, width);
    };
    const auto y = [&](std::size_t n) {
        return std::span<double>(output).subspan(n * result_rows, result_rows);
    };
    if (o.mode != Mode::PackOnly)
        for (std::size_t n = 0; n < batch; ++n)
            Kernel::affine_rows_scalar(w.first(width * result_rows), x(n),
                b.first(result_rows),
                std::span<double>(expected).subspan(n * result_rows, result_rows));

    const auto pack = [&](std::size_t first, std::size_t count) {
        auto packed = std::span<double>(scratch).first(width * count);
        Kernel::pack_affine_panel(w, width, rows, first, count, packed);
        return packed;
    };
    const auto compute_panel = [&](std::span<const double> packed, std::size_t first,
                                   std::size_t count, bool paired) {
        std::size_t n = 0u;
        if (paired) {
            for (; batch - n >= 2u; n += 2u)
                Kernel::affine_panel_packed_pair(packed, x(n), x(n + 1u),
                    b.subspan(first, count), y(n).subspan(first, count),
                    y(n + 1u).subspan(first, count));
        }
        for (; n < batch; ++n)
            Kernel::affine_panel_packed_candidate(packed, x(n),
                b.subspan(first, count), y(n).subspan(first, count));
    };
    const auto prepare = [&] {
        std::fill(output.begin(), output.end(), 0.0);
        std::fill(scratch.begin(), scratch.end(), 0.0);
        if (o.mode == Mode::ComputeOnly || o.mode == Mode::ComputePair)
            (void)pack(0u, panel);
    };
    const auto work = [&] {
        for (std::size_t rep = 0; rep < o.iterations; ++rep) {
            switch (o.mode) {
                case Mode::Direct:
                    // Full E5 layer per sample: no panel-truncated baseline.
                    for (std::size_t n = 0; n < batch; ++n)
                        Kernel::affine_rows_native(w, x(n), b, y(n));
                    break;
                case Mode::Packed:
                case Mode::PackedPair:
                    // One bounded panel is reused across every sample.
                    for (std::size_t first = 0; first < rows; first += panel) {
                        const auto count = std::min(panel, rows - first);
                        const auto packed = pack(first, count);
                        compute_panel(packed, first, count, o.mode == Mode::PackedPair);
                    }
                    break;
                case Mode::PackOnly:
                    // Diagnostic: one panel, not the entire layer.
                    (void)pack(0u, panel);
                    Bench::keep_alive(scratch.back());
                    break;
                case Mode::ComputeOnly:
                case Mode::ComputePair:
                    // Diagnostic: same first panel, already packed.
                    compute_panel(scratch, 0u, panel, o.mode == Mode::ComputePair);
                    break;
                default:
                    throw std::logic_error("Invalid affine benchmark mode");
            }
            if (!output.empty())
                Bench::keep_alive(output.back());
        }
    };
    const auto verify = [&] {
        for (std::size_t i = 0; i < output.size(); ++i)
            if (std::bit_cast<std::uint64_t>(output[i]) !=
                std::bit_cast<std::uint64_t>(expected[i]))
                throw std::runtime_error("Affine benchmark result differs from E5 scalar");
        if (diagnostic)
            for (std::size_t k = 0; k < width; ++k)
                for (std::size_t lane = 0; lane < panel; ++lane)
                    if (scratch[k * panel + lane] != weights[lane * width + k])
                        throw std::runtime_error("Incorrect packed panel permutation");
    };
    const auto stats = Bench::summarize(runner.run(mode_name(o.mode), o.samples,
        prepare, work, verify, static_cast<double>(o.iterations)));
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "inputs,outputs,batch,panel_rows,mode,scope,iterations,scratch_bytes,"
                 "median_ns,min_ns,max_ns,mad_ns,p95_ns,samples,warmups,workers\n"
              << width << ',' << rows << ',' << batch << ',' << panel << ','
              << mode_name(o.mode) << ',' << (diagnostic ? "first-panel" : "full-layer")
              << ',' << o.iterations << ',' << scratch_size * sizeof(double) << ','
              << stats.median << ',' << stats.minimum << ',' << stats.maximum << ','
              << stats.mad << ',' << stats.p95 << ',' << stats.count << ','
              << runner.warmups() << ",1\n";
}
} // namespace

int main(int argc, const char* argv[]) {
    try {
        Options o;
        List<ArgumentParser> parsers;
        const auto add = [&](const char* name, const char* help, unsigned& field,
                             unsigned minimum, unsigned maximum) {
            auto* destination = &field;
            parsers.append(make_valued_argument_parser("", name, help,
                [destination, minimum, maximum](const String& value) -> VoidFunction {
                    const auto n = Bench::parse_unsigned<unsigned>(value);
                    if (n < minimum || n > maximum)
                        throw std::invalid_argument("Packed affine option out of range");
                    return [destination, n] { *destination = n; };
                }));
        };
        add("inputs", "Input width (1..4096)", o.inputs, 1u, 4096u);
        add("outputs", "Output width (1..4096)", o.outputs, 1u, 4096u);
        add("batch-size", "Batch size (1..1024)", o.batch, 1u, 1024u);
        add("panel-rows", "Panel width (1..256)", o.panel, 1u, 256u);
        add("samples", "Measured trials (3..51)", o.samples, 3u, 51u);
        add("iterations", "Work repetitions (1..1000000)", o.iterations, 1u, 1000000u);
        parsers.append(make_valued_argument_parser("", "mode",
            "direct, packed, packed-pair, pack-only, compute-only, compute-pair",
            [&o](const String& value) -> VoidFunction {
                const std::string name(value);
                Mode mode;
                if (name == "direct") mode = Mode::Direct;
                else if (name == "packed") mode = Mode::Packed;
                else if (name == "packed-pair") mode = Mode::PackedPair;
                else if (name == "pack-only") mode = Mode::PackOnly;
                else if (name == "compute-only") mode = Mode::ComputeOnly;
                else if (name == "compute-pair") mode = Mode::ComputePair;
                else throw std::invalid_argument("Unknown packed affine mode");
                return [&o, mode] { o.mode = mode; };
            }));
        Bench::CommandLine cli;
        ThreadManager::instance();
        cli.add(threading_command_line_contribution());
        cli.add(CommandLineContribution("ann-packed-affine-benchmark", parsers));
        if (!cli.acquire(argc, argv)) return 0;
        if (ThreadManager::instance().concurrency() != 0u)
            throw std::invalid_argument("Use --concurrency 0");
        std::cerr << "packed_candidate,"
                  << (Kernel::neon_available ? "neon" :
                      Kernel::avx_fma_available() ? "avx-fma" : "portable")
                  << '\n';
        run(o, Bench::Runner(cli.warmups(), 1u));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark_packed_affine: " << error.what() << '\n';
        return 1;
    }
}
