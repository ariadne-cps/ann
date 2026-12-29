/***************************************************************************
 *            benchmarks/benchmark_engine.cpp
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

/** @file benchmarks/benchmark_engine.cpp
 *  @brief Fixed-work native CPU baseline for controller-shaped networks.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <iostream>
#include <random>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

#include "ariadne-ann.hpp"
#include "ariadne-benchmarking.hpp"
#include "threading/thread_manager.hpp"
#include "threading/threading_command_line_interface.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;

struct Shape {
    const char* name;
    std::size_t inputs, width, depth, outputs;
};

struct Options {
    unsigned batch = 0u;
    unsigned samples = 5u;
    unsigned epochs = 0u;
    std::uint64_t seed = 42u;
    std::string shape;
};

void run(const Shape& shape, std::size_t batch, const Bench::Runner& runner,
         const Options& selection, unsigned warmups) {
    std::vector<NeuralDenseLayerSpec> layers;
    for (std::size_t i = 0; i < shape.depth; ++i)
        layers.push_back({shape.width, NeuralActivation::Tanh});
    layers.push_back({shape.outputs, NeuralActivation::Identity});
    const auto initial = neural_initialize_parameters(
        NeuralNetwork(shape.inputs, layers), selection.seed);
    std::vector<std::vector<double>> inputs(batch, std::vector<double>(shape.inputs));
    std::vector<std::vector<double>> targets(batch, std::vector<double>(shape.outputs));
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t i = 0; i < shape.inputs; ++i)
            inputs[n][i] = std::sin(0.13 * static_cast<double>((n + 1u) * (i + 2u)) + 0.01 * static_cast<double>(selection.seed % 101u));
        for (std::size_t o = 0; o < shape.outputs; ++o)
            targets[n][o] = std::tanh(inputs[n][o % shape.inputs] +
                                      0.3 * inputs[n][(o + 1u) % shape.inputs]);
    }
    NeuralExecutionSession execution(initial);
    NeuralOptimizerOptions options;
    options.kind = NeuralOptimizerKind::AdamW;
    NeuralTrainingSession trainer(initial, options);
    const auto report = [&](const char* operation, auto work, auto prepare, auto verify) {
        Bench::Samples times;
        for (unsigned trial = 0; trial < selection.samples + warmups; ++trial) {
            const auto measured = runner.run(operation, 1u, prepare, work, verify);
            if (trial >= warmups)
                times.add(measured.values().at(0u));
        }
        std::cout << shape.name << ',' << initial.network().parameter_count()
                  << ',' << batch << ',' << selection.seed << ',' << operation << ','
                  << Bench::summarize(times).median << '\n';
    };
    std::vector<std::vector<double>> result;
    report("infer_batch", [&] { result = execution.infer_batch(inputs); Bench::keep_alive(result); },
           [] {}, [&] {
               if (result.size() != batch || result.front().size() != shape.outputs)
                   throw std::runtime_error("invalid inference result");
               for (const auto& row: result)
                   for (double value: row)
                       if (!std::isfinite(value))
                           throw std::runtime_error("nonfinite inference result");
           });
    const auto check_vector = [](const std::vector<double>& values, std::size_t count) {
        if (values.size() != count)
            throw std::runtime_error("invalid derivative or inference dimension");
        for (double value: values)
            if (!std::isfinite(value))
                throw std::runtime_error("nonfinite derivative or inference");
    };
    if (batch == 1u) {
        std::vector<double> output;
        report("infer_single", [&] { output = execution.infer(inputs.front()); Bench::keep_alive(output); },
               [] {}, [&] { check_vector(output, shape.outputs); });
        std::vector<std::vector<double>> jacobian;
        report("input_jacobian", [&] { jacobian = execution.input_jacobian(inputs.front()); Bench::keep_alive(jacobian); },
               [] {}, [&] {
                   if (jacobian.size() != shape.outputs)
                       throw std::runtime_error("invalid Jacobian rows");
                   for (const auto& row: jacobian)
                       check_vector(row, shape.inputs);
               });
    }
    const std::vector<std::vector<double>> cotangents(batch, std::vector<double>(shape.outputs, 1.0));
    NeuralBatchGradientResult gradients;
    report("batch_vjp", [&] {
        gradients = execution.differentiate_batch(inputs, cotangents, NeuralGradientReduction::Mean);
        Bench::keep_alive(gradients);
    }, [] {}, [&] {
        check_vector(gradients.parameter_gradient, initial.network().parameter_count());
        if (gradients.input_gradients.size() != batch)
            throw std::runtime_error("invalid batch gradient rows");
        for (const auto& row: gradients.input_gradients)
            check_vector(row, shape.inputs);
    });
    double loss = 0.0;
    report("train_step", [&] { loss = trainer.train_batch(inputs, targets); Bench::keep_alive(loss); },
           [&] { trainer = NeuralTrainingSession(initial, options); },
           [&] {
               if (trainer.steps() != 1u || !std::isfinite(loss))
                   throw std::runtime_error("invalid training result");
           });
    if (selection.epochs != 0u) {
        // Independent pseudorandom streams for training and held-out states.
        const auto dataset = [&](std::size_t count, std::uint64_t seed) {
            std::mt19937_64 random(seed);
            std::vector<std::vector<double>> x(count, std::vector<double>(shape.inputs));
            std::vector<std::vector<double>> y(count, std::vector<double>(shape.outputs));
            for (std::size_t n = 0; n < count; ++n) {
                for (double& value: x[n])
                    value = 2.0 * static_cast<double>(random() >> 11u) / 9007199254740992.0 - 1.0;
                for (std::size_t o = 0; o < shape.outputs; ++o)
                    y[n][o] = std::tanh(x[n][o % shape.inputs] +
                                        0.3 * x[n][(o + 1u) % shape.inputs]);
            }
            return std::make_pair(std::move(x), std::move(y));
        };
        const auto training = dataset(1024u, selection.seed);
        const auto validation = dataset(256u, selection.seed ^ UINT64_C(0x9e3779b97f4a7c15));
        double initial_loss = 0.0, final_loss = 0.0;
        std::size_t steps = 0u;
        report("train_epochs", [&] {
            for (unsigned epoch = 0; epoch < selection.epochs; ++epoch) {
                for (std::size_t begin = 0; begin < training.first.size(); begin += batch) {
                    const auto end = std::min(begin + batch, training.first.size());
                    using Difference = std::vector<std::vector<double>>::difference_type;
                    const auto first = static_cast<Difference>(begin);
                    const auto last = static_cast<Difference>(end);
                    const std::vector<std::vector<double>> x(training.first.begin() + first, training.first.begin() + last);
                    const std::vector<std::vector<double>> y(training.second.begin() + first, training.second.begin() + last);
                    (void)trainer.train_batch(x, y);
                }
            }
            final_loss = trainer.loss_batch(validation.first, validation.second);
            Bench::keep_alive(final_loss);
        }, [&] {
            trainer = NeuralTrainingSession(initial, options);
            initial_loss = trainer.loss_batch(validation.first, validation.second);
        }, [&] {
            steps = trainer.steps();
            if (steps != static_cast<std::size_t>(selection.epochs) * ((1024u + batch - 1u) / batch) ||
                !std::isfinite(initial_loss) || !std::isfinite(final_loss))
                throw std::runtime_error("invalid epoch trial");
        });
        std::cerr << "validation," << shape.name << ',' << batch << ',' << selection.seed
                  << ',' << selection.epochs << ',' << steps << ',' << initial_loss
                  << ',' << final_loss << '\n';
    }
}
} // namespace

int main(int argc, const char* argv[]) {
    try {
        Options selection;
        List<ArgumentParser> parsers;
        parsers.append(make_valued_argument_parser(
            "b", "batch-size", "Single batch size (1..4096)",
            [&selection](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 4096u)
                    throw std::invalid_argument("batch size out of range");
                return [&selection, n] { selection.batch = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "n", "samples", "Measured trials (3..51)",
            [&selection](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n < 3u || n > 51u)
                    throw std::invalid_argument("sample count out of range");
                return [&selection, n] { selection.samples = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "seed", "Model and workload seed",
            [&selection](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<std::uint64_t>(value);
                return [&selection, n] { selection.seed = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "shape", "Select one named workload",
            [&selection](const String& value) -> VoidFunction {
                const std::string name(value);
                return [&selection, name] { selection.shape = name; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "epochs", "Optional fixed-epoch campaign (1..1000)",
            [&selection](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 1000u)
                    throw std::invalid_argument("epoch count out of range");
                return [&selection, n] { selection.epochs = n; };
            }));
        Bench::CommandLine cli;
        ThreadManager::instance();
        cli.add(threading_command_line_contribution());
        cli.add(CommandLineContribution("ann-engine-benchmark", parsers));
        if (!cli.acquire(argc, argv))
            return 0;
        if (ThreadManager::instance().concurrency() != 0u)
            throw std::invalid_argument("Sequential baseline: use --concurrency 0");
        const Bench::Runner runner(0u, 1u);
        std::cout << "shape,parameters,batch,seed,operation,median_ns\n";
        const Shape shapes[] = {
            {"pendulum", 2u, 32u, 2u, 1u},
            {"cartpole", 4u, 64u, 2u, 1u},
            {"manipulator", 12u, 128u, 2u, 6u},
            {"quadrotor", 12u, 128u, 3u, 4u},
            {"multidimensional", 32u, 256u, 3u, 8u},
            {"stress", 64u, 512u, 3u, 16u}
        };
        bool matched = false;
        for (const auto& shape: shapes) {
            if (!selection.shape.empty() && selection.shape != shape.name)
                continue;
            matched = true;
            if (selection.batch != 0u) {
                run(shape, selection.batch, runner, selection, cli.warmups());
            } else {
                for (std::size_t batch: {1u, 16u, 64u, 256u})
                    if (std::string(shape.name) != "stress" || batch <= 64u)
                        run(shape, batch, runner, selection, cli.warmups());
            }
        }
        if (!matched)
            throw std::invalid_argument("unknown workload shape");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark_engine: " << error.what() << '\n';
        return 1;
    }
}
