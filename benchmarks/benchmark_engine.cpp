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
#include <cmath>
#include <cstddef>
#include <iostream>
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

void run(const Shape& shape, std::size_t batch, const Bench::Runner& runner) {
    std::vector<NeuralDenseLayerSpec> layers;
    for (std::size_t i = 0; i < shape.depth; ++i)
        layers.push_back({shape.width, NeuralActivation::Tanh});
    layers.push_back({shape.outputs, NeuralActivation::Identity});
    const auto initial = neural_initialize_parameters(
        NeuralNetwork(shape.inputs, layers), 42u);
    std::vector<std::vector<double>> inputs(batch, std::vector<double>(shape.inputs));
    std::vector<std::vector<double>> targets(batch, std::vector<double>(shape.outputs));
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t i = 0; i < shape.inputs; ++i)
            inputs[n][i] = std::sin(0.13 * static_cast<double>((n + 1u) * (i + 2u)));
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
        for (unsigned trial = 0; trial < 7u; ++trial) {
            const auto measured = runner.run(operation, 1u, prepare, work, verify);
            if (trial >= 2u)
                times.add(measured.values().at(0u));
        }
        std::cout << shape.name << ',' << initial.network().parameter_count()
                  << ',' << batch << ',' << operation << ','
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
}
} // namespace

int main(int argc, const char* argv[]) {
    try {
        Bench::CommandLine cli;
        ThreadManager::instance();
        cli.add(threading_command_line_contribution());
        if (!cli.acquire(argc, argv))
            return 0;
        if (ThreadManager::instance().concurrency() != 0u)
            throw std::invalid_argument("Sequential baseline: use --concurrency 0");
        const Bench::Runner runner(0u, 1u);
        std::cout << "shape,parameters,batch,operation,median_ns\n";
        const Shape shapes[] = {
            {"pendulum", 2u, 32u, 2u, 1u},
            {"cartpole", 4u, 64u, 2u, 1u},
            {"manipulator", 12u, 128u, 2u, 6u},
            {"quadrotor", 12u, 128u, 3u, 4u},
            {"multidimensional", 32u, 256u, 3u, 8u},
            {"stress", 64u, 512u, 3u, 16u}
        };
        for (const auto& shape: shapes)
            for (std::size_t batch: {1u, 16u, 64u, 256u})
                if (std::string(shape.name) != "stress" || batch <= 64u)
                    run(shape, batch, runner);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark_engine: " << error.what() << '\n';
        return 1;
    }
}
