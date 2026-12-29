/***************************************************************************
 *            src/inference.cpp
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

/** @file src/inference.cpp
 *  @brief Implement CPU inference and reverse-mode derivatives.
 */

#include "ann/inference.hpp"
#include "training_forward.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace Ariadne::NeuralCpu {
namespace {

double sigmoid(double x) {
    if (x >= 0.0)
        return 1.0 / (1.0 + std::exp(-x));
    const double exp_x = std::exp(x);
    return exp_x / (1.0 + exp_x);
}

// Activation dispatch is a table lookup: NeuralNetwork validates every layer
// activation at construction, so no defensive default branch is needed here.
double activate(NeuralActivation activation, double x) {
    static constexpr double (*const table[])(double) = {
        [](double v) { return v; },
        [](double v) { return v > 0.0 ? v : 0.0; },
        [](double v) { return std::tanh(v); },
        [](double v) { return sigmoid(v); },
        [](double v) {
            return v > 0.0 ? v + std::log1p(std::exp(-v))
                           : std::log1p(std::exp(v));
        },
    };
    return table[static_cast<unsigned>(activation)](x);
}

double activation_derivative(NeuralActivation activation,
                             double preactivation, double activated) {
    static constexpr double (*const table[])(double, double) = {
        [](double, double) { return 1.0; },
        [](double pre, double) { return pre > 0.0 ? 1.0 : 0.0; },
        [](double, double act) { return 1.0 - act * act; },
        [](double, double act) { return act * (1.0 - act); },
        [](double pre, double) { return sigmoid(pre); },
    };
    return table[static_cast<unsigned>(activation)](preactivation, activated);
}

double finite_product(double lhs, double rhs) {
    const double value = lhs * rhs;
    if (!std::isfinite(value))
        throw std::overflow_error("Non-finite neural gradient product");
    return value;
}

double finite_fma(double lhs, double rhs, double initial) {
    const double value = std::fma(lhs, rhs, initial);
    if (!std::isfinite(value))
        throw std::overflow_error("Non-finite neural arithmetic result");
    return value;
}

void validate_input(const NeuralNetwork& network,
                    const std::vector<double>& input) {
    if (input.size() != network.input_dimension())
        throw std::invalid_argument("Wrong number of neural input features");
    for (double x: input)
        if (!std::isfinite(x))
            throw std::invalid_argument("Neural inputs must be finite");
}

void validate_cotangent(const NeuralNetwork& network,
                        const std::vector<double>& cotangent) {
    if (cotangent.size() != network.output_dimension())
        throw std::invalid_argument("Wrong number of output cotangent features");
    for (double x: cotangent)
        if (!std::isfinite(x))
            throw std::invalid_argument("Neural output cotangents must be finite");
}

void validate_reduction(NeuralGradientReduction reduction) {
    switch (reduction) {
        case NeuralGradientReduction::Sum:
        case NeuralGradientReduction::Mean:
            return;
        default:
            throw std::invalid_argument("Unknown neural gradient reduction");
    }
}

struct ForwardTrace {
    std::vector<std::vector<double>> activations;
    std::vector<std::vector<double>> preactivations;
};

/** @brief Shared forward kernel; optionally cache intermediates for reverse mode.
 *  Dense-layer specialization of the primal/adjoint two-phase scheme
 *  described in @cite Baydin2018AutomaticDifferentiation.
 */
std::vector<double> forward(const NeuralParameterSnapshot& snapshot,
                            const std::vector<double>& input,
                            ForwardTrace* trace = nullptr) {
    std::vector<double> current = input;
    if (trace) {
        trace->activations.reserve(snapshot.network().layers().size() + 1);
        trace->preactivations.reserve(snapshot.network().layers().size());
        trace->activations.push_back(input);
    }
    const auto& parameters = snapshot.values();
    for (const auto& layer: snapshot.network().layers()) {
        std::vector<double> next(layer.outputs);
        std::vector<double> preactivation;
        if (trace)
            preactivation.resize(layer.outputs);
        for (std::size_t output = 0; output < layer.outputs; ++output) {
            double sum = parameters[layer.biases_offset + output];
            const std::size_t offset = layer.weights_offset + output * layer.inputs;
            for (std::size_t feature = 0; feature < layer.inputs; ++feature)
                sum = finite_fma(parameters[offset + feature], current[feature], sum);
            if (trace)
                preactivation[output] = sum;
            // sum is finite (finite bias plus finite_fma accumulation) and
            // every activation maps finite inputs to finite outputs.
            next[output] = activate(layer.activation, sum);
        }
        if (trace) {
            trace->preactivations.push_back(std::move(preactivation));
            trace->activations.push_back(next);
        }
        current = std::move(next);
    }
    return current;
}

/** @brief Reverse sweep of a trace produced for this same frozen snapshot.
 *  Dense backpropagation follows the chain rule as in
 *  @cite Rumelhart1986Backpropagation and the reverse-mode formulation
 *  in @cite Baydin2018AutomaticDifferentiation.
 *  The caller validates dimensions and cotangents before entry.
 */
NeuralGradientResult reverse_trace(
    const NeuralParameterSnapshot& snapshot,
    const ForwardTrace& trace,
    const std::vector<double>& cotangent) {
    const auto& layers = snapshot.network().layers();
    const auto& parameters = snapshot.values();

    NeuralGradientResult result{
        std::vector<double>(snapshot.network().input_dimension(), 0.0),
        std::vector<double>(snapshot.network().parameter_count(), 0.0)};
    std::vector<double> upstream = cotangent;
    for (std::size_t index = layers.size(); index-- > 0;) {
        const auto& layer = layers[index];
        std::vector<double> previous(layer.inputs, 0.0);
        for (std::size_t o = 0; o < layer.outputs; ++o) {
            const double local = activation_derivative(
                layer.activation, trace.preactivations[index][o],
                trace.activations[index + 1][o]);
            const double delta = finite_product(upstream[o], local);
            result.parameter_gradient[layer.biases_offset + o] = delta;
            const std::size_t weight_offset = layer.weights_offset + o * layer.inputs;
            for (std::size_t i = 0; i < layer.inputs; ++i) {
                result.parameter_gradient[weight_offset + i] =
                    finite_product(delta, trace.activations[index][i]);
                previous[i] = finite_fma(
                    parameters[weight_offset + i], delta, previous[i]);
            }
        }
        upstream = std::move(previous);
    }
    result.input_gradient = std::move(upstream);
    return result;
}

NeuralGradientResult differentiate_validated(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<double>& input,
    const std::vector<double>& cotangent) {
    ForwardTrace trace;
    (void)forward(snapshot, input, &trace);
    return reverse_trace(snapshot, trace, cotangent);
}

} // namespace

std::vector<double> infer(const NeuralParameterSnapshot& snapshot,
                          const std::vector<double>& input) {
    validate_input(snapshot.network(), input);
    return forward(snapshot, input);
}

std::vector<std::vector<double>> infer_batch(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs) {
    for (const auto& input: inputs)
        validate_input(snapshot.network(), input);
    std::vector<std::vector<double>> result;
    result.reserve(inputs.size());
    for (const auto& input: inputs)
        result.push_back(forward(snapshot, input));
    return result;
}

NeuralGradientResult differentiate(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<double>& input,
    const std::vector<double>& output_cotangent) {
    validate_input(snapshot.network(), input);
    validate_cotangent(snapshot.network(), output_cotangent);
    return differentiate_validated(snapshot, input, output_cotangent);
}

std::vector<std::vector<double>> input_jacobian(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<double>& input) {
    validate_input(snapshot.network(), input);
    std::vector<std::vector<double>> jacobian;
    jacobian.reserve(snapshot.network().output_dimension());
    std::vector<double> cotangent(snapshot.network().output_dimension(), 0.0);
    for (std::size_t o = 0; o < cotangent.size(); ++o) {
        cotangent[o] = 1.0;
        jacobian.push_back(differentiate_validated(
                               snapshot, input, cotangent)
                               .input_gradient);
        cotangent[o] = 0.0;
    }
    return jacobian;
}

namespace {

/** @brief Shared reduction for standalone VJP and training.
 *  When traces are supplied they were produced internally, in input order,
 *  for this snapshot. No caller-owned trace crosses the public interface.
 */
NeuralBatchGradientResult differentiate_batch_impl(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& output_cotangents,
    NeuralGradientReduction reduction,
    const std::vector<ForwardTrace>* traces) {
    validate_reduction(reduction);
    if (inputs.size() != output_cotangents.size())
        throw std::invalid_argument("Mismatched neural gradient batch sizes");
    if (inputs.empty() && reduction == NeuralGradientReduction::Mean)
        throw std::invalid_argument("Cannot mean-reduce an empty neural batch");
    for (std::size_t n = 0; n < inputs.size(); ++n) {
        validate_input(snapshot.network(), inputs[n]);
        validate_cotangent(snapshot.network(), output_cotangents[n]);
    }
    NeuralBatchGradientResult result{
        {}, std::vector<double>(snapshot.network().parameter_count(), 0.0)};
    result.input_gradients.reserve(inputs.size());
    for (std::size_t n = 0; n < inputs.size(); ++n) {
        auto gradient = traces
                            ? reverse_trace(snapshot, (*traces)[n], output_cotangents[n])
                            : differentiate_validated(snapshot, inputs[n], output_cotangents[n]);
        result.input_gradients.push_back(std::move(gradient.input_gradient));
        for (std::size_t p = 0; p < result.parameter_gradient.size(); ++p)
            result.parameter_gradient[p] = finite_fma(
                1.0, gradient.parameter_gradient[p], result.parameter_gradient[p]);
    }
    if (reduction == NeuralGradientReduction::Mean) {
        const double divisor = static_cast<double>(inputs.size());
        for (auto& row: result.input_gradients)
            for (double& value: row)
                value /= divisor;
        for (double& value: result.parameter_gradient)
            value /= divisor;
    }
    return result;
}

} // namespace

NeuralBatchGradientResult differentiate_batch(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& output_cotangents,
    NeuralGradientReduction reduction) {
    return differentiate_batch_impl(snapshot, inputs, output_cotangents, reduction, nullptr);
}

NeuralBatchGradientResult differentiate_batch_with_predictions(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents) {
    if (inputs.empty())
        throw std::invalid_argument("Cannot mean-reduce an empty neural batch");
    for (const auto& input: inputs)
        validate_input(snapshot.network(), input);
    std::vector<ForwardTrace> traces(inputs.size());
    std::vector<std::vector<double>> predictions;
    predictions.reserve(inputs.size());
    for (std::size_t n = 0; n < inputs.size(); ++n)
        predictions.push_back(forward(snapshot, inputs[n], &traces[n]));
    const auto output_cotangents = cotangents(predictions);
    return differentiate_batch_impl(snapshot, inputs, output_cotangents,
                                    NeuralGradientReduction::Mean, &traces);
}

} // namespace Ariadne::NeuralCpu
