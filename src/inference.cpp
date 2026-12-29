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

#include <algorithm>
#include <cmath>
#include <optional>
#include <span>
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

/** @brief Contiguous, sample-major storage for dense forward intermediates.
 *
 *  Each layer occupies adjacent activation and preactivation slices. The
 *  layout is computed once for the operation, not once per sample. The
 *  original input remains owned by the caller and is not copied into the
 *  trace. A one-row instance can be overwritten for standalone batch VJP.
 */
class ForwardTraceBatch {
  public:
    ForwardTraceBatch(const NeuralNetwork& network, std::size_t samples) {
        const auto limit = values_.max_size();
        offsets_.reserve(network.layers().size());
        for (const auto& layer: network.layers()) {
            offsets_.push_back(stride_);
            if (layer.outputs > (limit - stride_) / 2u)
                throw std::length_error("Neural forward trace size overflow");
            stride_ += 2u * layer.outputs;
        }
        // A validated network has at least one layer with positive width.
        if (samples > limit / stride_)
            throw std::length_error("Neural forward trace batch size overflow");
        values_.resize(samples * stride_);
    }

    std::span<double> sample(std::size_t n) {
        return std::span<double>(values_).subspan(n * stride_, stride_);
    }

    std::span<const double> sample(std::size_t n) const {
        return std::span<const double>(values_).subspan(n * stride_, stride_);
    }

    template<class T>
    std::span<T> activation(std::span<T> row, std::size_t index,
                            std::size_t width) const {
        return row.subspan(offsets_[index], width);
    }

    template<class T>
    std::span<T> preactivation(std::span<T> row, std::size_t index,
                               std::size_t width) const {
        return row.subspan(offsets_[index] + width, width);
    }

  private:
    std::vector<std::size_t> offsets_;
    std::size_t stride_ = 0;
    std::vector<double> values_;
};

/** @brief Shared dense forward layer, with optional preactivation storage.
 *  Dense-layer specialization of the primal/adjoint two-phase scheme
 *  described in @cite Baydin2018AutomaticDifferentiation.
 */
void forward_layer(const std::vector<double>& parameters,
                   const NeuralDenseLayerLayout& layer,
                   std::span<const double> current,
                   std::span<double> next,
                   std::span<double> preactivation = {}) {
    for (std::size_t output = 0; output < layer.outputs; ++output) {
        double sum = parameters[layer.biases_offset + output];
        const std::size_t offset = layer.weights_offset + output * layer.inputs;
        for (std::size_t feature = 0; feature < layer.inputs; ++feature)
            sum = finite_fma(parameters[offset + feature], current[feature], sum);
        if (!preactivation.empty())
            preactivation[output] = sum;
        // Finite bias plus finite_fma accumulation; every supported
        // activation maps finite inputs to finite outputs.
        next[output] = activate(layer.activation, sum);
    }
}

/** @brief Two disjoint, operation-local buffers for hidden-layer values.
 *
 *  Forward activations and reverse adjoints use the same alternating
 *  layout in separate operations. Each parity needs only its largest
 *  hidden width. The caller-owned input/cotangent and result vector
 *  serve as endpoints, so a single dense layer needs no scratch.
 *  Views remain valid for the lifetime of the workspace.
 */
class LayerScratch {
  public:
    explicit LayerScratch(const NeuralNetwork& network) {
        const auto& layers = network.layers();
        std::size_t widths[2]{0u, 0u};
        for (std::size_t index = 0; index + 1u < layers.size(); ++index)
            widths[index % 2u] = std::max(widths[index % 2u], layers[index].outputs);
        for (std::size_t slot = 0; slot < 2u; ++slot)
            buffers_[slot].resize(widths[slot]);
    }

    std::span<double> hidden(std::size_t index, std::size_t width) {
        return std::span<double>(buffers_[index % 2u]).first(width);
    }

  private:
    std::vector<double> buffers_[2];
};

std::vector<double> forward(const NeuralParameterSnapshot& snapshot,
                            const std::vector<double>& input,
                            LayerScratch& scratch) {
    std::span<const double> current(input);
    const auto& layers = snapshot.network().layers();
    std::vector<double> result(snapshot.network().output_dimension());
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& layer = layers[index];
        auto next = index + 1u == layers.size()
                        ? std::span<double>(result)
                        : scratch.hidden(index, layer.outputs);
        forward_layer(snapshot.values(), layer, current, next);
        current = next;
    }
    return result;
}

/** @brief Fill an existing trace row without per-layer heap allocations.
 *  The returned view borrows the final activation slice; the caller copies
 *  it only when predictions are needed by the training loss.
 */
std::span<const double> forward_traced(const NeuralParameterSnapshot& snapshot,
                                      const std::vector<double>& input,
                                      const ForwardTraceBatch& layout,
                                      std::span<double> row) {
    std::span<const double> current(input);
    const auto& layers = snapshot.network().layers();
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& layer = layers[index];
        auto next = layout.activation(row, index, layer.outputs);
        forward_layer(snapshot.values(), layer, current, next,
                      layout.preactivation(row, index, layer.outputs));
        current = next;
    }
    return current;
}

/** @brief Write a single derivative or add it to the batch gradient.
 *
 *  A weight derivative is rounded and checked by finite_product before
 *  reaching this function. Do not fuse that product with the reduction:
 *  preserve the original separately rounded derivative followed by
 *  finite_fma(1, derivative, accumulator), including overflow and zero
 *  sign behavior. Select the destination policy once per reverse sweep.
 */
template<bool Accumulate>
void write_parameter_gradient(double& destination, double derivative) {
    if constexpr (Accumulate)
        destination = finite_fma(1.0, derivative, destination);
    else
        destination = derivative;
}

/** @brief Reverse sweep of a trace produced for this same frozen snapshot.
 *  Dense backpropagation follows the chain rule as in
 *  @cite Rumelhart1986Backpropagation and the reverse-mode formulation
 *  in @cite Baydin2018AutomaticDifferentiation.
 *  The caller validates dimensions and cotangents before entry and owns
 *  the parameter destination in canonical layout. In accumulation mode
 *  the destination holds the prior samples' reduced gradient. It is
 *  local to the operation, so a failed sweep never publishes partial data.
 *  The caller also owns the input-adjoint destination. Even when that
 *  derivative is not returned, the sweep computes and checks it.
 */
template<bool Accumulate>
void reverse_trace(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<double>& input,
    const ForwardTraceBatch& layout,
    std::span<const double> row,
    const std::vector<double>& cotangent,
    LayerScratch& scratch,
    std::span<double> parameter_gradient,
    std::span<double> input_gradient) {
    const auto& layers = snapshot.network().layers();
    const auto& parameters = snapshot.values();

    std::span<const double> upstream(cotangent);
    for (std::size_t index = layers.size(); index-- > 0;) {
        const auto& layer = layers[index];
        auto previous = index == 0u
                            ? input_gradient
                            : scratch.hidden(index - 1u, layer.inputs);
        // Accumulation must start at positive zero for each layer and
        // sample; no value from an earlier use of this slot may survive.
        std::fill(previous.begin(), previous.end(), 0.0);
        const auto activated = layout.activation(row, index, layer.outputs);
        const auto preactivated = layout.preactivation(row, index, layer.outputs);
        const auto layer_input = index == 0
                                   ? std::span<const double>(input)
                                   : layout.activation(row, index - 1u, layer.inputs);
        for (std::size_t o = 0; o < layer.outputs; ++o) {
            const double local = activation_derivative(
                layer.activation, preactivated[o], activated[o]);
            const double delta = finite_product(upstream[o], local);
            write_parameter_gradient<Accumulate>(
                parameter_gradient[layer.biases_offset + o], delta);
            const std::size_t weight_offset = layer.weights_offset + o * layer.inputs;
            for (std::size_t i = 0; i < layer.inputs; ++i) {
                write_parameter_gradient<Accumulate>(
                    parameter_gradient[weight_offset + i],
                    finite_product(delta, layer_input[i]));
                previous[i] = finite_fma(
                    parameters[weight_offset + i], delta, previous[i]);
            }
        }
        upstream = previous;
    }
}

NeuralGradientResult differentiate_validated(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<double>& input,
    const std::vector<double>& cotangent) {
    ForwardTraceBatch trace(snapshot.network(), 1u);
    auto row = trace.sample(0);
    (void)forward_traced(snapshot, input, trace, row);
    LayerScratch scratch(snapshot.network());
    NeuralGradientResult result{
        std::vector<double>(snapshot.network().input_dimension(), 0.0),
        std::vector<double>(snapshot.network().parameter_count(), 0.0)};
    reverse_trace<false>(snapshot, input, trace, row, cotangent, scratch,
                         result.parameter_gradient, result.input_gradient);
    return result;
}

} // namespace

std::vector<double> infer(const NeuralParameterSnapshot& snapshot,
                          const std::vector<double>& input) {
    validate_input(snapshot.network(), input);
    LayerScratch scratch(snapshot.network());
    return forward(snapshot, input, scratch);
}

std::vector<std::vector<double>> infer_batch(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs) {
    for (const auto& input: inputs)
        validate_input(snapshot.network(), input);
    std::vector<std::vector<double>> result;
    result.reserve(inputs.size());
    if (inputs.empty())
        return result;
    LayerScratch scratch(snapshot.network());
    for (const auto& input: inputs)
        result.push_back(forward(snapshot, input, scratch));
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
 *  RetainInputGradients selects ownership of the input adjoints, not
 *  which arithmetic is validated. Training reuses a single checked
 *  input-adjoint scratch row and does not export or mean-scale it.
 */
template<bool RetainInputGradients>
NeuralBatchGradientResult differentiate_batch_impl(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& output_cotangents,
    NeuralGradientReduction reduction,
    const ForwardTraceBatch* traces) {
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
    if (inputs.empty())
        return result;
    const auto input_width = snapshot.network().input_dimension();
    std::vector<double> input_scratch;
    if constexpr (RetainInputGradients)
        result.input_gradients.reserve(inputs.size());
    else
        input_scratch.resize(input_width);

    // For ordinary VJP, retain only one trace row and overwrite it after
    // each reverse sweep. Training already owns the full batch of traces.
    std::optional<ForwardTraceBatch> scratch;
    if (!traces)
        scratch.emplace(snapshot.network(), 1u);
    LayerScratch reverse_scratch(snapshot.network());
    for (std::size_t n = 0; n < inputs.size(); ++n) {
        if (scratch)
            (void)forward_traced(snapshot, inputs[n], *scratch, scratch->sample(0));
        const auto& layout = traces ? *traces : *scratch;
        // Each parameter is visited exactly once in a sample. Its
        // reduction order remains sample-major even though distinct
        // parameters are now reduced during the reverse sweep.
        std::span<double> input_gradient;
        if constexpr (RetainInputGradients) {
            result.input_gradients.emplace_back(input_width);
            input_gradient = std::span<double>(result.input_gradients.back());
        } else {
            input_gradient = std::span<double>(input_scratch);
        }
        reverse_trace<true>(
            snapshot, inputs[n], layout, layout.sample(traces ? n : 0u),
            output_cotangents[n], reverse_scratch, result.parameter_gradient,
            input_gradient);
    }
    if (reduction == NeuralGradientReduction::Mean) {
        const double divisor = static_cast<double>(inputs.size());
        if constexpr (RetainInputGradients)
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
    return differentiate_batch_impl<true>(snapshot, inputs, output_cotangents, reduction, nullptr);
}

std::vector<double> parameter_gradient_with_predictions(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents) {
    if (inputs.empty())
        throw std::invalid_argument("Cannot mean-reduce an empty neural batch");
    for (const auto& input: inputs)
        validate_input(snapshot.network(), input);
    ForwardTraceBatch traces(snapshot.network(), inputs.size());
    std::vector<std::vector<double>> predictions;
    predictions.reserve(inputs.size());
    for (std::size_t n = 0; n < inputs.size(); ++n) {
        const auto output = forward_traced(snapshot, inputs[n], traces, traces.sample(n));
        predictions.emplace_back(output.begin(), output.end());
    }
    const auto output_cotangents = cotangents(predictions);
    auto result = differentiate_batch_impl<false>(
        snapshot, inputs, output_cotangents, NeuralGradientReduction::Mean, &traces);
    return std::move(result.parameter_gradient);
}

} // namespace Ariadne::NeuralCpu
