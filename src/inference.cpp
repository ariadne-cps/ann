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
#include "dense_kernels.hpp"
#include "batch_forward.hpp"
#include "training_forward.hpp"
#include "forward_trace.hpp"
#include "threading/concurrency_budget.hpp"
#include "threading/floating_point_environment.hpp"
#include "threading/task_group.hpp"
#include "threading/thread_manager.hpp"
#include "threading/thread_pool.hpp"

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <exception>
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

/** @brief Apply one homogeneous activation row, in-place or into a trace slice.
 *  E7 moves activation selection outside the element loop without changing
 *  any scalar formula, affine rounding, or intermediate finiteness check.
 *  Identity preserves every bit and does not traverse an aliased row.
 *  The remaining loops are specialized by activation, not by CPU or
 *  forward producer. No approximate transcendental implementation is used.
 */
template<NeuralActivation Activation>
void activate_row(std::span<const double> affine, std::span<double> output) {
    if constexpr (Activation == NeuralActivation::Identity) {
        if (affine.data() != output.data())
            std::copy(affine.begin(), affine.end(), output.begin());
    } else {
        for (std::size_t i = 0; i < affine.size(); ++i) {
            const double v = affine[i];
            if constexpr (Activation == NeuralActivation::Relu)
                output[i] = v > 0.0 ? v : 0.0;
            else if constexpr (Activation == NeuralActivation::Tanh)
                output[i] = std::tanh(v);
            else if constexpr (Activation == NeuralActivation::Sigmoid)
                output[i] = sigmoid(v);
            else {
                static_assert(Activation == NeuralActivation::Softplus);
                output[i] = v > 0.0 ? v + std::log1p(std::exp(-v))
                                    : std::log1p(std::exp(v));
            }
        }
    }
}

using ActivationRow = void (*)(std::span<const double>, std::span<double>);

ActivationRow select_activation_row(NeuralActivation activation) {
    switch (activation) {
        case NeuralActivation::Identity: return activate_row<NeuralActivation::Identity>;
        case NeuralActivation::Relu: return activate_row<NeuralActivation::Relu>;
        case NeuralActivation::Tanh: return activate_row<NeuralActivation::Tanh>;
        case NeuralActivation::Sigmoid: return activate_row<NeuralActivation::Sigmoid>;
        case NeuralActivation::Softplus: return activate_row<NeuralActivation::Softplus>;
        default: throw std::invalid_argument("Unknown neural activation");
    }
}

/** @brief Scalar local derivative selected at layer granularity by reverse_trace.
 *  Preserve the existing formulas and the computational ReLU derivative
 *  at zero. The argument is the activated value, except for Softplus,
 *  which receives its original preactivation. The checked upstream product remains
 *  a separate operation in the reverse sweep.
 */
template<NeuralActivation Activation>
double activation_derivative([[maybe_unused]] double value) {
    if constexpr (Activation == NeuralActivation::Identity)
        return 1.0;
    else if constexpr (Activation == NeuralActivation::Relu)
        return value > 0.0 ? 1.0 : 0.0;
    else if constexpr (Activation == NeuralActivation::Tanh)
        return 1.0 - value * value;
    else if constexpr (Activation == NeuralActivation::Sigmoid)
        return value * (1.0 - value);
    else {
        static_assert(Activation == NeuralActivation::Softplus);
        return sigmoid(value);
    }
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

using Detail::ForwardTraceBatch;

/** @brief Shared dense forward layer, with optional preactivation storage.
 *  Dense-layer specialization of the primal/adjoint two-phase scheme
 *  described in @cite Baydin2018AutomaticDifferentiation.
 */
void forward_layer(const std::vector<double>& parameters,
                   const NeuralDenseLayerLayout& layer,
                   std::span<const double> current,
                   std::span<double> next,
                   std::span<double> preactivation = {}) {
    const std::span<const double> values(parameters);
    const auto layer_weights = values.subspan(
        layer.weights_offset, layer.outputs * layer.inputs);
    const auto layer_biases = values.subspan(layer.biases_offset, layer.outputs);
    // Write directly into next unless the reverse formula needs the
    // original affine values. Only then keep a distinct trace slice.
    const auto affine_output = preactivation.empty() ? next : preactivation;
    DenseKernel::affine_rows_native(layer_weights, current, layer_biases, affine_output);
    if (layer.activation != NeuralActivation::Identity || affine_output.data() != next.data())
        select_activation_row(layer.activation)(affine_output, next);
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
    const std::span<const double> parameters(snapshot.values());

    std::span<const double> upstream(cotangent);
    for (std::size_t index = layers.size(); index-- > 0;) {
        const auto& layer = layers[index];
        auto previous = index == 0u
                            ? input_gradient
                            : scratch.hidden(index - 1u, layer.inputs);
        // Accumulation must start at positive zero for each layer and
        // sample; no value from an earlier use of this slot may survive.
        std::fill(previous.begin(), previous.end(), 0.0);
        // Dispatch once for this layer, outside the output-neuron loop.
        const auto reverse_kernel = DenseKernel::select_reverse_row<Accumulate>(layer.inputs);
        const auto activated = layout.activation(row, index, layer.outputs);
        const auto layer_input = index == 0
                                   ? std::span<const double>(input)
                                   : layout.activation(row, index - 1u, layer.inputs);
        // Select a homogeneous derivative once for the layer. The same
        // loop body is instantiated for each activation, retaining the
        // selected checked row kernel and increasing output order.
        const auto reverse_layer = [&]<NeuralActivation Activation>() {
            const auto derivative_values = [&] {
                if constexpr (Activation == NeuralActivation::Softplus)
                    return layout.preactivation(row, index, layer.outputs);
                else
                    return activated;
            }();
            for (std::size_t o = 0; o < layer.outputs; ++o) {
                const double local = activation_derivative<Activation>(derivative_values[o]);
                const double delta = DenseKernel::finite_product(upstream[o], local);
                DenseKernel::write_gradient<Accumulate>(
                    parameter_gradient[layer.biases_offset + o], delta);
                const std::size_t weight_offset = layer.weights_offset + o * layer.inputs;
                reverse_kernel(parameters.subspan(weight_offset, layer.inputs), layer_input, delta,
                               parameter_gradient.subspan(weight_offset, layer.inputs), previous);
            }
        };
        switch (layer.activation) {
            case NeuralActivation::Identity:
                reverse_layer.template operator()<NeuralActivation::Identity>();
                break;
            case NeuralActivation::Relu:
                reverse_layer.template operator()<NeuralActivation::Relu>();
                break;
            case NeuralActivation::Tanh:
                reverse_layer.template operator()<NeuralActivation::Tanh>();
                break;
            case NeuralActivation::Sigmoid:
                reverse_layer.template operator()<NeuralActivation::Sigmoid>();
                break;
            case NeuralActivation::Softplus:
                reverse_layer.template operator()<NeuralActivation::Softplus>();
                break;
            default:
                throw std::invalid_argument("Unknown neural activation");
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

std::vector<std::vector<double>> Detail::infer_batch_sample_major(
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

namespace {

// One admission and execution contract for explicit pools and the
// existing managed scheduler. No new scheduler or global budget.
class IndependentBlockPlan {
  public:
    IndependentBlockPlan(std::size_t row_count, std::size_t minimum_block_rows,
                         std::size_t lane_limit, std::size_t worker_count,
                         ConcurrencyBudget* spawn_budget) : row_count_(row_count) {
        if (minimum_block_rows == 0u || lane_limit == 0u)
            throw std::invalid_argument("Neural parallel block and lane limits must be positive");
        if (row_count == 0u)
            return;
        caller_rounding_ = std::fegetround();
        const auto requested = std::min(
            1u + std::min(lane_limit - 1u, worker_count),
            1u + (row_count - 1u) / minimum_block_rows);
        block_count_ = caller_rounding_ == -1 ? 1u : requested;
        if (spawn_budget && block_count_ > 1u) {
            permits_.reserve(block_count_ - 1u);
            for (std::size_t lane_index = 1u; lane_index < block_count_; ++lane_index) {
                auto permit = spawn_budget->try_acquire();
                if (!permit)
                    break;
                permits_.push_back(std::move(*permit));
            }
            block_count_ = 1u + permits_.size();
        }
    }

    std::size_t blocks() const noexcept { return block_count_; }

    template<class Scheduler, class Work>
    void execute(Scheduler& scheduler, Work&& work) const {
        execute(scheduler, row_count_, work);
    }

    // Reuse the same admitted lanes for a shorter final wave; no new
    // permits or scheduler configuration are needed.
    template<class Scheduler, class Work>
    void execute(Scheduler& scheduler, std::size_t active_rows, Work&& work) const {
        const auto active_blocks = std::min(block_count_, active_rows);
        if (active_blocks == 0u)
            return;
        if (active_blocks == 1u) {
            work(0u, active_rows);
            return;
        }
        const auto run_block = [&](std::size_t block_index) {
            ScopedRoundingMode rounding(caller_rounding_);
            const auto base_rows = active_rows / active_blocks;
            const auto extra_rows = active_rows % active_blocks;
            const auto first_row = block_index * base_rows + std::min(block_index, extra_rows);
            const auto last_row = first_row + base_rows + (block_index < extra_rows ? 1u : 0u);
            work(first_row, last_row);
        };
        // TaskGroup owns tracked children and targeted cooperative joins.
        // On submission failure its destructor still joins prior children.
        // Keep the callable and the admission permits alive through join.
        TaskGroup<Scheduler> group(scheduler);
        for (std::size_t block_index = 1u; block_index < active_blocks; ++block_index)
            group.fork([&run_block, block_index] { run_block(block_index); });
        std::exception_ptr failure;
        try {
            run_block(0u);
        } catch (...) {
            failure = std::current_exception();
        }
        try {
            group.join();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
        if (failure)
            std::rethrow_exception(failure);
    }

  private:
    std::size_t row_count_;
    std::size_t block_count_ = 0u;
    int caller_rounding_ = -1;
    std::vector<ConcurrencyBudget::Permit> permits_;
};

// Shared operation-local forward admission, released before loss/reverse.
struct ManagedForwardOptions {
    ThreadManager& scheduler;
    std::size_t minimum_block_rows;
    std::size_t lane_limit;
    ConcurrencyBudget& spawn_budget;
};

template<class Work>
decltype(auto) with_managed_forward_blocks(
    std::size_t samples, std::optional<Detail::BatchAffinePath> path,
    const ManagedForwardOptions& options, Work&& work) {
    const bool paired = path == Detail::BatchAffinePath::PackedPair;
    const auto units = paired ? samples / 2u + samples % 2u : samples;
    const auto grain = paired ? options.minimum_block_rows / 2u + options.minimum_block_rows % 2u
                              : options.minimum_block_rows;
    const IndependentBlockPlan plan(units, grain, options.lane_limit,
                                    options.scheduler.concurrency(), &options.spawn_budget);
    const auto run_blocks = [&](std::size_t, auto&& block_work) {
        plan.execute(options.scheduler, block_work);
    };
    return work(run_blocks);
}

template<class Scheduler>
std::vector<std::vector<double>> infer_batch_parallel_impl(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    Scheduler& scheduler, std::size_t worker_count, std::size_t minimum_block_rows,
    std::size_t lane_limit, ConcurrencyBudget* spawn_budget) {
    const IndependentBlockPlan plan(inputs.size(), minimum_block_rows, lane_limit,
                                    worker_count, spawn_budget);
    if (plan.blocks() <= 1u)
        return Detail::infer_batch_sample_major(snapshot, inputs);
    for (const auto& input: inputs)
        validate_input(snapshot.network(), input);
    std::vector<std::vector<double>> result(inputs.size());
    plan.execute(scheduler, [&](std::size_t first_row, std::size_t last_row) {
        LayerScratch scratch(snapshot.network());
        for (std::size_t row_index = first_row; row_index < last_row; ++row_index)
            result[row_index] = forward(snapshot, inputs[row_index], scratch);
    });
    return result;
}

} // namespace

std::vector<std::vector<double>> Detail::infer_batch_parallel_sample_major(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    ThreadPool& scheduler, std::size_t minimum_block_rows, std::size_t lane_limit,
    ConcurrencyBudget* spawn_budget) {
    return infer_batch_parallel_impl(snapshot, inputs, scheduler, scheduler.num_threads(),
                                     minimum_block_rows, lane_limit, spawn_budget);
}

std::vector<std::vector<double>> Detail::infer_batch_parallel_sample_major(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    ThreadManager& scheduler, std::size_t minimum_block_rows, std::size_t lane_limit,
    ConcurrencyBudget& spawn_budget) {
    return infer_batch_parallel_impl(snapshot, inputs, scheduler, scheduler.concurrency(),
                                     minimum_block_rows, lane_limit, &spawn_budget);
}

std::vector<std::vector<double>> infer_batch(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs) {
    return Detail::infer_batch_candidate(snapshot, inputs);
}

std::vector<std::vector<double>> infer_batch_with_context(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const NeuralCpuParallelContext& context) {
    const auto& calibration = Detail::reference_dispatch_calibration(context.profile);
    const Detail::ManagedBatchTraining managed{
        context.scheduler, 1u, context.lane_limit, context.spawn_budget};
    const auto panel = Detail::candidate_packed_panel_rows(snapshot.network(), inputs.size());
    const Detail::BatchTrainingPath path{Detail::BatchAffinePath::PackedPair, panel};
    return Detail::infer_batch_calibrated(snapshot, inputs, panel ? &path : nullptr,
                                          managed, calibration);
}

std::vector<std::vector<double>> Detail::infer_batch_candidate(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs) {
    const auto panel = candidate_packed_panel_rows(snapshot.network(), inputs.size());
    if (panel == 0u)
        return infer_batch_sample_major(snapshot, inputs);
    return infer_batch_with_path(snapshot, inputs, BatchAffinePath::PackedPair, panel);
}

namespace Detail {
namespace {

template<class RunBlocks>
std::vector<std::vector<double>> infer_batch_with_path_impl(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    BatchAffinePath path, std::size_t panel_rows, RunBlocks run_blocks) {
    if (path != BatchAffinePath::Direct && path != BatchAffinePath::PackedPair)
        throw std::invalid_argument("Unknown batch affine path");
    if (path == BatchAffinePath::PackedPair && panel_rows == 0u)
        throw std::invalid_argument("Zero batch affine panel width");
    for (const auto& input: inputs)
        validate_input(snapshot.network(), input);
    if (inputs.empty())
        return {};

    const auto samples = inputs.size();
    const auto& layers = snapshot.network().layers();
    const std::span<const double> parameters(snapshot.values());
    // Each parity holds only the largest hidden layer of that parity.
    // The original input and returned sample rows are the endpoints.
    std::size_t widths[2]{0u, 0u};
    for (std::size_t index = 0; index + 1u < layers.size(); ++index)
        widths[index % 2u] = std::max(widths[index % 2u], layers[index].outputs);
    std::vector<double> buffers[2];
    for (std::size_t slot = 0; slot < 2u; ++slot) {
        if (widths[slot] != 0u && samples > buffers[slot].max_size() / widths[slot])
            throw std::length_error("Neural hidden batch workspace size overflow");
        buffers[slot].resize(samples * widths[slot]);
    }
    std::vector<std::vector<double>> result;
    result.reserve(samples);
    for (std::size_t n = 0; n < samples; ++n)
        result.emplace_back(snapshot.network().output_dimension());

    ForwardPanelScratch scratch;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& layer = layers[index];
        const auto input_at = [&](std::size_t n) -> std::span<const double> {
            if (index == 0u)
                return inputs[n];
            return std::span<const double>(buffers[(index - 1u) % 2u])
                .subspan(n * layer.inputs, layer.inputs);
        };
        const auto output_at = [&](std::size_t n) -> std::span<double> {
            if (index + 1u == layers.size())
                return result[n];
            return std::span<double>(buffers[index % 2u])
                .subspan(n * layer.outputs, layer.outputs);
        };
        forward_batch_layer(
            parameters.subspan(layer.weights_offset, layer.inputs * layer.outputs),
            parameters.subspan(layer.biases_offset, layer.outputs),
            layer.inputs, samples, input_at, output_at, output_at,
            select_activation_row(layer.activation),
            path, panel_rows, scratch, layer.activation == NeuralActivation::Identity,
            run_blocks);
    }
    return result;
}

} // namespace

std::vector<std::vector<double>> infer_batch_with_path(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    BatchAffinePath path, std::size_t panel_rows) {
    return infer_batch_with_path_impl(snapshot, inputs, path, panel_rows, SerialBatchBlocks{});
}

std::vector<std::vector<double>> infer_batch_parallel_with_path(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    BatchAffinePath path, std::size_t panel_rows,
    ThreadManager& scheduler, std::size_t minimum_block_rows, std::size_t lane_limit,
    ConcurrencyBudget& spawn_budget) {
    const ManagedForwardOptions options{scheduler, minimum_block_rows, lane_limit, spawn_budget};
    return with_managed_forward_blocks(inputs.size(), path, options, [&](auto run_blocks) {
        return infer_batch_with_path_impl(snapshot, inputs, path, panel_rows, run_blocks);
    });
}

} // namespace Detail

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

/** @brief Bounded parallel reverse candidate with strictly ordered reduction.
 *  Each admitted lane owns one sample gradient and the usual adjoint
 *  scratch. The existing reverse kernel writes separately rounded checked
 *  derivatives (@cite Rumelhart1986Backpropagation, @cite Baydin2018AutomaticDifferentiation).
 *  After joining, reduce each sample into the positive-zero initialized
 *  result with the original checked FMA, in increasing sample order.
 *  Either the caller owns the full range or admitted blocks own disjoint
 *  contiguous parameter ranges. No partial sums are combined, and the final mean remains outside
 *  this function. Independent failures may be detected in a different
 *  order, but no nonfinite intermediate may produce a successful result.
 *  Return false for a single admitted lane: use the original fused serial
 *  path instead of allocating any per-lane parameter gradient.
 */
bool reverse_batch_ordered_waves(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& output_cotangents,
    const ForwardTraceBatch& traces, const ManagedForwardOptions& options,
    std::span<double> reduced, Detail::BatchReversePath reverse_path,
    Detail::TrainingPhaseTimings* phase_timings) {
    const IndependentBlockPlan plan(inputs.size(), options.minimum_block_rows,
                                    options.lane_limit, options.scheduler.concurrency(),
                                    &options.spawn_budget);
    const auto lanes = plan.blocks();
    if (lanes <= 1u)
        return false;

    // Caller-side wall intervals include task submission and join,
    // not summed worker CPU time. No clocks in ordinary measurements
    // or in the original coarse phase profile.
    using Clock = std::chrono::steady_clock;
    const bool split_waves = phase_timings && phase_timings->split_reverse_waves;
    const auto setup_started = split_waves ? Clock::now() : Clock::time_point{};
    const auto elapsed_ns = [](Clock::time_point started) {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - started).count());
    };
    struct ReverseSlot {
        LayerScratch scratch;
        std::vector<double> gradient;
        std::vector<double> input_adjoint;

        explicit ReverseSlot(const NeuralNetwork& network)
            : scratch(network), gradient(network.parameter_count()),
              input_adjoint(network.input_dimension()) {}
    };
    std::vector<ReverseSlot> slots;
    slots.reserve(lanes);
    for (std::size_t lane_index = 0u; lane_index < lanes; ++lane_index)
        slots.emplace_back(snapshot.network());
    if (split_waves) {
        phase_timings->reverse_wave_setup_ns += elapsed_ns(setup_started);
        ++phase_timings->reverse_wave_batches;
    }

    const auto accumulate = DenseKernel::select_gradient_accumulation(reduced.size());
    for (std::size_t first = 0u; first < inputs.size();) {
        const auto count = std::min(lanes, inputs.size() - first);
        const auto produce_started = split_waves ? Clock::now() : Clock::time_point{};
        plan.execute(options.scheduler, count, [&](std::size_t begin, std::size_t end) {
            for (std::size_t slot_index = begin; slot_index < end; ++slot_index) {
                const auto n = first + slot_index;
                auto& slot = slots[slot_index];
                reverse_trace<false>(snapshot, inputs[n], traces, traces.sample(n),
                    output_cotangents[n], slot.scratch, slot.gradient, slot.input_adjoint);
            }
        });
        if (split_waves)
            phase_timings->reverse_wave_produce_join_ns += elapsed_ns(produce_started);
        const auto reduce_started = split_waves ? Clock::now() : Clock::time_point{};
        // One reduction body for both controls. Each parameter retains
        // increasing sample order, including across wave boundaries.
        // Never combine partial sums or omit any signed-zero addition.
        const auto reduce_range = [&](std::size_t begin, std::size_t end) {
            const auto destination = reduced.subspan(begin, end - begin);
            for (std::size_t slot_index = 0u; slot_index < count; ++slot_index)
                accumulate(destination, std::span<const double>(slots[slot_index].gradient)
                                            .subspan(begin, end - begin));
        };
        if (reverse_path == Detail::BatchReversePath::OrderedParameterWaves)
            plan.execute(options.scheduler, reduced.size(), reduce_range);
        else
            reduce_range(0u, reduced.size());
        if (split_waves) {
            phase_timings->reverse_wave_reduce_join_ns += elapsed_ns(reduce_started);
            ++phase_timings->reverse_wave_count;
            phase_timings->reverse_wave_samples += static_cast<std::uint64_t>(count);
        }
        // All reads of the slots and writes to the accumulator have
        // finished before any slot may be overwritten by the next wave.
        first += count;
    }
    return true;
}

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
    const ForwardTraceBatch* traces,
    const ManagedForwardOptions* parallel_reverse = nullptr,
    Detail::BatchReversePath reverse_path = Detail::BatchReversePath::Serial,
    Detail::TrainingPhaseTimings* phase_timings = nullptr) {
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
    bool reverse_completed = false;
    if constexpr (!RetainInputGradients) {
        if (parallel_reverse)
            reverse_completed = reverse_batch_ordered_waves(
                snapshot, inputs, output_cotangents, *traces, *parallel_reverse,
                result.parameter_gradient, reverse_path, phase_timings);
    }
    if (!reverse_completed) {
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

namespace {

/** @brief Fill existing sample-major training trace slices layer by layer.
 *  Uses the same E6 producer as untraced inference. No additional hidden
 *  activation storage or copy of caller inputs is needed.
 */
template<class RunBlocks = Detail::SerialBatchBlocks>
void forward_traced_batch(const NeuralParameterSnapshot& snapshot,
                          const std::vector<std::vector<double>>& inputs,
                          ForwardTraceBatch& traces,
                          Detail::BatchAffinePath path, std::size_t panel_rows,
                          RunBlocks run_blocks = {}) {
    const auto& layers = snapshot.network().layers();
    const std::span<const double> parameters(snapshot.values());
    Detail::ForwardPanelScratch scratch;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& layer = layers[index];
        const auto input_at = [&](std::size_t n) -> std::span<const double> {
            if (index == 0u)
                return inputs[n];
            return traces.activation(traces.sample(n), index - 1u, layer.inputs);
        };
        const auto affine_at = [&](std::size_t n) {
            return traces.affine_destination(traces.sample(n), index, layer.outputs);
        };
        const auto output_at = [&](std::size_t n) {
            return traces.activation(traces.sample(n), index, layer.outputs);
        };
        Detail::forward_batch_layer(
            parameters.subspan(layer.weights_offset, layer.inputs * layer.outputs),
            parameters.subspan(layer.biases_offset, layer.outputs),
            layer.inputs, inputs.size(), input_at, affine_at, output_at,
            select_activation_row(layer.activation),
            path, panel_rows, scratch, layer.activation == NeuralActivation::Identity,
            run_blocks);
    }
}

std::vector<double> parameter_gradient_with_predictions_impl(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents,
    std::optional<Detail::BatchAffinePath> path, std::size_t panel_rows,
    Detail::TrainingPhaseTimings* phase_timings = nullptr,
    std::vector<double>* trace_storage = nullptr,
    const ManagedForwardOptions* parallel = nullptr,
    Detail::BatchReversePath reverse_path = Detail::BatchReversePath::Serial) {
    if (path && *path != Detail::BatchAffinePath::Direct &&
                *path != Detail::BatchAffinePath::PackedPair)
        throw std::invalid_argument("Unknown batch affine path");
    if (path == Detail::BatchAffinePath::PackedPair && panel_rows == 0u)
        throw std::invalid_argument("Zero batch affine panel width");
    if (inputs.empty())
        throw std::invalid_argument("Cannot mean-reduce an empty neural batch");
    using Clock = std::chrono::steady_clock;
    const auto forward_started = phase_timings ? Clock::now() : Clock::time_point{};
    for (const auto& input: inputs)
        validate_input(snapshot.network(), input);
    ForwardTraceBatch traces(snapshot.network(), inputs.size(), trace_storage);
    std::vector<std::vector<double>> predictions;
    predictions.reserve(inputs.size());
    if (parallel) {
        with_managed_forward_blocks(inputs.size(), path, *parallel, [&](auto run_blocks) {
            if (path) {
                forward_traced_batch(snapshot, inputs, traces, *path, panel_rows, run_blocks);
            } else {
                run_blocks(inputs.size(), [&](std::size_t first_row, std::size_t last_row) {
                    for (std::size_t n = first_row; n < last_row; ++n)
                        (void)forward_traced(snapshot, inputs[n], traces, traces.sample(n));
                });
            }
        });
    } else if (path) {
        forward_traced_batch(snapshot, inputs, traces, *path, panel_rows);
    }
    // All workers have joined and admission has ended before the callback.
    if (parallel || path) {
        const auto& layers = snapshot.network().layers();
        for (std::size_t n = 0; n < inputs.size(); ++n) {
            const auto output = traces.activation(traces.sample(n), layers.size() - 1u,
                                                  layers.back().outputs);
            predictions.emplace_back(output.begin(), output.end());
        }
    } else {
        for (std::size_t n = 0; n < inputs.size(); ++n) {
            const auto output = forward_traced(snapshot, inputs[n], traces, traces.sample(n));
            predictions.emplace_back(output.begin(), output.end());
        }
    }
    if (phase_timings)
        phase_timings->traced_forward_packing_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - forward_started).count());

    const auto loss_started = phase_timings ? Clock::now() : Clock::time_point{};
    const auto output_cotangents = cotangents(predictions);
    if (phase_timings)
        phase_timings->loss_cotangent_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - loss_started).count());

    const auto reverse_started = phase_timings ? Clock::now() : Clock::time_point{};
    auto result = differentiate_batch_impl<false>(
        snapshot, inputs, output_cotangents, NeuralGradientReduction::Mean, &traces,
        reverse_path == Detail::BatchReversePath::Serial ? nullptr : parallel,
        reverse_path, phase_timings);
    if (phase_timings)
        phase_timings->reverse_sweep_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - reverse_started).count());
    return std::move(result.parameter_gradient);
}

} // namespace

std::vector<double> parameter_gradient_with_predictions(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents) {
    return parameter_gradient_with_predictions_impl(snapshot, inputs, cotangents,
                                                     std::nullopt, 0u);
}

std::vector<double> Detail::parameter_gradient_with_predictions_with_path(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents,
    BatchAffinePath path, std::size_t panel_rows) {
    return parameter_gradient_with_predictions_impl(snapshot, inputs, cotangents,
                                                     path, panel_rows);
}

std::vector<double> Detail::parameter_gradient_with_parallel_trace(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents,
    const BatchTrainingPath* path,
    ThreadManager& scheduler, std::size_t minimum_block_rows, std::size_t lane_limit,
    ConcurrencyBudget& spawn_budget, std::vector<double>& trace_storage,
    BatchReversePath reverse_path, TrainingPhaseTimings* timings) {
    if (reverse_path != BatchReversePath::Serial &&
        reverse_path != BatchReversePath::OrderedSampleWaves &&
        reverse_path != BatchReversePath::OrderedParameterWaves)
        throw std::invalid_argument("Unknown batch reverse path");
    const ManagedForwardOptions options{scheduler, minimum_block_rows, lane_limit, spawn_budget};
    return parameter_gradient_with_predictions_impl(
        snapshot, inputs, cotangents,
        path ? std::optional<BatchAffinePath>(path->affine) : std::nullopt,
        path ? path->panel_rows : 0u, timings, &trace_storage, &options, reverse_path);
}

std::vector<double> Detail::parameter_gradient_with_predictions_diagnostic(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents,
    const BatchTrainingPath* path,
    TrainingPhaseTimings& timings) {
    if (path)
        return parameter_gradient_with_predictions_impl(
            snapshot, inputs, cotangents, path->affine, path->panel_rows, &timings);
    return parameter_gradient_with_predictions_impl(
        snapshot, inputs, cotangents, std::nullopt, 0u, &timings);
}

std::vector<double> Detail::parameter_gradient_with_reusable_trace(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents,
    const BatchTrainingPath* path,
    TrainingPhaseTimings* timings,
    std::vector<double>& trace_storage) {
    if (path)
        return parameter_gradient_with_predictions_impl(
            snapshot, inputs, cotangents, path->affine, path->panel_rows,
            timings, &trace_storage);
    return parameter_gradient_with_predictions_impl(
        snapshot, inputs, cotangents, std::nullopt, 0u, timings, &trace_storage);
}

} // namespace Ariadne::NeuralCpu
