/***************************************************************************
 *            src/training.cpp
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

/** @file src/training.cpp
 *  @brief Implement native CPU training and optimizer updates.
 */

#include "ann/training.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "ann/backend.hpp"
#include "ann/serialization.hpp"
#include "training_forward.hpp"
#include "batch_forward.hpp"
#include "threading/concurrency_budget.hpp"
#include "threading/thread_manager.hpp"

namespace Ariadne {
namespace {

double finite(double x) {
    if (!std::isfinite(x))
        throw std::overflow_error("Non-finite neural training arithmetic");
    return x;
}

void validate_optimizer(const NeuralOptimizerOptions& opt) {
    if (!std::isfinite(opt.learning_rate) || opt.learning_rate <= 0.0 || !std::isfinite(opt.weight_decay) || opt.weight_decay < 0.0 || !std::isfinite(opt.momentum) || opt.momentum < 0.0 || opt.momentum >= 1.0 || !std::isfinite(opt.beta1) || opt.beta1 < 0.0 || opt.beta1 >= 1.0 || !std::isfinite(opt.beta2) || opt.beta2 < 0.0 || opt.beta2 >= 1.0 || !std::isfinite(opt.epsilon) || opt.epsilon <= 0.0)
        throw std::invalid_argument("Invalid neural optimizer hyperparameter");
    switch (opt.kind) {
        case NeuralOptimizerKind::Sgd:
            return;
        case NeuralOptimizerKind::AdamW:
            if (opt.momentum != 0.0)
                throw std::invalid_argument("AdamW does not use SGD momentum");
            return;
        default:
            throw std::invalid_argument("Unknown neural optimizer");
    }
}

void validate_loss(const NeuralNetwork& model, NeuralLossKind kind) {
    switch (kind) {
        case NeuralLossKind::MeanSquaredError:
            return;
        case NeuralLossKind::BinaryCrossEntropyWithLogits:
            if (model.layers().back().activation != NeuralActivation::Identity)
                throw std::invalid_argument("BCEWithLogits requires Identity output");
            return;
        default:
            throw std::invalid_argument("Unknown neural loss");
    }
}

double sigmoid(double x) {
    if (x >= 0.0)
        return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

struct LossEvaluation {
    double mean_loss;
    std::vector<std::vector<double>> output_cotangents;
};

void validate_training_batch(const NeuralNetwork& network,
                             NeuralLossKind kind,
                             const std::vector<std::vector<double>>& inputs,
                             const std::vector<std::vector<double>>& targets) {
    if (inputs.empty() || inputs.size() != targets.size())
        throw std::invalid_argument("Neural training batch must be nonempty and matched");
    const std::size_t outputs = network.output_dimension();
    for (const auto& row: targets) {
        if (row.size() != outputs)
            throw std::invalid_argument("Wrong neural training target dimension");
        for (double value: row) {
            if (!std::isfinite(value) ||
                (kind == NeuralLossKind::BinaryCrossEntropyWithLogits &&
                 (value < 0.0 || value > 1.0)))
                throw std::invalid_argument("Invalid neural training target");
        }
    }

}

LossEvaluation evaluate_predictions(
    NeuralLossKind kind,
    const std::vector<std::vector<double>>& predictions,
    const std::vector<std::vector<double>>& targets,
    bool with_gradient) {
    const std::size_t outputs = predictions.front().size();
    std::vector<std::vector<double>> cotangents;
    if (with_gradient)
        cotangents.reserve(predictions.size());
    double total = 0.0;
    for (std::size_t n = 0; n < predictions.size(); ++n) {
        std::vector<double> cotangent;
        if (with_gradient)
            cotangent.reserve(outputs);
        for (std::size_t o = 0; o < outputs; ++o) {
            const double y = predictions[n][o], target = targets[n][o];
            double sample_loss = 0.0;
            double derivative = 0.0;
            // loss_ is validated by the session constructor, so the else
            // branch is exactly BinaryCrossEntropyWithLogits.
            if (kind == NeuralLossKind::MeanSquaredError) {
                const double diff = finite(y - target);
                sample_loss = finite(0.5 * finite(diff * diff));
                derivative = diff;
            } else {
                // Stable softplus(logit) - target*logit, with no cancellation
                // between two large positive terms.
                if (y >= 0.0) {
                    sample_loss = finite(
                        finite((1.0 - target) * y) + std::log1p(std::exp(-y)));
                } else {
                    sample_loss = finite(
                        finite(-target * y) + std::log1p(std::exp(y)));
                }
                derivative = finite(sigmoid(y) - target);
            }
            total = finite(total + sample_loss);
            if (with_gradient)
                cotangent.push_back(derivative);
        }
        if (with_gradient)
            cotangents.push_back(std::move(cotangent));
    }
    const double divisor = static_cast<double>(predictions.size());
    return {finite(total / divisor), std::move(cotangents)};
}

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    state += UINT64_C(0x9e3779b97f4a7c15);
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

double uniform01(std::uint64_t& state) {
    return static_cast<double>(splitmix64(state) >> 11) *
           (1.0 / 9007199254740992.0);
}

} // namespace

NeuralTrainingSession::NeuralTrainingSession(
    NeuralParameterSnapshot initial,
    NeuralOptimizerOptions options,
    NeuralLossKind loss,
    std::vector<bool> trainable_layers)
    : snapshot_(std::move(initial)),
      options_(options), loss_(loss),
      trainable_layers_(std::move(trainable_layers)),
      trainable_parameters_(snapshot_.network().parameter_count(), false),
      first_moment_(snapshot_.network().parameter_count(), 0.0),
      second_moment_(snapshot_.network().parameter_count(), 0.0) {
    validate_optimizer(options_);
    validate_loss(snapshot_.network(), loss_);
    const auto& layers = snapshot_.network().layers();
    if (trainable_layers_.empty())
        trainable_layers_.assign(layers.size(), true);
    if (trainable_layers_.size() != layers.size())
        throw std::invalid_argument("Wrong number of trainable neural layers");
    if (std::none_of(trainable_layers_.begin(), trainable_layers_.end(),
                     [](bool value) { return value; }))
        throw std::invalid_argument("Neural training requires a trainable layer");
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        if (!trainable_layers_[layer])
            continue;
        const std::size_t begin = layers[layer].weights_offset;
        const std::size_t end = layer + 1u < layers.size()
                                  ? layers[layer + 1u].weights_offset
                                  : snapshot_.network().parameter_count();
        for (std::size_t parameter = begin; parameter < end; ++parameter)
            trainable_parameters_[parameter] = true;
    }
}

NeuralTrainingSession::NeuralTrainingSession(NeuralTrainingCheckpoint checkpoint)
    : NeuralTrainingSession(std::move(checkpoint.snapshot),
                            checkpoint.options,
                            checkpoint.loss,
                            std::move(checkpoint.trainable_layers)) {
    const std::size_t count = snapshot_.network().parameter_count();
    if (checkpoint.first_moment.size() != count ||
        checkpoint.second_moment.size() != count)
        throw std::invalid_argument("Wrong neural optimizer state dimension");
    for (std::size_t i = 0; i < count; ++i) {
        const double first = checkpoint.first_moment[i];
        const double second = checkpoint.second_moment[i];
        if (!std::isfinite(first) || !std::isfinite(second) ||
            (options_.kind == NeuralOptimizerKind::AdamW && second < 0.0) ||
            (!trainable_parameters_[i] && (first != 0.0 || second != 0.0)) ||
            (options_.kind == NeuralOptimizerKind::Sgd && second != 0.0) ||
            (checkpoint.steps == 0 && (first != 0.0 || second != 0.0)))
            throw std::invalid_argument("Invalid neural optimizer moment state");
    }
    first_moment_ = std::move(checkpoint.first_moment);
    second_moment_ = std::move(checkpoint.second_moment);
    steps_ = checkpoint.steps;
}

std::size_t NeuralTrainingSession::steps() const noexcept { return steps_; }

const std::vector<bool>& NeuralTrainingSession::trainable_layers() const noexcept {
    return trainable_layers_;
}

NeuralParameterSnapshot NeuralTrainingSession::export_snapshot() const {
    return snapshot_;
}

NeuralTrainingCheckpoint NeuralTrainingSession::export_checkpoint() const {
    return {snapshot_, options_, loss_, trainable_layers_,
            first_moment_, second_moment_, steps_};
}

double NeuralTrainingSession::loss_batch(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets) const {
    NeuralExecutionSession execution(snapshot_);
    validate_training_batch(execution.snapshot().network(), loss_, inputs, targets);
    return evaluate_predictions(loss_, execution.infer_batch(inputs), targets, false).mean_loss;
}

double NeuralTrainingSession::train_batch(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets) {
    const auto panel = NeuralCpu::Detail::candidate_packed_panel_rows(
        snapshot_.network(), inputs.size());
    if (panel == 0u)
        return train_batch_impl(inputs, targets, nullptr);
    const NeuralCpu::Detail::BatchTrainingPath selection{
        NeuralCpu::Detail::BatchAffinePath::PackedPair, panel};
    return train_batch_impl(inputs, targets, &selection);
}

double NeuralTrainingSession::loss_batch_with_context(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    const NeuralCpuParallelContext& context) const {
    const auto& calibration = NeuralCpu::Detail::reference_dispatch_calibration(context.profile);
    const NeuralCpu::Detail::ManagedBatchTraining managed{
        context.scheduler, 1u, context.lane_limit, context.spawn_budget};
    const auto panel = NeuralCpu::Detail::candidate_packed_panel_rows(snapshot_.network(), inputs.size());
    const NeuralCpu::Detail::BatchTrainingPath path{NeuralCpu::Detail::BatchAffinePath::PackedPair, panel};
    return NeuralCpu::Detail::TrainingAccess::loss_batch_calibrated(
        *this, inputs, targets, panel ? &path : nullptr, managed, calibration);
}

double NeuralTrainingSession::train_batch_with_context(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    const NeuralCpuParallelContext& context) {
    const auto& calibration = NeuralCpu::Detail::reference_dispatch_calibration(context.profile);
    const NeuralCpu::Detail::ManagedBatchTraining managed{
        context.scheduler, 1u, context.lane_limit, context.spawn_budget};
    const auto panel = NeuralCpu::Detail::candidate_packed_panel_rows(snapshot_.network(), inputs.size());
    const NeuralCpu::Detail::BatchTrainingPath path{NeuralCpu::Detail::BatchAffinePath::PackedPair, panel};
    return NeuralCpu::Detail::TrainingAccess::train_batch_calibrated(
        *this, inputs, targets, panel ? &path : nullptr, managed, calibration);
}

const NeuralCpu::Detail::ManagedDispatchCalibration&
NeuralCpu::Detail::reference_dispatch_calibration(NeuralCpuParallelProfile profile) {
    switch (profile) {
        case NeuralCpuParallelProfile::M3Reference: return m3_screen_calibration;
        case NeuralCpuParallelProfile::XeonReference: return xeon_screen_calibration;
        default: throw std::invalid_argument("Unknown neural CPU parallel profile");
    }
}

double NeuralCpu::Detail::TrainingAccess::train_batch_sample_major(
    NeuralTrainingSession& session,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets) {
    return session.train_batch_impl(inputs, targets, nullptr);
}

double NeuralCpu::Detail::TrainingAccess::loss_batch_sample_major(
    const NeuralTrainingSession& session,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets) {
    validate_training_batch(session.snapshot_.network(), session.loss_, inputs, targets);
    const auto predictions = NeuralCpu::Detail::infer_batch_sample_major(
        session.snapshot_, inputs);
    return evaluate_predictions(session.loss_, predictions, targets, false).mean_loss;
}

double NeuralCpu::Detail::TrainingAccess::train_batch_candidate(
    NeuralTrainingSession& session,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets) {
    return session.train_batch(inputs, targets);
}

double NeuralCpu::Detail::TrainingAccess::train_batch(
    NeuralTrainingSession& session,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    BatchAffinePath path, std::size_t panel_rows) {
    const BatchTrainingPath selection{path, panel_rows};
    return session.train_batch_impl(inputs, targets, &selection);
}

double NeuralCpu::Detail::TrainingAccess::train_batch_managed(
    NeuralTrainingSession& session,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    const BatchTrainingPath* path, const ManagedBatchTraining& managed,
    TrainingPhaseTimings* timings) {
    return session.train_batch_impl(inputs, targets, path, timings, &managed);
}

double NeuralCpu::Detail::TrainingAccess::loss_batch_managed(
    const NeuralTrainingSession& session,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    const BatchTrainingPath* path, const ManagedBatchTraining& managed) {
    validate_training_batch(session.snapshot_.network(), session.loss_, inputs, targets);
    const auto predictions = path
        ? infer_batch_parallel_with_path(session.snapshot_, inputs, path->affine,
              path->panel_rows, managed.scheduler, managed.minimum_block_rows,
              managed.lane_limit, managed.spawn_budget)
        : infer_batch_parallel_sample_major(session.snapshot_, inputs,
              managed.scheduler, managed.minimum_block_rows,
              managed.lane_limit, managed.spawn_budget);
    return evaluate_predictions(session.loss_, predictions, targets, false).mean_loss;
}

NeuralCpu::Detail::ManagedDispatchChoice NeuralCpu::Detail::select_managed_dispatch(
    const ManagedDispatchCalibration& calibration, bool training,
    const NeuralNetwork& network, std::size_t samples,
    const ManagedBatchTraining& managed) {
    if (managed.lane_limit == 0u || managed.minimum_block_rows == 0u)
        throw std::invalid_argument("Neural parallel block and lane limits must be positive");
    const auto available_lanes = 1u + std::min<std::size_t>({
        managed.lane_limit - 1u, managed.scheduler.concurrency(), managed.spawn_budget.available()});
    return select_managed_dispatch(calibration, training, samples,
                                   network.parameter_count(), available_lanes);
}

std::vector<std::vector<double>> NeuralCpu::Detail::infer_batch_calibrated(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchTrainingPath* path, const ManagedBatchTraining& managed,
    const ManagedDispatchCalibration& calibration, ManagedDispatchChoice* selected_choice) {
    const auto choice = select_managed_dispatch(calibration, false, snapshot.network(),
                                               inputs.size(), managed);
    if (selected_choice)
        *selected_choice = choice;
    if (choice.lanes == 1u) {
        if (path)
            return infer_batch_with_path(snapshot, inputs, path->affine, path->panel_rows);
        return infer_batch_sample_major(snapshot, inputs);
    }
    if (path)
        return infer_batch_parallel_with_path(snapshot, inputs, path->affine,
            path->panel_rows, managed.scheduler, managed.minimum_block_rows,
            choice.lanes, managed.spawn_budget);
    return infer_batch_parallel_sample_major(snapshot, inputs, managed.scheduler,
        managed.minimum_block_rows, choice.lanes, managed.spawn_budget);
}

double NeuralCpu::Detail::TrainingAccess::train_batch_calibrated(
    NeuralTrainingSession& session,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    const BatchTrainingPath* path, const ManagedBatchTraining& managed,
    const ManagedDispatchCalibration& calibration,
    TrainingPhaseTimings* timings, ManagedDispatchChoice* selected_choice) {
    const auto choice = select_managed_dispatch(calibration, true,
        session.snapshot_.network(), inputs.size(), managed);
    if (selected_choice)
        *selected_choice = choice;
    if (choice.lanes == 1u)
        return session.train_batch_impl(inputs, targets, path, timings);
    const ManagedBatchTraining selected{managed.scheduler, managed.minimum_block_rows,
        choice.lanes, managed.spawn_budget, choice.reverse_path};
    return session.train_batch_impl(inputs, targets, path, timings, &selected);
}

double NeuralCpu::Detail::TrainingAccess::loss_batch_calibrated(
    const NeuralTrainingSession& session,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    const BatchTrainingPath* path, const ManagedBatchTraining& managed,
    const ManagedDispatchCalibration& calibration, ManagedDispatchChoice* selected_choice) {
    validate_training_batch(session.snapshot_.network(), session.loss_, inputs, targets);
    const auto predictions = infer_batch_calibrated(session.snapshot_, inputs, path,
                                                   managed, calibration, selected_choice);
    return evaluate_predictions(session.loss_, predictions, targets, false).mean_loss;
}

double NeuralCpu::Detail::TrainingAccess::train_batch_diagnostic(
    NeuralTrainingSession& session,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    bool candidate, TrainingPhaseTimings& timings) {
    if (!candidate)
        return session.train_batch_impl(inputs, targets, nullptr, &timings);
    const auto panel = candidate_packed_panel_rows(session.snapshot_.network(), inputs.size());
    if (panel == 0u)
        return session.train_batch_impl(inputs, targets, nullptr, &timings);
    const BatchTrainingPath selection{BatchAffinePath::PackedPair, panel};
    return session.train_batch_impl(inputs, targets, &selection, &timings);
}

void NeuralTrainingSession::apply_gradient(
    const std::string& snapshot_sha256,
    const std::vector<double>& parameter_gradient) {
    if (steps_ == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Neural optimizer step count overflow");
    if (parameter_gradient.size() != snapshot_.network().parameter_count())
        throw std::invalid_argument("Wrong external neural gradient dimension");
    if (!std::all_of(parameter_gradient.begin(), parameter_gradient.end(),
                     [](double value) { return std::isfinite(value); }))
        throw std::invalid_argument("Non-finite external neural gradient");
    if (snapshot_sha256 != neural_snapshot_sha256(snapshot_))
        throw std::invalid_argument("External neural gradient snapshot mismatch");
    commit_parameter_gradient(parameter_gradient);
}

double NeuralTrainingSession::train_batch_impl(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    const NeuralCpu::Detail::BatchTrainingPath* path,
    NeuralCpu::Detail::TrainingPhaseTimings* phase_timings,
    const NeuralCpu::Detail::ManagedBatchTraining* managed) {
    if (steps_ == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Neural optimizer step count overflow");
    NeuralExecutionSession execution(snapshot_);
    validate_training_batch(execution.snapshot().network(), loss_, inputs, targets);
    double mean_loss = 0.0;
    const NeuralCpu::BatchCotangentFunction cotangents = [&](const auto& predictions) {
        auto evaluated = evaluate_predictions(loss_, predictions, targets, true);
        mean_loss = evaluated.mean_loss;
        return std::move(evaluated.output_cotangents);
    };
    // Select only the gradient producer. Loss evaluation, validation,
    // optimizer arithmetic and publication use the same transaction.
    auto parameter_gradient = managed
        ? NeuralCpu::Detail::parameter_gradient_with_parallel_trace(
              execution.snapshot(), inputs, cotangents, path, managed->scheduler,
              managed->minimum_block_rows, managed->lane_limit, managed->spawn_budget,
              trace_storage_.values, managed->reverse_path, phase_timings)
        : NeuralCpu::Detail::parameter_gradient_with_reusable_trace(
              execution.snapshot(), inputs, cotangents, path, phase_timings, trace_storage_.values);
    using Clock = std::chrono::steady_clock;
    const auto optimizer_started = phase_timings ? Clock::now() : Clock::time_point{};
    commit_parameter_gradient(parameter_gradient);
    if (phase_timings)
        phase_timings->optimizer_update_commit_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - optimizer_started).count());
    return mean_loss;
}

void NeuralTrainingSession::commit_parameter_gradient(
    const std::vector<double>& parameter_gradient) {
    auto updated = snapshot_.export_values();
    auto first = first_moment_;
    auto second = second_moment_;
    const std::size_t next_step = steps_ + 1;

    if (options_.kind == NeuralOptimizerKind::Sgd) {
        for (std::size_t i = 0; i < updated.size(); ++i) {
            if (!trainable_parameters_[i])
                continue;
            const double regularized = finite(
                parameter_gradient[i] +
                finite(options_.weight_decay * updated[i]));
            first[i] = finite(
                options_.momentum * first[i] + regularized);
            updated[i] = finite(
                updated[i] - finite(options_.learning_rate * first[i]));
        }
    } else {
        const double correction1 = 1.0 - std::pow(
                                             options_.beta1, static_cast<double>(next_step));
        const double correction2 = 1.0 - std::pow(
                                             options_.beta2, static_cast<double>(next_step));
        const double decay_factor = finite(
            1.0 - finite(options_.learning_rate * options_.weight_decay));
        for (std::size_t i = 0; i < updated.size(); ++i) {
            if (!trainable_parameters_[i])
                continue;
            const double g = parameter_gradient[i];
            first[i] = finite(options_.beta1 * first[i] +
                              (1.0 - options_.beta1) * g);
            second[i] = finite(options_.beta2 * second[i] +
                               (1.0 - options_.beta2) * finite(g * g));
            const double mhat = finite(first[i] / correction1);
            const double vhat = finite(second[i] / correction2);
            const double increment = finite(options_.learning_rate *
                                            (mhat / (std::sqrt(vhat) +
                                                     options_.epsilon)));
            updated[i] = finite(finite(updated[i] * decay_factor) - increment);
        }
    }

    // Validate the complete new snapshot before committing any mutable state.
    NeuralParameterSnapshot next(snapshot_.network(), std::move(updated));
    snapshot_ = std::move(next);
    first_moment_.swap(first);
    second_moment_.swap(second);
    steps_ = next_step;
}

NeuralParameterSnapshot neural_initialize_parameters(
    NeuralNetwork network, std::uint64_t seed) {
    std::vector<double> values(network.parameter_count(), 0.0);
    for (const auto& layer: network.layers()) {
        const double denom =
            static_cast<double>(layer.inputs) + static_cast<double>(layer.outputs);
        const double bound = std::sqrt(6.0 / denom);
        for (std::size_t o = 0; o < layer.outputs; ++o) {
            for (std::size_t i = 0; i < layer.inputs; ++i) {
                values[layer.weights_offset + o * layer.inputs + i] =
                    (2.0 * uniform01(seed) - 1.0) * bound;
            }
        }
    }
    return NeuralParameterSnapshot(std::move(network), std::move(values));
}

NeuralParameterSnapshot neural_replace_output_head(
    const NeuralParameterSnapshot& source,
    NeuralDenseLayerSpec new_head,
    std::uint64_t seed) {
    const auto& old_layers = source.network().layers();
    std::vector<NeuralDenseLayerSpec> specs;
    specs.reserve(old_layers.size());
    for (std::size_t i = 0; i + 1u < old_layers.size(); ++i)
        specs.push_back({old_layers[i].outputs, old_layers[i].activation});
    specs.push_back(new_head);
    NeuralNetwork network(source.network().input_dimension(), std::move(specs));
    const std::size_t prefix_size = old_layers.back().weights_offset;
    std::vector<double> values(
        source.values().begin(), source.values().begin() +
                                     static_cast<std::vector<double>::difference_type>(prefix_size));
    NeuralNetwork head_network(old_layers.back().inputs, {new_head});
    auto head_values = neural_initialize_parameters(std::move(head_network), seed)
                           .export_values();
    values.insert(values.end(), head_values.begin(), head_values.end());
    return NeuralParameterSnapshot(std::move(network), std::move(values));
}

std::vector<std::size_t> neural_shuffled_indices(
    std::size_t count, std::uint64_t seed) {
    std::vector<std::size_t> indices(count);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    for (std::size_t i = count; i > 1; --i) {
        // Unbiased rejection sampling: draw from [0, 2^64) without modulo bias.
        const std::uint64_t bound = static_cast<std::uint64_t>(i);
        const std::uint64_t threshold =
            (std::uint64_t{0} - bound) % bound;
        std::uint64_t draw;
        do {
            draw = splitmix64(seed);
        } while (draw < threshold);
        const std::size_t j = static_cast<std::size_t>(draw % bound);
        std::swap(indices[i - 1], indices[j]);
    }
    return indices;
}

} // namespace Ariadne
