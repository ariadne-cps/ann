/***************************************************************************
 *            ann/training.hpp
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne ANN.  If not, see <https://www.gnu.org/licenses/>.
 */

/** @file ann/training.hpp
 *  @brief Native-CPU training of frozen-snapshot neural models.
 */
#ifndef ARIADNE_ANN_TRAINING_HPP
#define ARIADNE_ANN_TRAINING_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ann/network.hpp"
#include "ann/inference.hpp"

namespace Ariadne {

namespace NeuralCpu::Detail {
struct TrainingAccess;
struct BatchTrainingPath;
struct ManagedBatchTraining;
struct TrainingPhaseTimings;
}

/** @brief Loss summed over output components and averaged over samples. */
enum class NeuralLossKind {
    MeanSquaredError,            ///< 0.5 * sum_outputs (prediction - target)^2.
    BinaryCrossEntropyWithLogits ///< Independent binary labels, logits output.
};

/** @brief Concrete optimizer update rule, with no implicit schedule. */
enum class NeuralOptimizerKind {
    Sgd,  ///< Coupled L2 decay; optional classical momentum.
    AdamW ///< Decoupled weight decay with bias-corrected Adam moments.
};

/** @brief Optimizer parameters; unused algorithm-specific fields are checked. */
struct NeuralOptimizerOptions {
    NeuralOptimizerKind kind = NeuralOptimizerKind::Sgd;
    double learning_rate = 0.01; ///< Strictly positive, finite.
    double momentum = 0.0;       ///< SGD: in [0,1). AdamW: must be zero.
    double weight_decay = 0.0;   ///< Nonnegative. Coupled in SGD; decoupled in AdamW.
    double beta1 = 0.9;          ///< AdamW first-moment factor in [0,1).
    double beta2 = 0.999;        ///< AdamW second-moment factor in [0,1).
    double epsilon = 1e-8;       ///< AdamW positive denominator offset.
};

/** @brief Immutable-by-convention complete native-CPU training state.
 *
 *  Holds model snapshot, optimizer hyperparameters, loss, trainability policy,
 *  completed optimizer step count, and exact moment buffer values. Import
 *  through NeuralTrainingSession to enforce consistency. This is a value
 *  representation, not a certificate of training provenance.
 */
struct NeuralTrainingCheckpoint {
    NeuralParameterSnapshot snapshot;
    NeuralOptimizerOptions options;
    NeuralLossKind loss;
    std::vector<bool> trainable_layers;
    std::vector<double> first_moment;
    std::vector<double> second_moment;
    std::size_t steps;
};

/** @brief CPU mutable workspace, independent of all imported frozen snapshots.
 *
 *  A supervised batch step processes a nonempty rectangular batch,
 *  computes a sample-mean loss, backpropagates all samples, then performs
 *  one optimizer update. All parameter derivatives (including those
 *  of frozen layers), their batch sums, and input adjoints are checked
 *  for finiteness. Freezing a layer suppresses updates, not these
 *  arithmetic checks. Input adjoints are not returned by training.
 *  If validation or arithmetic fails, parameters, moments and step
 *  count remain unchanged. Non-observable working storage may change
 *  even when a step fails. A session is not safe for concurrent mutation;
 *  const operations do not use or modify the training trace cache.
 *
 *  BinaryCrossEntropyWithLogits requires a final Identity activation.
 *  Labels for this loss must be finite within [0,1].
 */
class NeuralTrainingSession {
  public:
    /** @brief Create a mutable session with an optional per-layer trainability mask.
     *
     *  An empty mask means every layer is trainable. Otherwise there must be
     *  exactly one boolean per layer; at least one must be trainable. Frozen
     *  layers retain their exact binary64 values even with weight decay.
     *  The mask cannot change within a session: to unfreeze layers, construct
     *  a new session from export_snapshot(), resetting optimizer moments.
     */
    NeuralTrainingSession(NeuralParameterSnapshot initial,
                          NeuralOptimizerOptions options,
                          NeuralLossKind loss = NeuralLossKind::MeanSquaredError,
                          std::vector<bool> trainable_layers = {});

    /** @brief Restore an entire checkpoint, including optimizer moments.
     *  Rejects malformed dimensions, nonfinite moments, invalid optimizer
     *  settings, and nonzero moments for frozen parameters. In particular,
     *  this is distinct from constructing a fresh session from a snapshot.
     */
    explicit NeuralTrainingSession(NeuralTrainingCheckpoint checkpoint);

    /** @brief Number of completed optimizer steps, not training examples. */
    std::size_t steps() const noexcept;
    /** @brief Per-layer update mask (true means trainable). */
    const std::vector<bool>& trainable_layers() const noexcept;
    /** @brief Export a new, independent, immutable parameter snapshot. */
    NeuralParameterSnapshot export_snapshot() const;
    /** @brief Export the complete optimizer state for exact resumption. */
    NeuralTrainingCheckpoint export_checkpoint() const;
    /** @brief Calculate sample-mean objective without updating anything. */
    double loss_batch(const std::vector<std::vector<double>>& inputs,
                      const std::vector<std::vector<double>>& targets) const;
    /** @brief Evaluate loss and apply exactly one step; return pre-update loss.
     *  Uses the same bounded native CPU shape/capability dispatch as batch
     *  inference, with the sample-major E5 path as the fallback.
     */
    double train_batch(const std::vector<std::vector<double>>& inputs,
                       const std::vector<std::vector<double>>& targets);

    /** @brief Apply one optimizer step using a caller-computed parameter gradient.
     *
     *  snapshot_sha256 must equal neural_snapshot_sha256 of the current
     *  model (topology and exact parameter bits). The gradient must contain
     *  one finite entry per canonical parameter, including frozen layers.
     *  No loss evaluation, averaging, clipping or other implicit scaling.
     *  The caller is responsible for the objective and gradient provenance.
     *  Uses the same optimizer, decay, trainability mask and atomic commit
     *  as train_batch. The digest identifies model content, not a session
     *  version: identical model contents may accept the same digest again.
     *  @throws std::invalid_argument for a mismatched digest, dimension or
     *  nonfinite gradient; std::overflow_error for failed update arithmetic
     *  or step count overflow. Observable training state is unchanged on failure.
     */
    void apply_gradient(const std::string& snapshot_sha256,
                        const std::vector<double>& parameter_gradient);

    /** @brief Opt-in calibrated loss evaluation, independently selecting inference. */
    double loss_batch_with_context(const std::vector<std::vector<double>>& inputs,
                                   const std::vector<std::vector<double>>& targets,
                                   const NeuralCpuParallelContext& context) const;
    /** @brief Opt-in calibrated training with the same atomic optimizer transaction.
     *  Context is borrowed for this call only and is not checkpoint state.
     */
    double train_batch_with_context(const std::vector<std::vector<double>>& inputs,
                                    const std::vector<std::vector<double>>& targets,
                                    const NeuralCpuParallelContext& context);

  private:
    friend struct NeuralCpu::Detail::TrainingAccess;
    double train_batch_impl(const std::vector<std::vector<double>>& inputs,
                            const std::vector<std::vector<double>>& targets,
                            const NeuralCpu::Detail::BatchTrainingPath* path,
                            NeuralCpu::Detail::TrainingPhaseTimings* phase_timings = nullptr,
                            const NeuralCpu::Detail::ManagedBatchTraining* managed = nullptr);

    // Shared optimizer transaction. Both callers have checked the step
    // counter and the complete canonical gradient before entry.
    void commit_parameter_gradient(const std::vector<double>& parameter_gradient);

    // Cache is not checkpoint state. Copying a session copies only its
    // computational state; moving may transfer the bounded cache.
    struct TraceStorage {
        std::vector<double> values;
        TraceStorage() = default;
        TraceStorage(const TraceStorage&) noexcept : values{} {}
        TraceStorage& operator=(const TraceStorage&) noexcept {
            std::vector<double>().swap(values);
            return *this;
        }
        TraceStorage(TraceStorage&&) noexcept = default;
        TraceStorage& operator=(TraceStorage&&) noexcept = default;
    };

    NeuralParameterSnapshot snapshot_;
    NeuralOptimizerOptions options_;
    NeuralLossKind loss_;
    std::vector<bool> trainable_layers_;
    std::vector<bool> trainable_parameters_;
    std::vector<double> first_moment_;
    std::vector<double> second_moment_;
    std::size_t steps_ = 0;
    TraceStorage trace_storage_;
};

/** @brief Generate reproducible Xavier-uniform finite weights and zero biases.
 *
 *  Uses a fixed SplitMix64 integer generator; binary64 transcendental
 *  rounding may vary slightly across floating-point implementations.
 */
NeuralParameterSnapshot neural_initialize_parameters(NeuralNetwork network,
                                                     std::uint64_t seed);

/** @brief Return a new snapshot with the final dense layer replaced.
 *
 *  Every preceding layer, including its exact binary64 parameter bits,
 *  remains unchanged. The new output head is Xavier-uniform initialized
 *  using the supplied seed with zero biases. Changing the output layer
 *  creates a new model identity; no optimizer state is transferred.
 */
NeuralParameterSnapshot neural_replace_output_head(
    const NeuralParameterSnapshot& source,
    NeuralDenseLayerSpec new_head,
    std::uint64_t seed);

/** @brief Return seeded Fisher-Yates permutation of 0..count-1. */
std::vector<std::size_t> neural_shuffled_indices(std::size_t count,
                                                 std::uint64_t seed);

} // namespace Ariadne
#endif // ARIADNE_ANN_TRAINING_HPP
