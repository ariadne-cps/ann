/***************************************************************************
 *            src/training_forward.hpp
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

/** @file src/training_forward.hpp
 *  @brief Private native CPU forward/reverse coordination for training.
 */
#ifndef ARIADNE_ANN_TRAINING_FORWARD_HPP
#define ARIADNE_ANN_TRAINING_FORWARD_HPP

#include <cstdint>
#include <functional>
#include <vector>

#include "ann/network.hpp"
#include "ann/training.hpp"

namespace Ariadne {
class ThreadManager;
class ConcurrencyBudget;
}

namespace Ariadne::NeuralCpu {

using BatchCotangentFunction = std::function<std::vector<std::vector<double>>(
    const std::vector<std::vector<double>>&)>;

/** @brief Evaluate each input once and return the mean parameter gradient.
 *  The callback receives predictions in input order and returns unscaled
 *  output cotangents. Traces are private to the operation, refer only to
 *  the supplied immutable snapshot, and never escape to the caller.
 *  All parameter derivatives and input adjoints are computed and checked,
 *  but no per-sample input gradients are retained or returned. The mean
 *  uses the original checked sum followed by division by the batch size.
 *  Callback exceptions and invalid inputs/cotangents abort the operation.
 */
std::vector<double> parameter_gradient_with_predictions(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents);

namespace Detail {

enum class BatchAffinePath;

/** @brief Experimental layer-major trace producer with unchanged reverse sweep.
 *  Direct and PackedPair select the shared layer-batch arithmetic, not
 *  the public sample-major baseline. No trace crosses the interface.
 */
std::vector<double> parameter_gradient_with_predictions_with_path(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents,
    BatchAffinePath path, std::size_t panel_rows);

/** @brief Operation-local explicit experimental selection. */
struct BatchTrainingPath {
    BatchAffinePath affine;
    std::size_t panel_rows;
};

/** @brief Optional diagnostic phase totals for one or more training steps.
 *  Durations are accumulated in nanoseconds only when explicitly requested
 *  by the maintainer benchmark; ordinary production execution has no clocks.
 */
struct TrainingPhaseTimings {
    std::uint64_t traced_forward_packing_ns = 0u;
    std::uint64_t loss_cotangent_ns = 0u;
    std::uint64_t reverse_sweep_ns = 0u;
    std::uint64_t optimizer_update_commit_ns = 0u;
    // Optional nested reverse diagnostics; these are subsets of
    // reverse_sweep_ns, not additional disjoint top-level phases.
    bool split_reverse_waves = false;
    std::uint64_t reverse_wave_setup_ns = 0u;
    std::uint64_t reverse_wave_produce_join_ns = 0u;
    std::uint64_t reverse_wave_reduce_join_ns = 0u;
    std::uint64_t reverse_wave_count = 0u;
    std::uint64_t reverse_wave_samples = 0u;
    std::uint64_t reverse_wave_batches = 0u;
};

/** @brief Internal training-gradient entry point with optional phase timing. */
std::vector<double> parameter_gradient_with_predictions_diagnostic(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents,
    const BatchTrainingPath* path,
    TrainingPhaseTimings& timings);

/** @brief Training-only entry point with exclusive session-owned trace storage.
 *  The storage is scratch, not a result or checkpoint; all active slots
 *  are overwritten before use. The common implementation handles both
 *  traversal paths and optional phase timing.
 */
std::vector<double> parameter_gradient_with_reusable_trace(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents,
    const BatchTrainingPath* path,
    TrainingPhaseTimings* timings,
    std::vector<double>& trace_storage);

/** @brief Explicit experimental reverse traversal, never automatic dispatch. */
enum class BatchReversePath { Serial, OrderedSampleWaves, OrderedParameterWaves };

/** @brief Borrowed synchronous managed execution configuration.
 *  No scheduler, budget or path is retained in a training session.
 *  The caller keeps scheduler configuration stable and shares permits
 *  with other admitted operations. The lane count includes the caller.
 */
struct ManagedBatchTraining {
    ThreadManager& scheduler;
    std::size_t minimum_block_rows;
    std::size_t lane_limit;
    ConcurrencyBudget& spawn_budget;
    BatchReversePath reverse_path = BatchReversePath::Serial;
};

/** @brief Private managed forward-trace candidate with ordered mean reduction.
 *  A null path selects sample-major trace production; otherwise use the
 *  shared direct/packed layer traversal. The caller supplies exclusive
 *  reusable scratch (subject to the existing retention cap), stable
 *  scheduler configuration and a shared spawn budget. All workers join
 *  and release permits before predictions are copied, the callback runs
 *  on the caller, or the reverse sweep begins. The optional E8c candidate
 *  acquires its own admission after the callback, produces independent
 *  sample gradients in bounded waves and reduces them in sample order.
 *  OrderedSampleWaves reduces on the caller; OrderedParameterWaves
 *  partitions disjoint parameter ranges using the same admitted lanes.
 *  The default retains the E8b3 serial reverse control. All use the same
 *  checked products, adjoints, sum-then-divide and positive-zero start.
 *  Scratch may contain partial values on failure, never usable evidence.
 *  No production training dispatch or optimizer state is changed.
 */
std::vector<double> parameter_gradient_with_parallel_trace(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchCotangentFunction& cotangents,
    const BatchTrainingPath* path,
    ThreadManager& scheduler, std::size_t minimum_block_rows, std::size_t lane_limit,
    ConcurrencyBudget& spawn_budget, std::vector<double>& trace_storage,
    BatchReversePath reverse_path = BatchReversePath::Serial,
    TrainingPhaseTimings* timings = nullptr);

/** @brief Private test/benchmark access; not installed as a public selector. */
struct TrainingAccess {
    static std::size_t retained_trace_capacity(const NeuralTrainingSession& session) noexcept {
        return session.trace_storage_.values.capacity();
    }
    static const double* retained_trace_address(const NeuralTrainingSession& session) noexcept {
        return session.trace_storage_.values.data();
    }
    static double train_batch_sample_major(NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets);
    static double loss_batch_sample_major(const NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets);
    static double train_batch_candidate(NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets);
    static double train_batch(NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets,
                              BatchAffinePath path, std::size_t panel_rows);
    /** @brief Explicit E8 candidate using the actual loss and optimizer transaction. */
    static double train_batch_managed(NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets,
                              const BatchTrainingPath* path,
                              const ManagedBatchTraining& managed,
                              TrainingPhaseTimings* timings = nullptr);
    /** @brief Read-only matched loss using managed inference, not trace storage. */
    static double loss_batch_managed(const NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets,
                              const BatchTrainingPath* path,
                              const ManagedBatchTraining& managed);
    static double train_batch_diagnostic(NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets,
                              bool candidate, TrainingPhaseTimings& timings);
};

} // namespace Detail

} // namespace Ariadne::NeuralCpu
#endif // ARIADNE_ANN_TRAINING_FORWARD_HPP
