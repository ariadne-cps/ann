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

/** @brief A provisional, explicitly selected work-size calibration.
 *  These are data from reference hosts, not CPU/ISA identification.
 *  A caller must not infer the calibration solely from architecture
 *  or scheduler worker count. Only explicit reference context selects it.
 */
struct ManagedDispatchThreshold {
    std::size_t minimum_samples;
    std::size_t minimum_parameters;
    std::size_t lanes;
};

struct ManagedDispatchCalibration {
    ManagedDispatchThreshold inference_small;
    ManagedDispatchThreshold inference_large;
    ManagedDispatchThreshold training;
};

/** @brief Reference-host calibrations, not automatic defaults.
 *  Thresholds are deliberately rounded, conservative and depend on
 *  work dimensions, never on a named network or optimizer.
 */
inline constexpr ManagedDispatchCalibration m3_screen_calibration{
    {64u, 100000u, 4u}, {64u, 100000u, 4u}, {64u, 100000u, 4u}};
// E8f3a: the sustained B256 retest does not support the original
// eight-lane training tier. Keep explicit wave modes for experiments.
// Exclude the unstable small inference crossover from this calibration.
inline constexpr ManagedDispatchCalibration xeon_screen_calibration{
    {64u, 30000u, 4u}, {64u, 100000u, 8u}, {256u, 100000u, 1u}};

/** @brief Resolve only an explicitly named public reference profile. */
const ManagedDispatchCalibration& reference_dispatch_calibration(NeuralCpuParallelProfile profile);

struct ManagedDispatchChoice {
    std::size_t lanes = 1u;
    BatchReversePath reverse_path = BatchReversePath::Serial;
};

/** @brief Pure, allocation-free candidate selection for later integration.
 *  available_lanes includes the caller and is only an admission ceiling,
 *  not a reservation. The actual operation must still acquire shared
 *  permits using the existing plan. Use a smaller calibrated inference
 *  tier if possible; otherwise retain serial. Training has one
 *  conservative tier and must not silently use an unmeasured partial
 *  budget merely because it is available at selection time.
 *  @note The existing plan may still admit fewer lanes at execution.
 *  No arithmetic, dependency, scheduler or production API changes.
 */
inline ManagedDispatchChoice select_managed_dispatch(
    const ManagedDispatchCalibration& calibration, bool training,
    std::size_t samples, std::size_t parameters, std::size_t available_lanes) noexcept {
    const auto eligible = [&](const ManagedDispatchThreshold& threshold) {
        return threshold.lanes > 1u && threshold.lanes <= available_lanes &&
            threshold.lanes <= samples && samples >= threshold.minimum_samples &&
            parameters >= threshold.minimum_parameters;
    };
    if (training) {
        if (eligible(calibration.training))
            return {calibration.training.lanes, BatchReversePath::OrderedParameterWaves};
    } else {
        if (eligible(calibration.inference_large))
            return {calibration.inference_large.lanes, BatchReversePath::Serial};
        if (eligible(calibration.inference_small))
            return {calibration.inference_small.lanes, BatchReversePath::Serial};
    }
    return {};
}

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

/** @brief Select with the current scheduler and shared permit ceiling.
 *  This is a snapshot, not an admission reservation.
 */
ManagedDispatchChoice select_managed_dispatch(
    const ManagedDispatchCalibration& calibration, bool training,
    const NeuralNetwork& network, std::size_t samples,
    const ManagedBatchTraining& managed);

/** @brief Explicit calibrated inference with the original serial fallback. */
std::vector<std::vector<double>> infer_batch_calibrated(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const BatchTrainingPath* path, const ManagedBatchTraining& managed,
    const ManagedDispatchCalibration& calibration,
    ManagedDispatchChoice* selected_choice = nullptr);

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
    /** @brief Explicit calibrated access, with no retained policy or public dispatch. */
    static double train_batch_calibrated(NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets,
                              const BatchTrainingPath* path,
                              const ManagedBatchTraining& managed,
                              const ManagedDispatchCalibration& calibration,
                              TrainingPhaseTimings* timings = nullptr,
                              ManagedDispatchChoice* selected_choice = nullptr);
    static double loss_batch_calibrated(const NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets,
                              const BatchTrainingPath* path,
                              const ManagedBatchTraining& managed,
                              const ManagedDispatchCalibration& calibration,
                              ManagedDispatchChoice* selected_choice = nullptr);
    static double train_batch_diagnostic(NeuralTrainingSession& session,
                              const std::vector<std::vector<double>>& inputs,
                              const std::vector<std::vector<double>>& targets,
                              bool candidate, TrainingPhaseTimings& timings);
};

} // namespace Detail

} // namespace Ariadne::NeuralCpu
#endif // ARIADNE_ANN_TRAINING_FORWARD_HPP
