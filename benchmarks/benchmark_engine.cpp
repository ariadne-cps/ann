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
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <optional>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif
#include <random>
#include <utility>
#include <stdexcept>
#include <string>
#include <vector>

#include "ariadne-ann.hpp"
#include "batch_forward.hpp"
#include "training_forward.hpp"
#include "ann/sha256.hpp"
#include "ariadne-benchmarking.hpp"
#include "threading/thread_manager.hpp"
#include "threading/concurrency_budget.hpp"
#include "threading/threading_command_line_interface.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;
namespace Batch = Ariadne::NeuralCpu::Detail;

// Process-wide high-water mark, not per-operation allocation accounting.
void report_peak_memory() {
#if defined(__unix__) || defined(__APPLE__)
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#if defined(__APPLE__)
        const auto bytes = static_cast<std::uint64_t>(usage.ru_maxrss);
#else
        const auto bytes = static_cast<std::uint64_t>(usage.ru_maxrss) * 1024u;
#endif
        std::cerr << "process_peak_rss_bytes," << bytes << '\n';
        return;
    }
#endif
    std::cerr << "process_peak_rss_bytes,unavailable\n";
}

// Linux process snapshots are deliberately outside the measured operation.
// The scheduler migration counter concerns the main thread, not all threads.
void report_process_environment(const char* stage) {
#if defined(__linux__)
    const auto field = [](const char* path, const std::string& key) {
        std::ifstream input(path);
        std::string line;
        while (std::getline(input, line)) {
            const auto colon = line.find(':');
            if (colon == std::string::npos)
                continue;
            const auto last = line.find_last_not_of(" \t", colon == 0u ? 0u : colon - 1u);
            if (last == std::string::npos || line.substr(0u, last + 1u) != key)
                continue;
            const auto first = line.find_first_not_of(" \t", colon + 1u);
            if (first != std::string::npos)
                return line.substr(first);
        }
        return std::string("unavailable");
    };
    std::cerr << "process_affinity_" << stage << ','
              << field("/proc/self/status", "Cpus_allowed_list") << '\n'
              << "main_thread_migrations_" << stage << ','
              << field("/proc/self/sched", "se.nr_migrations") << '\n';
#else
    std::cerr << "process_affinity_" << stage << ",unavailable\n"
              << "main_thread_migrations_" << stage << ",unavailable\n";
#endif
}

struct Shape {
    const char* name;
    std::size_t inputs;
    std::vector<std::size_t> hidden;
    std::size_t outputs;
    bool focused_only = false;
};

struct Options {
    unsigned batch = 0u;
    unsigned samples = 5u;
    unsigned epochs = 0u;
    unsigned dataset_size = 1024u;
    double target_loss = 0.0;
    std::uint64_t seed = 42u;
    std::string shape;
    std::string operation;
    std::string forward_path;
    unsigned panel_rows = 16u;
    std::string managed_reverse;
    unsigned lane_limit = 1u;
    unsigned block_rows = 1u;
    bool phase_diagnostics = false;
    bool reverse_wave_diagnostics = false;
    bool raw_samples = false;
    bool result_digest = false;
    NeuralActivation hidden_activation = NeuralActivation::Tanh;
};

// Canonical binary64 bit fingerprints, computed outside Runner timings.
// Lengths delimit rows and tensors; do not normalize signed zero.
class ResultDigest {
  public:
    void integer(std::uint64_t value) { hash_.update_u64(value); }
    void scalar(double value) { integer(std::bit_cast<std::uint64_t>(value)); }
    void vector(const std::vector<double>& values) {
        integer(static_cast<std::uint64_t>(values.size()));
        for (double value: values)
            scalar(value);
    }
    void rows(const std::vector<std::vector<double>>& values) {
        integer(static_cast<std::uint64_t>(values.size()));
        for (const auto& row: values)
            vector(row);
    }
    void checkpoint(const NeuralTrainingCheckpoint& state) {
        integer(static_cast<std::uint64_t>(state.steps));
        vector(state.snapshot.values());
        vector(state.first_moment);
        vector(state.second_moment);
    }
    std::string finish() { return hash_.hex_digest(); }

  private:
    Ariadne::Detail::Sha256 hash_;
};

// One record per complete benchmark trial, not one record per batch.
struct PhaseSample {
    Batch::TrainingPhaseTimings training{};
    std::uint64_t validation_ns = 0u;
    std::size_t training_calls = 0u;
};

void run(const Shape& shape, std::size_t batch, const Bench::Runner& runner,
         const Options& selection) {
    std::vector<NeuralDenseLayerSpec> layers;
    for (const auto width: shape.hidden)
        layers.push_back({width, selection.hidden_activation});
    layers.push_back({shape.outputs, NeuralActivation::Identity});
    const auto initial = neural_initialize_parameters(
        NeuralNetwork(shape.inputs, layers), selection.seed);
    if (selection.forward_path == "candidate") {
        const auto panel = Batch::candidate_packed_panel_rows(initial.network(), batch);
        std::cerr << "candidate_panel_rows," << panel << '\n'
                  << "candidate_simd_available,"
                  << (NeuralCpu::DenseKernel::neon_available ||
                      NeuralCpu::DenseKernel::avx_fma_available() ? "1" : "0") << '\n';
    }
    std::vector<std::vector<double>> inputs(batch, std::vector<double>(shape.inputs));
    std::vector<std::vector<double>> targets(batch, std::vector<double>(shape.outputs));
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t i = 0; i < shape.inputs; ++i)
            inputs[n][i] = std::sin(0.13 * static_cast<double>((n + 1u) * (i + 2u)) + 0.01 * static_cast<double>(selection.seed % 101u));
        for (std::size_t o = 0; o < shape.outputs; ++o)
            targets[n][o] = std::tanh(inputs[n][o % shape.inputs] +
                                      0.3 * inputs[n][(o + 1u) % shape.inputs]);
    }
    if (selection.result_digest) {
        ResultDigest workload;
        workload.integer(selection.seed);
        workload.integer(static_cast<std::uint64_t>(shape.inputs));
        workload.integer(static_cast<std::uint64_t>(layers.size()));
        for (const auto& layer: layers) {
            workload.integer(static_cast<std::uint64_t>(layer.outputs));
            workload.integer(static_cast<std::uint64_t>(layer.activation));
        }
        workload.vector(initial.values());
        workload.rows(inputs);
        workload.rows(targets);
        std::cerr << "hidden_activation," << neural_activation_name(selection.hidden_activation) << '\n'
                  << "workload_sha256," << workload.finish() << '\n';
    }
    const auto emit_result = [&](const char* operation, auto append) {
        if (selection.result_digest && selection.operation == operation) {
            ResultDigest digest;
            append(digest);
            std::cerr << "result_sha256," << operation << ',' << digest.finish() << '\n';
        }
    };
    // Explicit managed measurements borrow the existing scheduler. The
    // Runner itself still has one caller: it never adds another worker pool.
    const bool managed = !selection.managed_reverse.empty();
    auto& scheduler = ThreadManager::instance();
    const auto worker_limit = std::min<std::size_t>(
        selection.lane_limit - 1u, scheduler.concurrency());
    // Threading requires positive budget capacity even for a serial
    // run. Hold the sole permit when the effective spawn limit is zero.
    // Its lifetime spans all trials, including the permit-restoration
    // check; it is released before the budget is destroyed.
    ConcurrencyBudget spawn_budget(std::max<std::size_t>(1u, worker_limit));
    std::optional<ConcurrencyBudget::Permit> serial_reservation;
    if (worker_limit == 0u) {
        serial_reservation = spawn_budget.try_acquire();
        if (!serial_reservation)
            throw std::logic_error("Cannot reserve the serial benchmark permit");
    }
    const auto reverse_path = selection.managed_reverse == "sample-waves"
        ? Batch::BatchReversePath::OrderedSampleWaves
        : selection.managed_reverse == "parameter-waves"
            ? Batch::BatchReversePath::OrderedParameterWaves
            : Batch::BatchReversePath::Serial;
    const Batch::ManagedBatchTraining managed_options{
        scheduler, selection.block_rows, selection.lane_limit, spawn_budget, reverse_path};
    const Batch::ManagedDispatchCalibration* calibration =
        selection.managed_reverse == "calibrated-m3" ? &Batch::m3_screen_calibration :
        selection.managed_reverse == "calibrated-xeon" ? &Batch::xeon_screen_calibration : nullptr;
    Batch::ManagedDispatchChoice work_choice, tail_choice, validation_choice;
    // Selected ceilings, not actual worker occupancy or proof of admission.
    const auto emit_choice = [](const char* role, std::size_t rows,
                                const Batch::ManagedDispatchChoice& choice) {
        std::cerr << "dispatch_choice," << role << ',' << rows << ',' << choice.lanes
                  << ',' << (choice.reverse_path == Batch::BatchReversePath::OrderedParameterWaves
                              ? "parameter-waves" : "serial") << '\n';
    };
    const auto managed_path_for = [&](std::size_t rows) -> std::optional<Batch::BatchTrainingPath> {
        if (selection.forward_path == "candidate") {
            const auto panel = Batch::candidate_packed_panel_rows(initial.network(), rows);
            if (panel != 0u)
                return Batch::BatchTrainingPath{Batch::BatchAffinePath::PackedPair, panel};
        } else if (selection.forward_path == "packed-pair" || selection.forward_path == "direct") {
            return Batch::BatchTrainingPath{
                selection.forward_path == "packed-pair" ? Batch::BatchAffinePath::PackedPair
                                                        : Batch::BatchAffinePath::Direct,
                selection.panel_rows};
        }
        return std::nullopt;
    };
    NeuralExecutionSession execution(initial);
    NeuralOptimizerOptions options;
    options.kind = NeuralOptimizerKind::AdamW;
    NeuralTrainingSession trainer(initial, options);
    PhaseSample phase{};
    const auto report = [&](const char* operation, auto work, auto prepare, auto verify) {
        if (!selection.operation.empty() && selection.operation != operation)
            return;
        std::vector<PhaseSample> phase_samples;
        if (selection.phase_diagnostics)
            phase_samples.reserve(static_cast<std::size_t>(runner.warmups()) + selection.samples);
        const auto times = runner.run(operation, selection.samples, [&] {
            if (selection.phase_diagnostics) {
                phase = {};
                phase.training.split_reverse_waves = selection.reverse_wave_diagnostics;
            }
            prepare();
        }, work, [&] {
            verify();
            if (managed && spawn_budget.available() != worker_limit)
                throw std::runtime_error("managed operation leaked spawn permits");
            if (selection.phase_diagnostics)
                phase_samples.push_back(phase);
        });
        const auto statistics = Bench::summarize(times);
        std::cout << shape.name << ',' << initial.network().parameter_count()
                  << ',' << batch << ',' << selection.seed << ',' << operation << ','
                  << statistics.median << ',' << statistics.minimum << ','
                  << statistics.maximum << ',' << statistics.mad << ',' << statistics.p95
                  << ',' << statistics.count << ',' << runner.warmups() << ','
                  << (managed ? worker_limit + 1u : 1u) << '\n';
        if (selection.raw_samples) {
            for (std::size_t i = 0; i < times.size(); ++i)
                std::cerr << "raw_sample," << operation << ',' << i << ','
                          << times.values()[i] << '\n';
        }
        if (selection.phase_diagnostics) {
            if (phase_samples.size() != static_cast<std::size_t>(runner.warmups()) + selection.samples ||
                times.size() != selection.samples)
                throw std::runtime_error("incomplete per-trial phase diagnostics");
            const auto offset = phase_samples.size() - selection.samples;
            for (std::size_t i = 0; i < times.size(); ++i) {
                const auto& sample = phase_samples[offset + i];
                const auto& t = sample.training;
                std::cerr << "phase_sample," << operation << ',' << i << ','
                          << times.values()[i] << ',' << t.traced_forward_packing_ns << ','
                          << t.loss_cotangent_ns << ',' << t.reverse_sweep_ns << ','
                          << t.optimizer_update_commit_ns << ',' << sample.validation_ns
                          << ',' << sample.training_calls << '\n';
                if (selection.reverse_wave_diagnostics)
                    std::cerr << "reverse_wave_sample," << operation << ',' << i << ','
                              << t.reverse_wave_setup_ns << ',' << t.reverse_wave_produce_join_ns
                              << ',' << t.reverse_wave_reduce_join_ns << ','
                              << t.reverse_wave_count << ',' << t.reverse_wave_samples << ','
                              << t.reverse_wave_batches << '\n';
            }
        }
    };
    const bool experimental = selection.forward_path == "direct" ||
                              selection.forward_path == "packed-pair";
    const auto path = selection.forward_path == "packed-pair"
        ? Batch::BatchAffinePath::PackedPair : Batch::BatchAffinePath::Direct;
    const auto equal_bits = [](const std::vector<double>& a, const std::vector<double>& b) {
        if (a.size() != b.size())
            return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i]))
                return false;
        return true;
    };
    // Compute the E5 oracle once outside the measured trials, including
    // for the explicit E5 control. The original CLI keeps its old behavior.
    std::vector<std::vector<double>> reference_predictions;
    if (!selection.forward_path.empty() && selection.operation == "infer_batch")
        reference_predictions = Batch::infer_batch_sample_major(initial, inputs);
    std::vector<std::vector<double>> result;
    report("infer_batch", [&] {
               if (managed) {
                   const auto selected_path = managed_path_for(inputs.size());
                   if (calibration)
                       result = Batch::infer_batch_calibrated(initial, inputs,
                           selected_path ? &*selected_path : nullptr, managed_options,
                           *calibration, &work_choice);
                   else if (selected_path)
                       result = Batch::infer_batch_parallel_with_path(
                           initial, inputs, selected_path->affine, selected_path->panel_rows,
                           scheduler, selection.block_rows, selection.lane_limit, spawn_budget);
                   else
                       result = Batch::infer_batch_parallel_sample_major(
                           initial, inputs, scheduler, selection.block_rows,
                           selection.lane_limit, spawn_budget);
               } else if (selection.forward_path == "candidate")
                   result = execution.infer_batch(inputs);
               else if (experimental)
                   result = Batch::infer_batch_with_path(initial, inputs, path, selection.panel_rows);
               else if (selection.forward_path == "e5")
                   result = Batch::infer_batch_sample_major(initial, inputs);
               else
                   result = execution.infer_batch(inputs);
               Bench::keep_alive(result);
           },
           [] {}, [&] {
               if (result.size() != batch || result.front().size() != shape.outputs)
                   throw std::runtime_error("invalid inference result");
               for (const auto& row: result)
                   for (double value: row)
                       if (!std::isfinite(value))
                           throw std::runtime_error("nonfinite inference result");
               if (!selection.forward_path.empty()) {
                   if (result.size() != reference_predictions.size())
                       throw std::runtime_error("E5 inference oracle row count mismatch");
                   for (std::size_t n = 0; n < result.size(); ++n)
                       if (!equal_bits(result[n], reference_predictions[n]))
                           throw std::runtime_error("E5 inference oracle bit mismatch");
               }
           });
    emit_result("infer_batch", [&](ResultDigest& digest) { digest.rows(result); });
    if (calibration && selection.operation == "infer_batch")
        emit_choice("work", batch, work_choice);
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
        emit_result("infer_single", [&](ResultDigest& digest) { digest.vector(output); });
        std::vector<std::vector<double>> jacobian;
        report("input_jacobian", [&] { jacobian = execution.input_jacobian(inputs.front()); Bench::keep_alive(jacobian); },
               [] {}, [&] {
                   if (jacobian.size() != shape.outputs)
                       throw std::runtime_error("invalid Jacobian rows");
                   for (const auto& row: jacobian)
                       check_vector(row, shape.inputs);
               });
        emit_result("input_jacobian", [&](ResultDigest& digest) { digest.rows(jacobian); });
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
    emit_result("batch_vjp", [&](ResultDigest& digest) {
        digest.rows(gradients.input_gradients);
        digest.vector(gradients.parameter_gradient);
    });
    double loss = 0.0, reference_loss = 0.0;
    // The oracle session is not retained during measured training.
    std::vector<double> reference_parameters_step, reference_first, reference_second;
    if (!selection.forward_path.empty() && selection.operation == "train_step") {
        NeuralTrainingSession baseline(initial, options);
        reference_loss = Batch::TrainingAccess::train_batch_sample_major(baseline, inputs, targets);
        const auto checkpoint = baseline.export_checkpoint();
        reference_parameters_step = checkpoint.snapshot.values();
        reference_first = checkpoint.first_moment;
        reference_second = checkpoint.second_moment;
    }
    const auto managed_train = [&](const auto& x, const auto& y) {
        const auto selected_path = managed_path_for(x.size());
        const auto value = calibration
            ? Batch::TrainingAccess::train_batch_calibrated(
                trainer, x, y, selected_path ? &*selected_path : nullptr, managed_options,
                *calibration, selection.phase_diagnostics ? &phase.training : nullptr,
                x.size() == batch ? &work_choice : &tail_choice)
            : Batch::TrainingAccess::train_batch_managed(
                trainer, x, y, selected_path ? &*selected_path : nullptr, managed_options,
                selection.phase_diagnostics ? &phase.training : nullptr);
        if (selection.phase_diagnostics)
            ++phase.training_calls;
        return value;
    };
    report("train_step", [&] {
               if (managed)
                   loss = managed_train(inputs, targets);
               else if (selection.phase_diagnostics) {
                   loss = Batch::TrainingAccess::train_batch_diagnostic(
                       trainer, inputs, targets, selection.forward_path == "candidate", phase.training);
                   ++phase.training_calls;
               } else if (selection.forward_path == "candidate")
                   loss = Batch::TrainingAccess::train_batch_candidate(trainer, inputs, targets);
               else if (experimental)
                   loss = Batch::TrainingAccess::train_batch(trainer, inputs, targets, path, selection.panel_rows);
               else if (selection.forward_path == "e5")
                   loss = Batch::TrainingAccess::train_batch_sample_major(trainer, inputs, targets);
               else
                   loss = trainer.train_batch(inputs, targets);
               Bench::keep_alive(loss);
           },
           [&] { trainer = NeuralTrainingSession(initial, options); },
           [&] {
               if (trainer.steps() != 1u || !std::isfinite(loss))
                   throw std::runtime_error("invalid training result");
               if (!selection.forward_path.empty()) {
                   const auto checkpoint = trainer.export_checkpoint();
                   if (std::bit_cast<std::uint64_t>(loss) != std::bit_cast<std::uint64_t>(reference_loss) ||
                       !equal_bits(checkpoint.snapshot.values(), reference_parameters_step) ||
                       !equal_bits(checkpoint.first_moment, reference_first) ||
                       !equal_bits(checkpoint.second_moment, reference_second))
                       throw std::runtime_error("E5 training oracle bit mismatch");
               }
           });
    emit_result("train_step", [&](ResultDigest& digest) {
        digest.scalar(loss);
        digest.checkpoint(trainer.export_checkpoint());
    });
    if (calibration && selection.operation == "train_step")
        emit_choice("work", batch, work_choice);
    if (selection.epochs != 0u && (selection.operation.empty() ||
                                   selection.operation == "train_epochs" ||
                                   selection.operation == "time_to_target")) {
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
        const auto training = dataset(selection.dataset_size, selection.seed);
        const auto validation = dataset(256u, selection.seed ^ UINT64_C(0x9e3779b97f4a7c15));
        if (selection.result_digest) {
            ResultDigest dataset_digest;
            dataset_digest.rows(training.first);
            dataset_digest.rows(training.second);
            dataset_digest.rows(validation.first);
            dataset_digest.rows(validation.second);
            std::cerr << "dataset_sha256," << dataset_digest.finish() << '\n';
        }
        if (selection.forward_path == "candidate")
            std::cerr << "candidate_validation_panel_rows,"
                      << Batch::candidate_packed_panel_rows(
                             initial.network(), validation.first.size()) << '\n';
        const auto validation_loss = [&] {
            if (managed) {
                const auto selected_path = managed_path_for(validation.first.size());
                if (calibration)
                    return Batch::TrainingAccess::loss_batch_calibrated(
                        trainer, validation.first, validation.second,
                        selected_path ? &*selected_path : nullptr, managed_options,
                        *calibration, &validation_choice);
                return Batch::TrainingAccess::loss_batch_managed(
                    trainer, validation.first, validation.second,
                    selected_path ? &*selected_path : nullptr, managed_options);
            }
            return selection.forward_path == "e5"
                ? Batch::TrainingAccess::loss_batch_sample_major(
                      trainer, validation.first, validation.second)
                : trainer.loss_batch(validation.first, validation.second);
        };
        double initial_loss = 0.0, final_loss = 0.0;
        std::size_t steps = 0u;
        unsigned completed_epochs = 0u;
        bool have_reference = false;
        double reference_initial = 0.0, reference_final = 0.0;
        std::size_t reference_steps = 0u;
        unsigned reference_epochs = 0u;
        std::vector<double> reference_parameters;
        report(selection.target_loss > 0.0 ? "time_to_target" : "train_epochs", [&] {
            for (unsigned epoch = 0; epoch < selection.epochs; ++epoch) {
                if (selection.target_loss > 0.0 && final_loss <= selection.target_loss)
                    break;
                for (std::size_t begin = 0; begin < training.first.size(); begin += batch) {
                    const auto end = std::min(begin + batch, training.first.size());
                    using Difference = std::vector<std::vector<double>>::difference_type;
                    const auto first = static_cast<Difference>(begin);
                    const auto last = static_cast<Difference>(end);
                    const std::vector<std::vector<double>> x(training.first.begin() + first, training.first.begin() + last);
                    const std::vector<std::vector<double>> y(training.second.begin() + first, training.second.begin() + last);
                    if (managed)
                        (void)managed_train(x, y);
                    else if (selection.phase_diagnostics) {
                        (void)Batch::TrainingAccess::train_batch_diagnostic(
                            trainer, x, y, selection.forward_path == "candidate", phase.training);
                        ++phase.training_calls;
                    } else if (selection.forward_path == "e5")
                        (void)Batch::TrainingAccess::train_batch_sample_major(trainer, x, y);
                    else
                        (void)trainer.train_batch(x, y);
                }
                ++completed_epochs;
                if (selection.target_loss > 0.0)
                    final_loss = validation_loss();
            }
            if (selection.target_loss == 0.0) {
                if (selection.phase_diagnostics) {
                    const auto started = std::chrono::steady_clock::now();
                    final_loss = validation_loss();
                    phase.validation_ns = static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - started).count());
                } else {
                    final_loss = validation_loss();
                }
            }
            Bench::keep_alive(final_loss);
        }, [&] {
            trainer = NeuralTrainingSession(initial, options);
            initial_loss = validation_loss();
            final_loss = initial_loss;
            completed_epochs = 0u;
        }, [&] {
            steps = trainer.steps();
            if (steps != static_cast<std::size_t>(completed_epochs) * ((selection.dataset_size + batch - 1u) / batch) ||
                !std::isfinite(initial_loss) || !std::isfinite(final_loss))
                throw std::runtime_error("invalid epoch trial");
            const auto snapshot = trainer.export_snapshot();
            if (!have_reference) {
                reference_initial = initial_loss;
                reference_final = final_loss;
                reference_steps = steps;
                reference_epochs = completed_epochs;
                reference_parameters = snapshot.values();
                have_reference = true;
            } else if (initial_loss != reference_initial || final_loss != reference_final ||
                       steps != reference_steps || completed_epochs != reference_epochs ||
                       snapshot.values() != reference_parameters) {
                throw std::runtime_error("non-reproducible epoch trial");
            }
        });
        emit_result(selection.target_loss > 0.0 ? "time_to_target" : "train_epochs",
            [&](ResultDigest& digest) {
                digest.scalar(initial_loss);
                digest.scalar(final_loss);
                digest.integer(static_cast<std::uint64_t>(completed_epochs));
                digest.checkpoint(trainer.export_checkpoint());
            });
        std::cerr << "validation," << shape.name << ',' << batch << ',' << selection.seed
                  << ',' << completed_epochs << ',' << steps << ',' << initial_loss
                  << ',' << final_loss << ',' << selection.dataset_size << ','
                  << selection.target_loss << ','
                  << (selection.target_loss == 0.0 ? "fixed" : (final_loss <= selection.target_loss ? "reached" : "censored")) << '\n';
        if (calibration) {
            if (selection.dataset_size >= batch)
                emit_choice("work", batch, work_choice);
            if (selection.dataset_size % batch != 0u)
                emit_choice("tail", selection.dataset_size % batch, tail_choice);
            emit_choice("validation", validation.first.size(), validation_choice);
        }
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
            "", "operation", "One operation (requires shape and batch size): infer_batch, infer_single, input_jacobian, batch_vjp, train_step, train_epochs, time_to_target",
            [&selection](const String& value) -> VoidFunction {
                const std::string name(value);
                if (name != "infer_batch" && name != "infer_single" && name != "input_jacobian" &&
                    name != "batch_vjp" && name != "train_step" && name != "train_epochs" &&
                    name != "time_to_target")
                    throw std::invalid_argument("unknown benchmark operation");
                return [&selection, name] { selection.operation = name; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "forward-path", "Explicit E6 control: e5, direct, packed-pair, candidate (automatic production dispatch)",
            [&selection](const String& value) -> VoidFunction {
                const std::string name(value);
                if (name != "e5" && name != "direct" && name != "packed-pair" && name != "candidate")
                    throw std::invalid_argument("unknown forward path");
                return [&selection, name] { selection.forward_path = name; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "managed-reverse", "Explicit E8 mode: forward, sample-waves, parameter-waves, calibrated-m3, calibrated-xeon",
            [&selection](const String& value) -> VoidFunction {
                const std::string name(value);
                if (name != "forward" && name != "sample-waves" && name != "parameter-waves" &&
                    name != "calibrated-m3" && name != "calibrated-xeon")
                    throw std::invalid_argument("unknown managed reverse mode");
                return [&selection, name] { selection.managed_reverse = name; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "lane-limit", "E8 caller-inclusive lane limit (1..4096)",
            [&selection](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 4096u)
                    throw std::invalid_argument("lane limit out of range");
                return [&selection, n] { selection.lane_limit = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "block-rows", "E8 sample grain (1..4096)",
            [&selection](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 4096u)
                    throw std::invalid_argument("block row grain out of range");
                return [&selection, n] { selection.block_rows = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "hidden-activation", "Homogeneous hidden activation (default tanh)",
            [&selection](const String& value) -> VoidFunction {
                const std::string name(value);
                for (auto activation: {NeuralActivation::Identity, NeuralActivation::Relu,
                                       NeuralActivation::Tanh, NeuralActivation::Sigmoid,
                                       NeuralActivation::Softplus}) {
                    if (name == neural_activation_name(activation))
                        return [&selection, activation] { selection.hidden_activation = activation; };
                }
                throw std::invalid_argument("unknown hidden activation");
            }));
        parsers.append(make_unvalued_argument_parser(
            "", "result-digest", "Emit canonical result and workload SHA-256 outside timing",
            [&selection] { selection.result_digest = true; }));
        parsers.append(make_unvalued_argument_parser(
            "", "raw-samples", "Emit individual uninstrumented trial times and process metadata",
            [&selection] { selection.raw_samples = true; }));
        parsers.append(make_unvalued_argument_parser(
            "", "phase-diagnostics", "Record individual training phase timings",
            [&selection] { selection.phase_diagnostics = true; }));
        parsers.append(make_unvalued_argument_parser(
            "", "reverse-wave-diagnostics", "Split ordered reverse waves into wall-time intervals",
            [&selection] { selection.reverse_wave_diagnostics = true; }));
        parsers.append(make_valued_argument_parser(
            "", "panel-rows", "Experimental packed panel row limit (1..4096)",
            [&selection](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 4096u)
                    throw std::invalid_argument("panel row limit out of range");
                return [&selection, n] { selection.panel_rows = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "epochs", "Optional fixed-epoch campaign (1..1000)",
            [&selection](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 1000u)
                    throw std::invalid_argument("epoch count out of range");
                return [&selection, n] { selection.epochs = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "dataset-size", "Training states (1..1000000)",
            [&selection](const String& value) -> VoidFunction {
                const auto n = Bench::parse_unsigned<unsigned>(value);
                if (n == 0u || n > 1000000u)
                    throw std::invalid_argument("dataset size out of range");
                return [&selection, n] { selection.dataset_size = n; };
            }));
        parsers.append(make_valued_argument_parser(
            "", "target-loss", "Optional positive held-out loss target",
            [&selection](const String& value) -> VoidFunction {
                const std::string raw(value);
                std::size_t used = 0u;
                const double n = std::stod(raw, &used);
                if (used != raw.size() || !std::isfinite(n) || n <= 0.0)
                    throw std::invalid_argument("invalid target loss");
                return [&selection, n] { selection.target_loss = n; };
            }));
        Bench::CommandLine cli;
        ThreadManager::instance();
        cli.add(threading_command_line_contribution());
        cli.add(CommandLineContribution("ann-engine-benchmark", parsers));
        if (!cli.acquire(argc, argv))
            return 0;
        const auto configured_workers = ThreadManager::instance().concurrency();
        if (selection.managed_reverse.empty()) {
            if (configured_workers != 0u)
                throw std::invalid_argument("Sequential baseline: use --concurrency 0");
            if (selection.lane_limit != 1u || selection.block_rows != 1u)
                throw std::invalid_argument("lane and grain controls require a managed mode");
        } else {
            if (selection.forward_path.empty() ||
                (selection.operation != "infer_batch" && selection.operation != "train_step" &&
                 selection.operation != "train_epochs"))
                throw std::invalid_argument("managed mode requires explicit forward path and fixed work");
            const bool calibrated = selection.managed_reverse == "calibrated-m3" ||
                                    selection.managed_reverse == "calibrated-xeon";
            if (selection.operation == "infer_batch" && selection.managed_reverse != "forward" && !calibrated)
                throw std::invalid_argument("inference requires managed forward or calibrated mode");
            if (calibrated && (selection.forward_path != "candidate" || selection.phase_diagnostics))
                throw std::invalid_argument("calibrated mode requires candidate forward path and raw timing");
            std::cerr << "managed_reverse," << selection.managed_reverse << '\n'
                      << "configured_workers," << configured_workers << '\n'
                      << "maximum_workers," << ThreadManager::instance().maximum_concurrency() << '\n'
                      << "lane_limit," << selection.lane_limit << '\n'
                      << "block_rows," << selection.block_rows << '\n'
                      << "spawn_budget," << std::min<std::size_t>(
                             selection.lane_limit - 1u, configured_workers) << '\n';
        }
        if (!selection.forward_path.empty()) {
            const bool fixed_operation =
                selection.operation == "infer_batch" || selection.operation == "train_step";
            const bool epoch_operation =
                selection.operation == "train_epochs" || selection.operation == "time_to_target";
            if (!fixed_operation && !epoch_operation)
                throw std::invalid_argument("explicit forward path requires a batch or epoch training operation");
            if (epoch_operation && selection.forward_path != "e5" &&
                selection.forward_path != "candidate")
                throw std::invalid_argument("epoch training supports only e5 or candidate paths");
            std::cerr << "forward_path," << selection.forward_path << '\n'
                      << "panel_rows," << selection.panel_rows << '\n';
        }
        if (selection.target_loss > 0.0 && selection.epochs == 0u)
            throw std::invalid_argument("target loss requires an epoch budget");
        if (selection.result_digest && selection.operation.empty())
            throw std::invalid_argument("result digest requires one operation");
        if (selection.raw_samples && (selection.phase_diagnostics || selection.operation.empty()))
            throw std::invalid_argument("raw samples require one operation without phase diagnostics");
        if (selection.reverse_wave_diagnostics && !selection.phase_diagnostics)
            throw std::invalid_argument("reverse wave diagnostics requires phase diagnostics");
        if (selection.phase_diagnostics &&
            ((selection.operation != "train_step" && selection.operation != "train_epochs") ||
             (selection.forward_path != "e5" && selection.forward_path != "candidate")))
            throw std::invalid_argument(
                "phase diagnostics requires train_step/train_epochs and --forward-path e5|candidate");
        if (!selection.operation.empty()) {
            if (selection.shape.empty() || selection.batch == 0u)
                throw std::invalid_argument("operation selection requires shape and batch size");
            if ((selection.operation == "infer_single" || selection.operation == "input_jacobian") &&
                selection.batch != 1u)
                throw std::invalid_argument("single inference and Jacobian require batch size one");
            const bool epoch_operation = selection.operation == "train_epochs" || selection.operation == "time_to_target";
            if (epoch_operation != (selection.epochs != 0u) ||
                (selection.operation == "time_to_target") != (selection.target_loss > 0.0))
                throw std::invalid_argument("operation and epoch/target options do not match");
        }
        // Opt-in diagnostic handshake: the parent profiler owns stdin.
        // Never block a normal benchmark or include the wait in its timings.
#if defined(__APPLE__)
        const char* profile_wait = std::getenv("ARIADNE_ANN_PROFILE_WAIT");
        const bool wait_for_profiler = profile_wait != nullptr && std::string(profile_wait) == "1";
#else
        constexpr bool wait_for_profiler = false;
#endif
        if (wait_for_profiler && selection.operation.empty())
            throw std::invalid_argument("profiling wait requires a single selected operation");
        const Bench::Runner runner(cli.warmups(), 1u);
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        std::cerr << std::setprecision(std::numeric_limits<double>::max_digits10);
        std::cout << "shape,parameters,batch,seed,operation,median_ns,min_ns,max_ns,mad_ns,p95_ns,samples,warmups,workers\n";
        const Shape shapes[] = {
            {"pendulum", 2u, {32u, 32u}, 1u},
            {"cartpole", 4u, {64u, 64u}, 1u},
            {"manipulator", 12u, {128u, 128u}, 6u},
            {"quadrotor", 12u, {128u, 128u, 128u}, 4u},
            {"multidimensional", 32u, {256u, 256u, 256u}, 8u},
            {"stress", 64u, {512u, 512u, 512u}, 16u},
            {"mixed-odd", 7u, {33u, 65u}, 9u, true},
            {"mixed-rect", 12u, {129u, 63u, 255u}, 8u, true},
            {"mixed-wide", 64u, {512u, 32u, 257u}, 16u, true},
            {"narrow-boundary", 7u, {31u, 65u}, 9u, true},
            {"shallow", 64u, {128u}, 16u, true}
        };
        if (selection.raw_samples)
            report_process_environment("before");
        bool matched = false;
        for (const auto& shape: shapes) {
            if (selection.shape.empty() && shape.focused_only)
                continue;
            if (!selection.shape.empty() && selection.shape != shape.name)
                continue;
            matched = true;
            if (selection.batch != 0u) {
                run(shape, selection.batch, runner, selection);
            } else {
                for (std::size_t batch: {1u, 16u, 64u, 256u})
                    if (std::string(shape.name) != "stress" || batch <= 64u)
                        run(shape, batch, runner, selection);
            }
        }
        if (!matched)
            throw std::invalid_argument("unknown workload shape");
        if (selection.raw_samples)
            report_process_environment("after");
        report_peak_memory();
        if (wait_for_profiler) {
            std::cout.flush();
            std::cerr << "ann_profile_ready\n" << std::flush;
            (void)std::cin.get();
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "benchmark_engine: " << error.what() << '\n';
        return 1;
    }
}
