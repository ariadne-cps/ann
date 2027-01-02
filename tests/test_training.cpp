/***************************************************************************
 *            tests/test_training.cpp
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

/** @file tests/test_training.cpp
 *  @brief Test training and optimizer reproducibility.
 */

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "logging/test_runner.hpp"

#include "ariadne-ann.hpp"
#include "ariadne-testing.hpp"
#include "../src/batch_forward.hpp"
#include "../src/training_forward.hpp"
#include "threading/concurrency_budget.hpp"
#include "threading/thread_manager.hpp"

using namespace Ariadne;

class TestTraining : public Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    static NeuralParameterSnapshot affine(double weight = 1.0, double bias = 0.0) {
        return NeuralParameterSnapshot(
            NeuralNetwork(1, {
                                 {1, NeuralActivation::Identity}
        }),
            {weight, bias});
    }

    static NeuralOptimizerOptions sgd(double learning_rate = 0.1) {
        NeuralOptimizerOptions o;
        o.kind = NeuralOptimizerKind::Sgd;
        o.learning_rate = learning_rate;
        return o;
    }

    void test_sgd_exact_update_and_freezing() {
        auto frozen = affine();
        NeuralTrainingSession trainer(frozen, sgd());
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.steps(), std::size_t{0});
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.loss_batch({{2.0}}, {{0.0}}), 2.0);
        const double initial_loss = trainer.train_batch({{2.0}}, {{0.0}});
        ARIADNE_TESTING_EXPECT_EQUAL(initial_loss, 2.0);
        auto updated = trainer.export_snapshot().values();
        ARIADNE_TESTING_PROVE(std::abs(updated.at(0) - 0.6) < 1e-12);
        ARIADNE_TESTING_PROVE(std::abs(updated.at(1) + 0.2) < 1e-12);
        ARIADNE_TESTING_EXPECT_EQUAL(frozen.values().at(0), 1.0);
        ARIADNE_TESTING_EXPECT_EQUAL(frozen.values().at(1), 0.0);
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.steps(), std::size_t{1});
        ARIADNE_TESTING_PROVE(trainer.loss_batch({{2.0}}, {{0.0}}) < initial_loss);
    }

    void test_sgd_momentum_and_weight_decay() {
        auto opt = sgd();
        opt.momentum = 0.5;
        opt.weight_decay = 0.1;
        NeuralTrainingSession trainer(affine(), opt);
        (void)trainer.train_batch({{2.0}}, {{0.0}});
        // g = (4,2) + decay*(1,0) = (4.1,2).
        auto updated = trainer.export_snapshot().values();
        ARIADNE_TESTING_PROVE(std::abs(updated.at(0) - 0.59) < 1e-12);
        ARIADNE_TESTING_PROVE(std::abs(updated.at(1) + 0.2) < 1e-12);
        // Second step checks the momentum buffer is retained.
        (void)trainer.train_batch({{2.0}}, {{0.0}});
        auto after = trainer.export_snapshot().values();
        ARIADNE_TESTING_PROVE(std::isfinite(after.at(0)));
        ARIADNE_TESTING_PROVE(after.at(0) != updated.at(0));
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.steps(), std::size_t{2});
    }

    void test_adamw_independent_one_step_oracle() {
        NeuralOptimizerOptions opt;
        opt.kind = NeuralOptimizerKind::AdamW;
        opt.learning_rate = 0.1;
        opt.weight_decay = 0.1;
        opt.beta1 = 0.0;
        opt.beta2 = 0.0;
        opt.epsilon = 1.0;
        NeuralTrainingSession trainer(affine(), opt);
        (void)trainer.train_batch({{2.0}}, {{0.0}});
        auto p = trainer.export_snapshot().values();
        // g=(4,2), mhat=g, vhat=g^2, decoupled decay factor=.99.
        ARIADNE_TESTING_PROVE(std::abs(p.at(0) - 0.91) < 1e-12);
        ARIADNE_TESTING_PROVE(std::abs(p.at(1) + 0.1 * 2.0 / 3.0) < 1e-12);
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.steps(), std::size_t{1});
    }

    void test_external_gradient_transaction() {
        const auto compare = [this](const NeuralTrainingCheckpoint& actual,
                                    const NeuralTrainingCheckpoint& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(neural_snapshot_sha256(actual.snapshot),
                                         neural_snapshot_sha256(expected.snapshot));
            ARIADNE_TESTING_EXPECT_EQUAL(actual.steps, expected.steps);
            ARIADNE_TESTING_PROVE(actual.trainable_layers == expected.trainable_layers);
            for (std::size_t p = 0u; p < expected.first_moment.size(); ++p) {
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual.first_moment.at(p)),
                                             std::bit_cast<std::uint64_t>(expected.first_moment[p]));
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual.second_moment.at(p)),
                                             std::bit_cast<std::uint64_t>(expected.second_moment[p]));
            }
        };
        const NeuralNetwork model(1u, {{1u, NeuralActivation::Identity},
                                       {1u, NeuralActivation::Identity}});
        const NeuralParameterSnapshot initial(model, {2.0, -0.0, 3.0, -1.0});
        for (auto kind: {NeuralOptimizerKind::Sgd, NeuralOptimizerKind::AdamW}) {
            auto opt = sgd(0.125);
            opt.kind = kind;
            opt.weight_decay = 0.125;
            opt.momentum = kind == NeuralOptimizerKind::Sgd ? 0.5 : 0.0;
            NeuralTrainingSession baseline(initial, opt, NeuralLossKind::MeanSquaredError, {false, true});
            NeuralTrainingSession candidate(initial, opt, NeuralLossKind::MeanSquaredError, {false, true});
            // External objective: sample mean of half squared residuals.
            // Alternate ordinary and externally supplied steps in one session.
            for (std::size_t step = 0u; step < 4u; ++step) {
                const auto frozen = candidate.export_snapshot();
                const auto digest = neural_snapshot_sha256(frozen);
                const NeuralExecutionSession execution(frozen);
                const std::vector<std::vector<double>> inputs{{0.5}, {1.0}};
                const std::vector<std::vector<double>> targets{{0.25}, {-0.5}};
                const auto predictions = execution.infer_batch(inputs);
                const std::vector<std::vector<double>> cotangents{
                    {predictions[0][0] - targets[0][0]},
                    {predictions[1][0] - targets[1][0]}};
                const auto derivatives = execution.differentiate_batch(
                    inputs, cotangents, NeuralGradientReduction::Mean);
                (void)baseline.train_batch(inputs, targets);
                if (step % 2u == 0u)
                    candidate.apply_gradient(digest, derivatives.parameter_gradient);
                else
                    (void)candidate.train_batch(inputs, targets);
                const auto after = candidate.export_checkpoint();
                compare(after, baseline.export_checkpoint());
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(after.snapshot.values()[1]),
                                             std::bit_cast<std::uint64_t>(-0.0));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    candidate.apply_gradient(digest, derivatives.parameter_gradient));
                compare(candidate.export_checkpoint(), after);
            }
            const auto before = candidate.export_checkpoint();
            const auto digest = neural_snapshot_sha256(before.snapshot);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                candidate.apply_gradient(digest, {1.0, 2.0}));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                candidate.apply_gradient(digest, {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0}));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                candidate.apply_gradient(digest, {0.0, 0.0, 0.0, std::numeric_limits<double>::infinity()}));
            compare(candidate.export_checkpoint(), before);
            // Same parameter count and values, different topology activation.
            const NeuralNetwork other(1u, {{1u, NeuralActivation::Tanh},
                                           {1u, NeuralActivation::Identity}});
            const NeuralParameterSnapshot wrong_model(other, before.snapshot.export_values());
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                candidate.apply_gradient(neural_snapshot_sha256(wrong_model), {0.0, 0.0, 0.0, 0.0}));
            auto wrong_values = before.snapshot.export_values();
            wrong_values[1] = 0.0;
            const NeuralParameterSnapshot wrong_bits(model, std::move(wrong_values));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                candidate.apply_gradient(neural_snapshot_sha256(wrong_bits), {0.0, 0.0, 0.0, 0.0}));
            compare(candidate.export_checkpoint(), before);
            auto saturated_state = before;
            saturated_state.steps = std::numeric_limits<std::size_t>::max();
            NeuralTrainingSession saturated(saturated_state);
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                saturated.apply_gradient(digest, {0.0, 0.0, 0.0, 0.0}));
            compare(saturated.export_checkpoint(), saturated_state);

            // A late optimizer failure must not publish the earlier update.
            auto overflow_options = sgd(2.0);
            overflow_options.kind = kind;
            NeuralTrainingSession failing(affine(), overflow_options);
            const auto before_failure = failing.export_checkpoint();
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                failing.apply_gradient(neural_snapshot_sha256(before_failure.snapshot),
                    {0.25, std::numeric_limits<double>::max()}));
            compare(failing.export_checkpoint(), before_failure);
        }

        // Independent non-supervised oracle: no averaging or loss evaluation.
        NeuralTrainingSession direct(affine(), sgd(0.125));
        direct.apply_gradient(neural_snapshot_sha256(direct.export_snapshot()), {4.0, -2.0});
        ARIADNE_TESTING_EXPECT_EQUAL(direct.export_snapshot().values().at(0), 0.5);
        ARIADNE_TESTING_EXPECT_EQUAL(direct.export_snapshot().values().at(1), 0.25);
        const auto unchanged = neural_snapshot_sha256(direct.export_snapshot());
        direct.apply_gradient(unchanged, {0.0, 0.0});
        direct.apply_gradient(unchanged, {0.0, 0.0});
        ARIADNE_TESTING_EXPECT_EQUAL(direct.steps(), std::size_t{3});
        ARIADNE_TESTING_EXPECT_EQUAL(neural_snapshot_sha256(direct.export_snapshot()), unchanged);
    }

    void test_minibatch_scaling_and_convergence() {
        NeuralTrainingSession trainer(affine(0.0, 0.0), sgd());
        // For x=1, two identical observations yield the same mean gradient.
        (void)trainer.train_batch({{1.0}, {1.0}}, {{2.0}, {2.0}});
        auto p = trainer.export_snapshot().values();
        ARIADNE_TESTING_PROVE(std::abs(p.at(0) - 0.2) < 1e-12);
        ARIADNE_TESTING_PROVE(std::abs(p.at(1) - 0.2) < 1e-12);
        for (int i = 0; i < 70; ++i)
            (void)trainer.train_batch({{1.0}}, {{2.0}});
        ARIADNE_TESTING_PROVE(trainer.loss_batch({{1.0}}, {{2.0}}) < 1e-10);
    }

    void test_bce_logits_and_classification_convergence() {
        NeuralTrainingSession trainer(
            affine(0.0, 0.0), sgd(0.2),
            NeuralLossKind::BinaryCrossEntropyWithLogits);
        double initial = trainer.loss_batch({{1.0}, {-1.0}}, {{1.0}, {0.0}});
        ARIADNE_TESTING_PROVE(std::abs(initial - std::log(2.0)) < 1e-12);
        (void)trainer.train_batch({{1.0}, {-1.0}}, {{1.0}, {0.0}});
        ARIADNE_TESTING_PROVE(std::abs(
                                  trainer.export_snapshot().values().at(0) - 0.1) < 1e-12);
        for (int i = 0; i < 80; ++i)
            (void)trainer.train_batch({{1.0}, {-1.0}}, {{1.0}, {0.0}});
        ARIADNE_TESTING_PROVE(
            trainer.loss_batch({{1.0}, {-1.0}}, {{1.0}, {0.0}}) < 0.1);
        NeuralTrainingSession extremes(
            affine(1.0, 0.0), sgd(0.1),
            NeuralLossKind::BinaryCrossEntropyWithLogits);
        ARIADNE_TESTING_PROVE(
            std::isfinite(extremes.loss_batch({{1000.0}, {-1000.0}},
                                              {{1.0}, {0.0}})));
    }

    void test_deterministic_initialization_and_shuffling() {
        NeuralNetwork model(2, {
                                   {3,     NeuralActivation::Tanh},
                                   {1, NeuralActivation::Identity}
        });
        auto a = neural_initialize_parameters(model, 31415);
        auto b = neural_initialize_parameters(model, 31415);
        auto c = neural_initialize_parameters(model, 31416);
        ARIADNE_TESTING_PROVE(a.values() == b.values());
        ARIADNE_TESTING_PROVE(a.values() != c.values());
        for (const auto& layer: model.layers()) {
            for (std::size_t j = 0; j < layer.outputs; ++j)
                ARIADNE_TESTING_EXPECT_EQUAL(
                    a.values().at(layer.biases_offset + j), 0.0);
        }
        auto perm = neural_shuffled_indices(32, 123);
        auto repeated = neural_shuffled_indices(32, 123);
        ARIADNE_TESTING_PROVE(perm == repeated);
        std::sort(perm.begin(), perm.end());
        for (std::size_t i = 0; i < perm.size(); ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(perm[i], i);
        ARIADNE_TESTING_EXPECT_EQUAL(
            neural_shuffled_indices(0, 123).size(), std::size_t{0});
        // For count=3 the rejection threshold is 2^64 mod 3 == 1. This seed
        // makes the first splitmix64 draw exactly 0, below the threshold, so
        // the unbiased rejection-sampling retry runs before a valid draw.
        auto retried = neural_shuffled_indices(3, 7046029254386353131ULL);
        std::sort(retried.begin(), retried.end());
        ARIADNE_TESTING_PROVE(
            (retried == std::vector<std::size_t>{0u, 1u, 2u}));
    }

    void test_optimizer_loss_and_batch_validation() {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        auto expect_invalid = [this](const NeuralOptimizerOptions& o) {
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          (void)NeuralTrainingSession(affine(), o));
        };
        // Each clause of validate_optimizer, exercised one at a time.
        for (double bad: {nan, inf}) {
            auto o = sgd();
            o.learning_rate = bad;
            expect_invalid(o);
            o = sgd();
            o.weight_decay = bad;
            expect_invalid(o);
            o = sgd();
            o.momentum = bad;
            expect_invalid(o);
            o = sgd();
            o.beta1 = bad;
            expect_invalid(o);
            o = sgd();
            o.beta2 = bad;
            expect_invalid(o);
            o = sgd();
            o.epsilon = bad;
            expect_invalid(o);
        }
        auto o = sgd();
        o.learning_rate = -1.0;
        expect_invalid(o);
        o = sgd();
        o.weight_decay = -0.5;
        expect_invalid(o);
        o = sgd();
        o.momentum = -0.5;
        expect_invalid(o);
        o = sgd();
        o.momentum = 1.0;
        expect_invalid(o);
        o = sgd();
        o.beta1 = -0.5;
        expect_invalid(o);
        o = sgd();
        o.beta1 = 1.0;
        expect_invalid(o);
        o = sgd();
        o.beta2 = -0.5;
        expect_invalid(o);
        o = sgd();
        o.beta2 = 1.0;
        expect_invalid(o);
        o = sgd();
        o.epsilon = 0.0;
        expect_invalid(o);
        o = sgd();
        o.epsilon = -1.0;
        expect_invalid(o);
        // AdamW does not use SGD momentum.
        o = sgd();
        o.kind = NeuralOptimizerKind::AdamW;
        o.momentum = 0.5;
        expect_invalid(o);
        // BCEWithLogits requires an Identity output layer.
        NeuralParameterSnapshot tanh_head(
            NeuralNetwork(1, {
                                 {1, NeuralActivation::Tanh}
        }),
            {1.0, 0.0});
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      (void)NeuralTrainingSession(tanh_head, sgd(),
                                                                  NeuralLossKind::BinaryCrossEntropyWithLogits));
        // Non-empty batch whose sizes disagree.
        NeuralTrainingSession trainer(affine(), sgd());
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      trainer.train_batch({{2.0}}, {}));
        // BCE targets must lie in [0, 1].
        NeuralTrainingSession bce(affine(), sgd(),
                                  NeuralLossKind::BinaryCrossEntropyWithLogits);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      bce.train_batch({{1.0}}, {{1.5}}));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                      bce.train_batch({{1.0}}, {{-0.5}}));
    }

    void test_checkpoint_restore_validation() {
        NeuralNetwork net(1, {
                                 {1, NeuralActivation::Identity},
                                 {1, NeuralActivation::Identity}
        });
        const auto snapshot = NeuralParameterSnapshot(net, {2.0, 1.0, 3.0, -1.0});
        NeuralOptimizerOptions opt = sgd(0.05);
        opt.momentum = 0.5;
        opt.weight_decay = 0.1;
        NeuralTrainingSession session(snapshot, opt,
                                      NeuralLossKind::MeanSquaredError, {false, true});
        (void)session.train_batch({{2.0}}, {{0.0}});
        const std::size_t count = net.parameter_count();

        // A valid checkpoint restores steps, moments and trainability.
        auto restored = NeuralTrainingSession(session.export_checkpoint());
        ARIADNE_TESTING_EXPECT_EQUAL(restored.steps(), session.steps());
        ARIADNE_TESTING_PROVE(restored.export_checkpoint().first_moment ==
                              session.export_checkpoint().first_moment);
        ARIADNE_TESTING_PROVE(restored.export_checkpoint().second_moment ==
                              session.export_checkpoint().second_moment);
        ARIADNE_TESTING_PROVE(restored.trainable_layers() ==
                              std::vector<bool>({false, true}));

        const auto base = session.export_checkpoint();
        auto expect_invalid = [this](const NeuralTrainingCheckpoint& c) {
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                          (void)NeuralTrainingSession(c));
        };
        // Wrong optimizer-state dimensions.
        {
            auto c = base;
            c.first_moment.resize(count - 1u);
            expect_invalid(c);
        }
        {
            auto c = base;
            c.second_moment.resize(count + 1u);
            expect_invalid(c);
        }
        // Non-finite moments.
        {
            auto c = base;
            c.first_moment.at(0) = std::numeric_limits<double>::quiet_NaN();
            expect_invalid(c);
        }
        {
            auto c = base;
            c.second_moment.at(1) = std::numeric_limits<double>::infinity();
            expect_invalid(c);
        }
        // AdamW rejects a negative second moment.
        {
            NeuralOptimizerOptions a = sgd(0.05);
            a.kind = NeuralOptimizerKind::AdamW;
            NeuralTrainingSession adam(snapshot, a);
            (void)adam.train_batch({{2.0}}, {{0.0}});
            auto c = adam.export_checkpoint();
            c.second_moment.at(2) = -1e-9;
            expect_invalid(c);
        }
        // A frozen layer must keep exactly zero moments.
        {
            auto c = base;              // trainable_layers == {false, true}
            c.first_moment.at(0) = 0.5; // parameter 0 is in the frozen layer
            expect_invalid(c);
        }
        {
            auto c = base;
            c.second_moment.at(0) = 0.5;
            expect_invalid(c);
        }
        // SGD rejects any nonzero second moment.
        {
            auto c = base;
            c.second_moment.at(2) = 0.5;
            expect_invalid(c);
        }
        // steps == 0 requires exactly zero moments (checked with AdamW, whose
        // second moments are legitimately positive).
        {
            NeuralOptimizerOptions a = sgd(0.05);
            a.kind = NeuralOptimizerKind::AdamW;
            NeuralTrainingSession adam(snapshot, a);
            (void)adam.train_batch({{2.0}}, {{0.0}});
            auto c = adam.export_checkpoint();
            c.steps = 0;
            expect_invalid(c); // nonzero first moment
            std::fill(c.first_moment.begin(), c.first_moment.end(), 0.0);
            expect_invalid(c); // nonzero second moment
            std::fill(c.second_moment.begin(), c.second_moment.end(), 0.0);
            NeuralTrainingSession fresh(std::move(c));
            ARIADNE_TESTING_EXPECT_EQUAL(fresh.steps(), std::size_t{0});
        }
        // A saturated step counter cannot advance.
        {
            auto c = base;
            std::fill(c.first_moment.begin(), c.first_moment.end(), 0.0);
            std::fill(c.second_moment.begin(), c.second_moment.end(), 0.0);
            c.steps = std::numeric_limits<std::size_t>::max();
            NeuralTrainingSession saturated(std::move(c));
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                                          saturated.train_batch({{2.0}}, {{0.0}}));
        }
    }

    void test_m5_layer_freeze_sgd_and_adamw() {
        NeuralNetwork model(1, {
                                   {1, NeuralActivation::Identity},
                                   {1, NeuralActivation::Identity}
        });
        NeuralParameterSnapshot source(model, {2.0, 1.0, 3.0, -1.0});
        for (NeuralOptimizerKind kind:
             {NeuralOptimizerKind::Sgd, NeuralOptimizerKind::AdamW}) {
            NeuralOptimizerOptions opt = sgd(0.05);
            opt.kind = kind;
            opt.weight_decay = 0.25;
            opt.momentum = kind == NeuralOptimizerKind::Sgd ? 0.5 : 0.0;
            NeuralTrainingSession trainer(source, opt,
                                          NeuralLossKind::MeanSquaredError, {false, true});
            ARIADNE_TESTING_PROVE(trainer.trainable_layers() ==
                                  std::vector<bool>({false, true}));
            const auto initial = trainer.loss_batch({{2.0}}, {{0.0}});
            for (int i = 0; i < 6; ++i)
                (void)trainer.train_batch({{2.0}}, {{0.0}});
            const auto result = trainer.export_snapshot();
            ARIADNE_TESTING_EXPECT_EQUAL(result.values().at(0), 2.0);
            ARIADNE_TESTING_EXPECT_EQUAL(result.values().at(1), 1.0);
            ARIADNE_TESTING_PROVE(result.values().at(2) != 3.0);
            ARIADNE_TESTING_PROVE(trainer.loss_batch({{2.0}}, {{0.0}}) < initial);
            ARIADNE_TESTING_EXPECT_EQUAL(trainer.steps(), std::size_t{6});
            ARIADNE_TESTING_PROVE(source.values() ==
                                  std::vector<double>({2.0, 1.0, 3.0, -1.0}));
        }
    }

    void test_m5_head_replacement_and_fine_tuning() {
        NeuralNetwork model(2, {
                                   {2,     NeuralActivation::Tanh},
                                   {1, NeuralActivation::Identity}
        });
        auto source = neural_initialize_parameters(model, 11);
        auto replaced = neural_replace_output_head(
            source, {2, NeuralActivation::Identity}, 123);
        auto repeated = neural_replace_output_head(
            source, {2, NeuralActivation::Identity}, 123);
        ARIADNE_TESTING_EXPECT_EQUAL(replaced.network().input_dimension(),
                                     std::size_t{2});
        ARIADNE_TESTING_EXPECT_EQUAL(replaced.network().output_dimension(),
                                     std::size_t{2});
        ARIADNE_TESTING_EXPECT_EQUAL(replaced.network().parameter_count(),
                                     std::size_t{12});
        ARIADNE_TESTING_PROVE(replaced.values() == repeated.values());
        for (std::size_t i = 0; i < 6; ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(
                replaced.values().at(i), source.values().at(i));
        for (std::size_t i = 10; i < 12; ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(replaced.values().at(i), 0.0);
        NeuralTrainingSession trainer(replaced, sgd(0.02),
                                      NeuralLossKind::MeanSquaredError,
                                      {false, true});
        const auto before = replaced.values();
        (void)trainer.train_batch({
                                      {1.0, -1.0}
        },
                                  {{1.0, -1.0}});
        const auto after = trainer.export_snapshot().export_values();
        for (std::size_t i = 0; i < 6; ++i)
            ARIADNE_TESTING_EXPECT_EQUAL(after.at(i), before.at(i));
        ARIADNE_TESTING_PROVE(after != before);
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.steps(), std::size_t{1});
        // Recreating a session from a frozen snapshot explicitly resets moments.
        NeuralTrainingSession unfreeze(trainer.export_snapshot(), sgd(),
                                       NeuralLossKind::MeanSquaredError,
                                       {true, true});
        ARIADNE_TESTING_EXPECT_EQUAL(unfreeze.steps(), std::size_t{0});
    }

    void test_m5_invalid_freeze_and_head() {
        NeuralNetwork model(1, {
                                   {1, NeuralActivation::Identity},
                                   {1, NeuralActivation::Identity}
        });
        const auto source = NeuralParameterSnapshot(model, {2.0, 1.0, 3.0, 0.0});
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument,
            (void)NeuralTrainingSession(source, sgd(),
                                        NeuralLossKind::MeanSquaredError, {true}));
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument,
            (void)NeuralTrainingSession(source, sgd(),
                                        NeuralLossKind::MeanSquaredError, {false, false}));
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument,
            (void)neural_replace_output_head(
                source, {0, NeuralActivation::Identity}, 123));
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument,
            (void)neural_replace_output_head(
                source, {1, static_cast<NeuralActivation>(99)}, 123));
        ARIADNE_TESTING_PROVE(
            neural_replace_output_head(
                source, {1, NeuralActivation::Identity}, 5)
                .values()
                .size() ==
            source.values().size());
        ARIADNE_TESTING_PROVE(source.values() ==
                              std::vector<double>({2.0, 1.0, 3.0, 0.0}));
    }

    void test_training_reuses_forward_semantics() {
        // Independent, deliberately recomputed inference and VJP oracle.
        // Cover every activation, multiple output cotangents and successive steps.
        const NeuralNetwork network(2, {{3, NeuralActivation::Tanh},
                                       {3, NeuralActivation::Relu},
                                       {3, NeuralActivation::Sigmoid},
                                       {2, NeuralActivation::Softplus},
                                       {2, NeuralActivation::Identity}});
        const auto initial = neural_initialize_parameters(network, 123u);
        const std::vector<std::vector<double>> inputs{{0.25, -0.5}, {-1.0, 0.75}, {0.0, 0.0}};
        const std::vector<std::vector<double>> targets{{0.0, 1.0}, {0.25, 0.75}, {1.0, 0.0}};
        for (const auto loss: {NeuralLossKind::MeanSquaredError, NeuralLossKind::BinaryCrossEntropyWithLogits}) {
            const auto options = sgd(0.125);
            NeuralTrainingSession trainer(initial, options, loss);
            for (unsigned step = 0; step < 3u; ++step) {
                const auto before = trainer.export_snapshot();
                const NeuralExecutionSession execution(before);
                const double expected_loss = trainer.loss_batch(inputs, targets);
                auto cotangents = execution.infer_batch(inputs);
                for (std::size_t n = 0; n < inputs.size(); ++n) {
                    for (std::size_t o = 0; o < targets[n].size(); ++o) {
                        const double y = cotangents[n][o];
                        double prediction = y;
                        if (loss == NeuralLossKind::BinaryCrossEntropyWithLogits) {
                            if (y >= 0.0)
                                prediction = 1.0 / (1.0 + std::exp(-y));
                            else {
                                const double e = std::exp(y);
                                prediction = e / (1.0 + e);
                            }
                        }
                        cotangents[n][o] = prediction - targets[n][o];
                    }
                }
                const auto reference = execution.differentiate_batch(
                    inputs, cotangents, NeuralGradientReduction::Mean);
                const double actual_loss = trainer.train_batch(inputs, targets);
                ARIADNE_TESTING_EXPECT_EQUAL(actual_loss, expected_loss);
                const auto checkpoint = trainer.export_checkpoint();
                ARIADNE_TESTING_EXPECT_EQUAL(checkpoint.steps, static_cast<std::size_t>(step + 1u));
                ARIADNE_TESTING_PROVE(checkpoint.first_moment == reference.parameter_gradient);
                for (std::size_t p = 0; p < before.values().size(); ++p)
                    ARIADNE_TESTING_PROVE(std::abs(checkpoint.snapshot.values()[p] -
                        (before.values()[p] - options.learning_rate * reference.parameter_gradient[p])) < 1e-14);
            }
            const auto before = trainer.export_checkpoint();
            auto bad_inputs = inputs;
            bad_inputs.back().pop_back();
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, trainer.train_batch(bad_inputs, targets));
            const auto after = trainer.export_checkpoint();
            ARIADNE_TESTING_EXPECT_EQUAL(after.steps, before.steps);
            ARIADNE_TESTING_PROVE(after.snapshot.values() == before.snapshot.values());
            ARIADNE_TESTING_PROVE(after.first_moment == before.first_moment);
            ARIADNE_TESTING_PROVE(after.second_moment == before.second_moment);
        }
        // Finite predictions and loss, but an overflowing input adjoint.
        // E1 must still reject it, although training does not return input gradients.
        NeuralTrainingSession overflow(affine(1e308, 0.0), sgd());
        ARIADNE_TESTING_EXPECT_EQUAL(overflow.loss_batch({{0.0}}, {{2.0}}), 2.0);
        const auto before = overflow.export_checkpoint();
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error, overflow.train_batch({{0.0}}, {{2.0}}));
        const auto after = overflow.export_checkpoint();
        ARIADNE_TESTING_EXPECT_EQUAL(after.steps, before.steps);
        ARIADNE_TESTING_PROVE(after.snapshot.values() == before.snapshot.values());
        ARIADNE_TESTING_PROVE(after.first_moment == before.first_moment);
        ARIADNE_TESTING_PROVE(after.second_moment == before.second_moment);
    }

    void test_layer_batch_training() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        using Rows = std::vector<std::vector<double>>;
        const NeuralNetwork network(7, {{19, NeuralActivation::Tanh},
                                        {3, NeuralActivation::Softplus},
                                        {23, NeuralActivation::Relu},
                                        {11, NeuralActivation::Sigmoid},
                                        {9, NeuralActivation::Identity}});
        const auto initial = neural_initialize_parameters(network, 123u);
        const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
        const auto compare_values = [&](const std::vector<double>& actual,
                                        const std::vector<double>& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(bits(actual.at(i)), bits(expected[i]));
        };
        const auto compare_state = [&](const NeuralTrainingCheckpoint& actual,
                                       const NeuralTrainingCheckpoint& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.steps, expected.steps);
            compare_values(actual.snapshot.values(), expected.snapshot.values());
            compare_values(actual.first_moment, expected.first_moment);
            compare_values(actual.second_moment, expected.second_moment);
        };
        for (std::size_t samples: {1u, 3u, 16u}) {
            Rows inputs(samples, std::vector<double>(7u));
            Rows targets(samples, std::vector<double>(9u));
            for (std::size_t n = 0; n < samples; ++n) {
                for (std::size_t i = 0; i < 7u; ++i)
                    inputs[n][i] = (static_cast<double>((i + 3u * n) % 17u) - 8.0) / 8.0;
                for (std::size_t j = 0; j < 9u; ++j)
                    targets[n][j] = static_cast<double>((j + n) % 5u) / 4.0;
            }
            const auto expected_predictions = NeuralExecutionSession(initial).infer_batch(inputs);
            const auto cotangents = [&](const Rows& predictions) {
                ARIADNE_TESTING_EXPECT_EQUAL(predictions.size(), expected_predictions.size());
                for (std::size_t n = 0; n < predictions.size(); ++n)
                    compare_values(predictions[n], expected_predictions.at(n));
                return predictions;
            };
            const auto expected_gradient = NeuralExecutionSession(initial).differentiate_batch(
                inputs, expected_predictions, NeuralGradientReduction::Mean).parameter_gradient;
            for (auto path: {Batch::BatchAffinePath::Direct, Batch::BatchAffinePath::PackedPair}) {
                compare_values(Batch::parameter_gradient_with_predictions_with_path(
                    initial, inputs, cotangents, path, 8u), expected_gradient);
                for (auto loss: {NeuralLossKind::MeanSquaredError,
                                 NeuralLossKind::BinaryCrossEntropyWithLogits}) {
                    for (auto kind: {NeuralOptimizerKind::Sgd, NeuralOptimizerKind::AdamW}) {
                        NeuralOptimizerOptions options;
                        options.kind = kind;
                        options.weight_decay = 0.01;
                        if (kind == NeuralOptimizerKind::Sgd)
                            options.momentum = 0.5;
                        const std::vector<bool> mask{true, false, true, false, true};
                        NeuralTrainingSession baseline(initial, options, loss, mask);
                        NeuralTrainingSession candidate(initial, options, loss, mask);
                        for (unsigned step = 0; step < 3u; ++step) {
                            const double expected = baseline.train_batch(inputs, targets);
                            const double actual = Batch::TrainingAccess::train_batch(
                                candidate, inputs, targets, path, 8u);
                            ARIADNE_TESTING_EXPECT_EQUAL(bits(actual), bits(expected));
                            compare_state(candidate.export_checkpoint(), baseline.export_checkpoint());
                        }
                        auto invalid = inputs;
                        invalid.back().pop_back();
                        const auto before = candidate.export_checkpoint();
                        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                            Batch::TrainingAccess::train_batch(candidate, invalid, targets, path, 8u));
                        compare_state(candidate.export_checkpoint(), before);
                    }
                }
            }
        }
        // The odd sample has a finite prediction but an overflowing input
        // adjoint. The whole update must fail, even though adjoints are private.
        for (auto path: {Batch::BatchAffinePath::Direct, Batch::BatchAffinePath::PackedPair}) {
            NeuralTrainingSession candidate(affine(1e308, 0.0), sgd());
            const Rows inputs{{0.0}, {0.0}, {0.0}};
            const Rows targets{{0.0}, {0.0}, {2.0}};
            const auto before = candidate.export_checkpoint();
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                Batch::TrainingAccess::train_batch(candidate, inputs, targets, path, 8u));
            compare_state(candidate.export_checkpoint(), before);
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::TrainingAccess::train_batch(candidate, {}, {}, path, 8u));
            compare_state(candidate.export_checkpoint(), before);
        }
    }

    void test_managed_parallel_training_trace() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        using Rows = std::vector<std::vector<double>>;
        const NeuralNetwork network(7u, {{19u, NeuralActivation::Tanh},
                                         {3u, NeuralActivation::Softplus},
                                         {23u, NeuralActivation::Relu},
                                         {11u, NeuralActivation::Sigmoid},
                                         {9u, NeuralActivation::Identity}});
        const auto model = neural_initialize_parameters(network, 123u);
        const Batch::BatchTrainingPath direct{Batch::BatchAffinePath::Direct, 4u};
        const Batch::BatchTrainingPath packed{Batch::BatchAffinePath::PackedPair, 4u};
        const Batch::BatchTrainingPath* paths[]{nullptr, &direct, &packed};
        auto& scheduler = ThreadManager::instance();
        const auto previous_workers = scheduler.concurrency();
        ConcurrencyBudget spawn_budget(1u);
        std::vector<double> trace_storage;
        const auto compare = [&](const std::vector<double>& actual,
                                 const std::vector<double>& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual.at(i)),
                                             std::bit_cast<std::uint64_t>(expected[i]));
        };
        try {
            for (std::size_t workers: {0u, 1u}) {
                if (workers > scheduler.maximum_concurrency())
                    continue;
                scheduler.set_concurrency(workers);
                // Grow once, then shrink and reuse the exact same storage.
                for (std::size_t samples: {18u, 17u, 1u, 3u, 18u}) {
                    Rows inputs(samples, std::vector<double>(7u));
                    for (std::size_t n = 0; n < samples; ++n)
                        for (std::size_t j = 0; j < 7u; ++j)
                            inputs[n][j] = (static_cast<double>((j + 3u * n) % 17u) - 8.0) / 8.0;
                    const auto predictions = NeuralExecutionSession(model).infer_batch(inputs);
                    const auto expected = NeuralExecutionSession(model).differentiate_batch(
                        inputs, predictions, NeuralGradientReduction::Mean).parameter_gradient;
                    const auto run = [&](const Batch::BatchTrainingPath* path, std::size_t grain,
                                         std::size_t available) {
                        const auto caller = std::this_thread::get_id();
                        std::size_t calls = 0u;
                        const auto callback = [&](const Rows& actual) {
                            ++calls;
                            ARIADNE_TESTING_PROVE(std::this_thread::get_id() == caller);
                            ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), available);
                            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), predictions.size());
                            for (std::size_t n = 0; n < predictions.size(); ++n)
                                compare(actual.at(n), predictions[n]);
                            return actual;
                        };
                        const auto result = Batch::parameter_gradient_with_parallel_trace(
                            model, inputs, callback, path, scheduler, grain, 4u,
                            spawn_budget, trace_storage);
                        ARIADNE_TESTING_EXPECT_EQUAL(calls, std::size_t{1});
                        return result;
                    };
                    for (const auto* path: paths) {
                        const auto* address = trace_storage.data();
                        const auto retained = trace_storage.capacity();
                        for (std::size_t grain: {1u, 5u, 32u}) {
                            compare(run(path, grain, 1u), expected);
                            ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
                        }
                        if (retained != 0u) {
                            ARIADNE_TESTING_PROVE(trace_storage.data() == address);
                            ARIADNE_TESTING_EXPECT_EQUAL(trace_storage.capacity(), retained);
                        }
                        if (workers != 0u && samples == 17u) {
                            {
                                auto permit = spawn_budget.try_acquire();
                                ARIADNE_TESTING_PROVE(permit.has_value());
                                compare(run(path, 1u, 0u), expected);
                            }
                            auto nested = scheduler.enqueue([&] { return run(path, 1u, 1u); });
                            compare(nested.get(), expected);
                        }
                    }
                }
            }

            const auto large = affine(1e308, 0.0);
            Rows inputs(17u, {0.0});
            std::size_t calls = 0u;
            const auto zero_cotangents = [&](const Rows& predictions) {
                ++calls;
                return Rows(predictions.size(), {0.0});
            };
            for (const auto* path: paths) {
                const auto run = [&](const Ariadne::NeuralCpu::BatchCotangentFunction& callback) {
                    return Batch::parameter_gradient_with_parallel_trace(
                        large, inputs, callback, path, scheduler, 1u, 4u,
                        spawn_budget, trace_storage);
                };
                for (std::size_t failing_row: {0u, 16u}) {
                    calls = 0u;
                    inputs[failing_row][0] = 2.0;
                    ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error, run(zero_cotangents));
                    ARIADNE_TESTING_EXPECT_EQUAL(calls, std::size_t{0});
                    ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
                    inputs[failing_row][0] = 0.0;
                    compare(run(zero_cotangents), {0.0, 0.0});
                }
                ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
                    run([](const Rows&) -> Rows { throw std::runtime_error("loss failure"); }));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    run([](const Rows&) { return Rows{}; }));
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    run([](const Rows& predictions) {
                        Rows cotangents(predictions.size(), {0.0});
                        cotangents.back()[0] = 2.0;
                        return cotangents;
                    }));
                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
                compare(run(zero_cotangents), {0.0, 0.0});
            }
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::parameter_gradient_with_parallel_trace(
                    large, {}, zero_cotangents, nullptr, scheduler, 1u, 4u,
                    spawn_budget, trace_storage));
            ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                Batch::parameter_gradient_with_parallel_trace(
                    large, inputs, zero_cotangents, &packed, scheduler, 0u, 4u,
                    spawn_budget, trace_storage));
        } catch (...) {
            scheduler.set_concurrency(previous_workers);
            throw;
        }
        scheduler.set_concurrency(previous_workers);
    }

    void check_managed_ordered_parallel_reverse(
        Ariadne::NeuralCpu::Detail::BatchReversePath reverse_path) {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        using Rows = std::vector<std::vector<double>>;
        const NeuralNetwork network(7u, {{19u, NeuralActivation::Tanh},
                                         {3u, NeuralActivation::Softplus},
                                         {23u, NeuralActivation::Relu},
                                         {11u, NeuralActivation::Sigmoid},
                                         {9u, NeuralActivation::Identity}});
        const auto model = neural_initialize_parameters(network, 123u);
        const Batch::BatchTrainingPath direct{Batch::BatchAffinePath::Direct, 4u};
        const Batch::BatchTrainingPath packed{Batch::BatchAffinePath::PackedPair, 4u};
        const Batch::BatchTrainingPath* paths[]{nullptr, &direct, &packed};
        auto& scheduler = ThreadManager::instance();
        const auto previous_workers = scheduler.concurrency();
        ConcurrencyBudget spawn_budget(3u);
        std::vector<double> trace_storage;
        const auto compare = [&](const std::vector<double>& actual,
                                 const std::vector<double>& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual.at(i)),
                                             std::bit_cast<std::uint64_t>(expected[i]));
        };
        const auto run = [&](const NeuralParameterSnapshot& snapshot, const Rows& inputs,
                             const Rows& cotangents, const Batch::BatchTrainingPath* path,
                             std::size_t grain = 1u, std::size_t lanes = 4u) {
            const auto callback = [&](const Rows&) { return cotangents; };
            return Batch::parameter_gradient_with_parallel_trace(
                snapshot, inputs, callback, path, scheduler, grain, lanes,
                spawn_budget, trace_storage, reverse_path);
        };
        try {
            for (std::size_t workers: {0u, 1u, 3u}) {
                if (workers > scheduler.maximum_concurrency())
                    continue;
                scheduler.set_concurrency(workers);
                // A short final wave and a single-slot tail, as well as a
                // full wave and serial-only batches.
                for (std::size_t samples: {1u, 2u, 4u, 5u, 7u, 17u, 18u}) {
                    Rows inputs(samples, std::vector<double>(7u));
                    Rows cotangents(samples, std::vector<double>(9u));
                    for (std::size_t n = 0; n < samples; ++n) {
                        for (std::size_t j = 0; j < 7u; ++j)
                            inputs[n][j] = (static_cast<double>((j + 3u * n) % 17u) - 8.0) / 8.0;
                        for (std::size_t j = 0; j < 9u; ++j)
                            cotangents[n][j] = (static_cast<double>((j + n) % 9u) - 4.0) / 8.0;
                    }
                    const auto expected = NeuralExecutionSession(model).differentiate_batch(
                        inputs, cotangents, NeuralGradientReduction::Mean).parameter_gradient;
                    for (const auto* path: paths) {
                        for (std::size_t grain: {1u, 5u, 32u}) {
                            compare(run(model, inputs, cotangents, path, grain), expected);
                            ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{3});
                        }
                        if (workers != 0u && samples == 17u) {
                            {
                                auto permit0 = spawn_budget.try_acquire();
                                auto permit1 = spawn_budget.try_acquire();
                                auto permit2 = spawn_budget.try_acquire();
                                ARIADNE_TESTING_PROVE(permit0.has_value() && permit1.has_value() &&
                                                      permit2.has_value());
                                compare(run(model, inputs, cotangents, path), expected);
                                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{0});
                            }
                            {
                                auto permit0 = spawn_budget.try_acquire();
                                auto permit1 = spawn_budget.try_acquire();
                                ARIADNE_TESTING_PROVE(permit0.has_value() && permit1.has_value());
                                compare(run(model, inputs, cotangents, path), expected);
                                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{1});
                            }
                            if (workers == 1u) {
                                auto nested = scheduler.enqueue([&] {
                                    return run(model, inputs, cotangents, path);
                                });
                                compare(nested.get(), expected);
                            }
                        }
                    }
                }
            }

            // Explicit uneven parameter ranges and a failure in the
            // last parameter (bias) rather than the first weight.
            const NeuralParameterSnapshot uneven(
                NeuralNetwork(4u, {{1u, NeuralActivation::Identity}}),
                {0.0, 0.0, 0.0, 0.0, 0.0});
            const Rows uneven_inputs(7u, {0.0, 0.0, 0.0, 0.0});
            const Rows uneven_cotangents{{1e16}, {1.0}, {-1e16},
                                           {-0.0}, {2.0}, {-2.0}, {3.0}};
            const auto uneven_expected = NeuralExecutionSession(uneven).differentiate_batch(
                uneven_inputs, uneven_cotangents, NeuralGradientReduction::Mean).parameter_gradient;
            compare(run(uneven, uneven_inputs, uneven_cotangents, nullptr), uneven_expected);
            auto overflow_cotangents = uneven_cotangents;
            overflow_cotangents[0][0] = 1e308;
            overflow_cotangents[1][0] = 1e308;
            overflow_cotangents[2][0] = -1e308;
            ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                run(uneven, uneven_inputs, overflow_cotangents, nullptr));
            ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{3});
            compare(run(uneven, uneven_inputs, uneven_cotangents, nullptr), uneven_expected);

            // Numerical contract: each derivative is rounded before
            // reduction; every parameter receives the original sample
            // order even across wave boundaries. Use independent VJP
            // reference results as well as adversarial exact expectations.
            const auto zero = affine(0.0, 0.0);
            const double eps = std::ldexp(1.0, -27);
            const auto large = affine(1e308, 0.0);
            for (const auto* path: paths) {
                compare(run(zero, {{1.0}, {1.0 + eps}}, {{-1.0}, {1.0 - eps}}, path),
                        {0.0, -eps / 2.0});
                compare(run(zero, {{1.0}, {1.0}, {1.0}}, {{1e16}, {1.0}, {-1e16}}, path),
                        {0.0, 0.0});
                compare(run(zero, {{1.0}, {1.0}, {1.0}}, {{-0.0}, {-0.0}, {-0.0}}, path),
                        {0.0, 0.0});
                // Product overflow cannot be hidden by a preceding
                // negative contribution or a later cancellation.
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    run(zero, {{1e308}, {1e308}}, {{-1.0}, {2.0}}, path));
                // Weight reduction overflow and bias reduction overflow
                // with individually finite sample derivatives. Mean
                // division or a later opposite contribution cannot rescue.
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    run(zero, {{1e308}, {1e308}, {1e308}}, {{1.0}, {1.0}, {-1.0}}, path));
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    run(zero, {{0.0}, {0.0}, {0.0}}, {{1e308}, {1e308}, {-1e308}}, path));
                // Even unreturned input adjoints must be checked, from
                // both a caller slot and a child slot.
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    run(large, {{0.0}, {0.0}, {0.0}}, {{2.0}, {0.0}, {0.0}}, path));
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    run(large, {{0.0}, {0.0}, {0.0}}, {{0.0}, {2.0}, {0.0}}, path));
                ARIADNE_TESTING_EXPECT_EQUAL(spawn_budget.available(), std::size_t{3});
                compare(run(zero, {{2.0}, {2.0}, {2.0}}, {{3.0}, {3.0}, {3.0}}, path),
                        {6.0, 3.0});
            }
        } catch (...) {
            scheduler.set_concurrency(previous_workers);
            throw;
        }
        scheduler.set_concurrency(previous_workers);
    }

    void test_managed_ordered_parallel_reverse() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        check_managed_ordered_parallel_reverse(Batch::BatchReversePath::OrderedSampleWaves);
        check_managed_ordered_parallel_reverse(Batch::BatchReversePath::OrderedParameterWaves);
        auto& scheduler = ThreadManager::instance();
        ConcurrencyBudget spawn_budget(1u);
        std::vector<double> trace_storage;
        const auto callback = [](const std::vector<std::vector<double>>& rows) { return rows; };
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            Batch::parameter_gradient_with_parallel_trace(
                affine(), {{1.0}}, callback, nullptr, scheduler, 1u, 2u,
                spawn_budget, trace_storage, static_cast<Batch::BatchReversePath>(-1)));
    }

    void test_managed_dispatch_screen_calibration() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        const auto check = [this](const Batch::ManagedDispatchCalibration& calibration,
                              bool training, std::size_t samples, std::size_t parameters,
                              std::size_t available_lanes, std::size_t expected_lanes,
                              Batch::BatchReversePath expected_reverse) {
            const auto selected = Batch::select_managed_dispatch(
                calibration, training, samples, parameters, available_lanes);
            ARIADNE_TESTING_EXPECT_EQUAL(selected.lanes, expected_lanes);
            ARIADNE_TESTING_PROVE(selected.reverse_path == expected_reverse);
        };
        const auto serial = Batch::BatchReversePath::Serial;
        const auto waves = Batch::BatchReversePath::OrderedParameterWaves;
        const auto& m3 = Batch::m3_screen_calibration;
        const auto& xeon = Batch::xeon_screen_calibration;
        for (const auto* calibration: {&m3, &xeon}) {
            for (bool training: {false, true}) {
                check(*calibration, training, 0u, 100000u, 21u, 1u, serial);
                check(*calibration, training, 1u, 100000u, 21u, 1u, serial);
                check(*calibration, training, 256u, 100000u, 0u, 1u, serial);
                check(*calibration, training, 256u, 100000u, 1u, 1u, serial);
            }
        }
        check(m3, false, 63u, 100000u, 9u, 1u, serial);
        check(m3, false, 64u, 99999u, 9u, 1u, serial);
        check(m3, false, 64u, 100000u, 3u, 1u, serial);
        check(m3, false, 64u, 100000u, 9u, 4u, serial);
        check(m3, true, 63u, 100000u, 9u, 1u, serial);
        check(m3, true, 64u, 99999u, 9u, 1u, serial);
        check(m3, true, 64u, 100000u, 3u, 1u, serial);
        check(m3, true, 64u, 100000u, 4u, 4u, waves);
        check(xeon, false, 63u, 30000u, 21u, 1u, serial);
        check(xeon, false, 64u, 29999u, 21u, 1u, serial);
        check(xeon, false, 64u, 4000u, 21u, 1u, serial);
        check(xeon, false, 64u, 30000u, 21u, 4u, serial);
        check(xeon, false, 64u, 99999u, 21u, 4u, serial);
        check(xeon, false, 64u, 100000u, 7u, 4u, serial);
        check(xeon, false, 64u, 100000u, 21u, 8u, serial);
        check(xeon, true, 64u, 566800u, 21u, 1u, serial);
        check(xeon, true, 255u, 100000u, 21u, 1u, serial);
        check(xeon, true, 256u, 99999u, 21u, 1u, serial);
        check(xeon, true, 256u, 100000u, 7u, 1u, serial);
        check(xeon, true, 256u, 100000u, 21u, 1u, serial);
        check(xeon, true, 4096u, 566800u, 21u, 1u, serial);
        // Eligibility is also constrained by independent sample count,
        // even for a hypothetical calibration with a very small grain.
        const Batch::ManagedDispatchCalibration small{
            {1u, 1u, 4u}, {1u, 1u, 8u}, {1u, 1u, 8u}};
        check(small, false, 2u, 100000u, 21u, 1u, serial);
        check(small, true, 4u, 100000u, 21u, 1u, serial);
        const Batch::ManagedDispatchCalibration disabled{
            {1u, 1u, 1u}, {1u, 1u, 0u}, {1u, 1u, 1u}};
        check(disabled, false, 256u, 100000u, 21u, 1u, serial);
        check(disabled, true, 256u, 100000u, 21u, 1u, serial);
    }

    void test_public_parallel_context() {
        using Rows = std::vector<std::vector<double>>;
        const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
        const auto compare = [this, &bits](const std::vector<double>& actual,
                                          const std::vector<double>& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t p = 0u; p < expected.size(); ++p)
                ARIADNE_TESTING_EXPECT_EQUAL(bits(actual.at(p)), bits(expected[p]));
        };
        const auto compare_state = [this, &compare](const NeuralTrainingCheckpoint& actual,
                                                  const NeuralTrainingCheckpoint& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.steps, expected.steps);
            ARIADNE_TESTING_PROVE(actual.trainable_layers == expected.trainable_layers);
            compare(actual.snapshot.values(), expected.snapshot.values());
            compare(actual.first_moment, expected.first_moment);
            compare(actual.second_moment, expected.second_moment);
        };
        // One workload crosses both reference inference thresholds and the
        // M3 training threshold. Smaller batches exercise the true serial path.
        const NeuralNetwork network(3u, {{320u, NeuralActivation::Tanh},
                                         {320u, NeuralActivation::Softplus},
                                         {2u, NeuralActivation::Identity}});
        const auto model = neural_initialize_parameters(network, 123u);
        const NeuralExecutionSession execution(model);
        auto& scheduler = ThreadManager::instance();
        const auto previous_workers = scheduler.concurrency();
        ConcurrencyBudget budget(3u);
        try {
            scheduler.set_concurrency(std::min(std::size_t{3}, scheduler.maximum_concurrency()));
            for (auto profile: {NeuralCpuParallelProfile::M3Reference,
                                NeuralCpuParallelProfile::XeonReference}) {
                const NeuralCpuParallelContext context{scheduler, budget, 4u, profile};
                NeuralOptimizerOptions options;
                options.kind = NeuralOptimizerKind::AdamW;
                const std::vector<bool> mask{true, false, true};
                NeuralTrainingSession baseline(model, options, NeuralLossKind::MeanSquaredError, mask);
                NeuralTrainingSession candidate(model, options, NeuralLossKind::MeanSquaredError, mask);
                for (std::size_t samples: {1u, 64u, 65u}) {
                    Rows inputs(samples, {0.25, -0.5, 0.75});
                    for (std::size_t n = 0u; n < samples; ++n)
                        inputs[n][0] = static_cast<double>(n % 11u) / 16.0;
                    const Rows targets(samples, {0.125, -0.25});
                    const auto reference = execution.infer_batch(inputs);
                    const auto predictions = execution.infer_batch_with_context(inputs, context);
                    ARIADNE_TESTING_EXPECT_EQUAL(predictions.size(), reference.size());
                    for (std::size_t n = 0u; n < reference.size(); ++n)
                        compare(predictions.at(n), reference[n]);
                    const auto before = candidate.export_checkpoint();
                    ARIADNE_TESTING_EXPECT_EQUAL(bits(candidate.loss_batch_with_context(inputs, targets, context)),
                                                 bits(baseline.loss_batch(inputs, targets)));
                    compare_state(candidate.export_checkpoint(), before);
                    const auto expected = baseline.train_batch(inputs, targets);
                    const auto actual = candidate.train_batch_with_context(inputs, targets, context);
                    ARIADNE_TESTING_EXPECT_EQUAL(bits(actual), bits(expected));
                    compare_state(candidate.export_checkpoint(), baseline.export_checkpoint());
                    ARIADNE_TESTING_EXPECT_EQUAL(budget.available(), std::size_t{3});
                }
                // Exhaust all shared permits without changing scheduler settings.
                {
                    auto p1 = budget.try_acquire();
                    auto p2 = budget.try_acquire();
                    auto p3 = budget.try_acquire();
                    ARIADNE_TESTING_PROVE(p1.has_value() && p2.has_value() && p3.has_value());
                    const Rows inputs(64u, {0.25, -0.5, 0.75});
                    const Rows targets(64u, {0.125, -0.25});
                    const auto reference = execution.infer_batch(inputs);
                    const auto predictions = NeuralCpu::infer_batch_with_context(model, inputs, context);
                    ARIADNE_TESTING_EXPECT_EQUAL(predictions.size(), reference.size());
                    for (std::size_t n = 0u; n < reference.size(); ++n)
                        compare(predictions.at(n), reference[n]);
                    ARIADNE_TESTING_EXPECT_EQUAL(bits(candidate.train_batch_with_context(inputs, targets, context)),
                                                 bits(baseline.train_batch(inputs, targets)));
                    compare_state(candidate.export_checkpoint(), baseline.export_checkpoint());
                    ARIADNE_TESTING_EXPECT_EQUAL(budget.available(), std::size_t{0});
                }
                ARIADNE_TESTING_EXPECT_EQUAL(budget.available(), std::size_t{3});
                ARIADNE_TESTING_PROVE(execution.infer_batch_with_context({}, context).empty());
                const auto before = candidate.export_checkpoint();
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    candidate.train_batch_with_context({{0.25}}, {{0.125, -0.25}}, context));
                compare_state(candidate.export_checkpoint(), before);
                NeuralTrainingSession failing(affine(1e308, 0.0), sgd());
                const auto before_failure = failing.export_checkpoint();
                ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                    failing.train_batch_with_context({{2.0}}, {{0.0}}, context));
                compare_state(failing.export_checkpoint(), before_failure);
            }
            const NeuralCpuParallelContext invalid_profile{
                scheduler, budget, 4u, static_cast<NeuralCpuParallelProfile>(77)};
            const NeuralCpuParallelContext invalid_limit{
                scheduler, budget, 0u, NeuralCpuParallelProfile::M3Reference};
            NeuralTrainingSession candidate(model, sgd());
            const auto before = candidate.export_checkpoint();
            for (const auto* invalid: {&invalid_profile, &invalid_limit}) {
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    execution.infer_batch_with_context({}, *invalid));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    candidate.train_batch_with_context({{0.25, -0.5, 0.75}}, {{0.125, -0.25}}, *invalid));
                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                    candidate.loss_batch_with_context({{0.25, -0.5, 0.75}}, {{0.125, -0.25}}, *invalid));
            }
            compare_state(candidate.export_checkpoint(), before);
            ARIADNE_TESTING_EXPECT_EQUAL(budget.available(), std::size_t{3});
        } catch (...) {
            scheduler.set_concurrency(previous_workers);
            throw;
        }
        scheduler.set_concurrency(previous_workers);
    }

    void test_calibrated_dispatch_transaction() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        using Rows = std::vector<std::vector<double>>;
        const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
        const auto compare = [this, &bits](const std::vector<double>& actual,
                                          const std::vector<double>& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t p = 0u; p < expected.size(); ++p)
                ARIADNE_TESTING_EXPECT_EQUAL(bits(actual.at(p)), bits(expected[p]));
        };
        const auto compare_state = [this, &compare](const NeuralTrainingCheckpoint& actual,
                                                  const NeuralTrainingCheckpoint& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.steps, expected.steps);
            ARIADNE_TESTING_PROVE(actual.trainable_layers == expected.trainable_layers);
            compare(actual.snapshot.values(), expected.snapshot.values());
            compare(actual.first_moment, expected.first_moment);
            compare(actual.second_moment, expected.second_moment);
        };
        const Batch::ManagedDispatchCalibration calibration{
            {2u, 1u, 2u}, {8u, 1u, 4u}, {3u, 1u, 2u}};
        const NeuralNetwork network(3u, {{5u, NeuralActivation::Tanh},
                                         {7u, NeuralActivation::Softplus},
                                         {2u, NeuralActivation::Identity}});
        const auto model = neural_initialize_parameters(network, 123u);
        const Batch::BatchTrainingPath direct{Batch::BatchAffinePath::Direct, 4u};
        const Batch::BatchTrainingPath packed{Batch::BatchAffinePath::PackedPair, 4u};
        const Batch::BatchTrainingPath* paths[]{nullptr, &direct, &packed};
        auto& scheduler = ThreadManager::instance();
        const auto previous_workers = scheduler.concurrency();
        ConcurrencyBudget budget(1u);
        try {
            for (std::size_t workers: {0u, 1u}) {
                if (workers > scheduler.maximum_concurrency())
                    continue;
                scheduler.set_concurrency(workers);
                const Batch::ManagedBatchTraining managed{
                    scheduler, 1u, 2u, budget, Batch::BatchReversePath::OrderedSampleWaves};
                for (const auto* path: paths) {
                    NeuralOptimizerOptions options;
                    options.kind = NeuralOptimizerKind::AdamW;
                    const std::vector<bool> mask{true, false, true};
                    NeuralTrainingSession baseline(model, options, NeuralLossKind::MeanSquaredError, mask);
                    NeuralTrainingSession candidate(model, options, NeuralLossKind::MeanSquaredError, mask);
                    for (std::size_t samples: {1u, 2u, 3u, 9u}) {
                        const Rows inputs(samples, {0.25, -0.5, 0.75});
                        const Rows targets(samples, {0.125, -0.25});
                        for (bool exhaust: {false, true}) {
                            std::optional<ConcurrencyBudget::Permit> reservation;
                            if (exhaust) {
                                reservation = budget.try_acquire();
                                ARIADNE_TESTING_PROVE(reservation.has_value());
                            }
                            const bool can_spawn = scheduler.concurrency() != 0u && !exhaust;
                            const auto forward_choice = Batch::select_managed_dispatch(
                                calibration, false, network, samples, managed);
                            const auto training_choice = Batch::select_managed_dispatch(
                                calibration, true, network, samples, managed);
                            ARIADNE_TESTING_EXPECT_EQUAL(forward_choice.lanes,
                                can_spawn && samples >= 2u ? std::size_t{2} : std::size_t{1});
                            ARIADNE_TESTING_EXPECT_EQUAL(training_choice.lanes,
                                can_spawn && samples >= 3u ? std::size_t{2} : std::size_t{1});
                            Batch::ManagedDispatchChoice reported_forward;
                            const auto predictions = Batch::infer_batch_calibrated(
                                model, inputs, path, managed, calibration, &reported_forward);
                            ARIADNE_TESTING_EXPECT_EQUAL(reported_forward.lanes, forward_choice.lanes);
                            ARIADNE_TESTING_PROVE(reported_forward.reverse_path == forward_choice.reverse_path);
                            const auto reference = Batch::infer_batch_sample_major(model, inputs);
                            ARIADNE_TESTING_EXPECT_EQUAL(predictions.size(), reference.size());
                            const auto unreported = Batch::infer_batch_calibrated(
                                model, inputs, path, managed, calibration);
                            for (std::size_t n = 0u; n < reference.size(); ++n) {
                                compare(predictions.at(n), reference[n]);
                                compare(unreported.at(n), reference[n]);
                            }
                            const auto before = candidate.export_checkpoint();
                            const auto trace_address = Batch::TrainingAccess::retained_trace_address(candidate);
                            Batch::ManagedDispatchChoice reported_loss;
                            ARIADNE_TESTING_EXPECT_EQUAL(bits(Batch::TrainingAccess::loss_batch_calibrated(
                                candidate, inputs, targets, path, managed, calibration, &reported_loss)),
                                bits(Batch::TrainingAccess::loss_batch_sample_major(baseline, inputs, targets)));
                            ARIADNE_TESTING_EXPECT_EQUAL(reported_loss.lanes, forward_choice.lanes);
                            ARIADNE_TESTING_PROVE(reported_loss.reverse_path == forward_choice.reverse_path);
                            compare_state(candidate.export_checkpoint(), before);
                            ARIADNE_TESTING_PROVE(trace_address ==
                                Batch::TrainingAccess::retained_trace_address(candidate));
                            Batch::TrainingPhaseTimings timings;
                            timings.split_reverse_waves = true;
                            const auto expected = Batch::TrainingAccess::train_batch_sample_major(
                                baseline, inputs, targets);
                            Batch::ManagedDispatchChoice reported_training;
                            const auto actual = Batch::TrainingAccess::train_batch_calibrated(
                                candidate, inputs, targets, path, managed, calibration, &timings, &reported_training);
                            ARIADNE_TESTING_EXPECT_EQUAL(reported_training.lanes, training_choice.lanes);
                            ARIADNE_TESTING_PROVE(reported_training.reverse_path == training_choice.reverse_path);
                            ARIADNE_TESTING_EXPECT_EQUAL(bits(actual), bits(expected));
                            compare_state(candidate.export_checkpoint(), baseline.export_checkpoint());
                            ARIADNE_TESTING_EXPECT_EQUAL(timings.reverse_wave_batches,
                                can_spawn && samples >= 3u ? std::uint64_t{1} : std::uint64_t{0});
                            ARIADNE_TESTING_EXPECT_EQUAL(budget.available(),
                                exhaust ? std::size_t{0} : std::size_t{1});
                        }
                    }
                    NeuralTrainingSession failing(affine(1e308, 0.0), sgd());
                    const auto before_failure = failing.export_checkpoint();
                    ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                        Batch::TrainingAccess::train_batch_calibrated(
                            failing, {{0.0}, {0.0}, {2.0}}, {{0.0}, {0.0}, {0.0}},
                            path, managed, calibration));
                    compare_state(failing.export_checkpoint(), before_failure);
                    ARIADNE_TESTING_EXPECT_EQUAL(budget.available(), std::size_t{1});
                }
                const Batch::ManagedBatchTraining invalid_grain{scheduler, 0u, 2u, budget};
                const Batch::ManagedBatchTraining invalid_limit{scheduler, 1u, 0u, budget};
                for (const auto* invalid: {&invalid_grain, &invalid_limit}) {
                    ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                        Batch::select_managed_dispatch(calibration, false, network, 1u, *invalid));
                }
            }
        } catch (...) {
            scheduler.set_concurrency(previous_workers);
            throw;
        }
        scheduler.set_concurrency(previous_workers);
    }

    void test_managed_training_transaction() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        using Rows = std::vector<std::vector<double>>;
        const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
        const auto compare = [&](const std::vector<double>& actual,
                                 const std::vector<double>& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t p = 0; p < expected.size(); ++p)
                ARIADNE_TESTING_EXPECT_EQUAL(bits(actual.at(p)), bits(expected[p]));
        };
        const auto compare_state = [&](const NeuralTrainingCheckpoint& actual,
                                       const NeuralTrainingCheckpoint& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.steps, expected.steps);
            ARIADNE_TESTING_PROVE(actual.trainable_layers == expected.trainable_layers);
            compare(actual.snapshot.values(), expected.snapshot.values());
            compare(actual.first_moment, expected.first_moment);
            compare(actual.second_moment, expected.second_moment);
        };
        const NeuralNetwork network(7u, {{33u, NeuralActivation::Tanh},
                                         {5u, NeuralActivation::Softplus},
                                         {9u, NeuralActivation::Identity}});
        const auto initial = neural_initialize_parameters(network, 123u);
        const Batch::BatchTrainingPath direct{Batch::BatchAffinePath::Direct, 4u};
        const Batch::BatchTrainingPath packed{Batch::BatchAffinePath::PackedPair, 4u};
        const Batch::BatchTrainingPath* paths[]{nullptr, &direct, &packed};
        auto& scheduler = ThreadManager::instance();
        const auto previous_workers = scheduler.concurrency();
        ConcurrencyBudget budget(1u);
        try {
            scheduler.set_concurrency(std::min(std::size_t{1}, scheduler.maximum_concurrency()));
            for (auto reverse: {Batch::BatchReversePath::Serial,
                               Batch::BatchReversePath::OrderedSampleWaves,
                               Batch::BatchReversePath::OrderedParameterWaves}) {
                const Batch::ManagedBatchTraining managed{scheduler, 1u, 2u, budget, reverse};
                for (const auto* path: paths) {
                    const auto train = [&](NeuralTrainingSession& session, const Rows& inputs,
                                           const Rows& targets) {
                        return Batch::TrainingAccess::train_batch_managed(
                            session, inputs, targets, path, managed);
                    };
                    for (auto loss: {NeuralLossKind::MeanSquaredError,
                                     NeuralLossKind::BinaryCrossEntropyWithLogits}) {
                        for (auto kind: {NeuralOptimizerKind::Sgd, NeuralOptimizerKind::AdamW}) {
                            NeuralOptimizerOptions options;
                            options.kind = kind;
                            options.weight_decay = 0.01;
                            if (kind == NeuralOptimizerKind::Sgd)
                                options.momentum = 0.5;
                            const std::vector<bool> mask{true, false, true};
                            NeuralTrainingSession baseline(initial, options, loss, mask);
                            NeuralTrainingSession candidate(initial, options, loss, mask);
                            for (std::size_t samples: {17u, 8u, 1u, 17u}) {
                                Rows inputs(samples, std::vector<double>(7u));
                                Rows targets(samples, std::vector<double>(9u));
                                for (std::size_t n = 0; n < samples; ++n) {
                                    for (std::size_t j = 0; j < 7u; ++j)
                                        inputs[n][j] = (static_cast<double>((j + n) % 13u) - 6.0) / 8.0;
                                    for (std::size_t j = 0; j < 9u; ++j)
                                        targets[n][j] = static_cast<double>((j + n) % 5u) / 4.0;
                                }
                                const auto before_loss = candidate.export_checkpoint();
                                const auto address = Batch::TrainingAccess::retained_trace_address(candidate);
                                const auto trace_capacity_before_loss = Batch::TrainingAccess::retained_trace_capacity(candidate);
                                ARIADNE_TESTING_EXPECT_EQUAL(
                                    bits(Batch::TrainingAccess::loss_batch_managed(
                                        candidate, inputs, targets, path, managed)),
                                    bits(Batch::TrainingAccess::loss_batch_sample_major(
                                        baseline, inputs, targets)));
                                compare_state(candidate.export_checkpoint(), before_loss);
                                ARIADNE_TESTING_PROVE(address ==
                                    Batch::TrainingAccess::retained_trace_address(candidate));
                                ARIADNE_TESTING_EXPECT_EQUAL(trace_capacity_before_loss,
                                    Batch::TrainingAccess::retained_trace_capacity(candidate));
                                const auto expected = Batch::TrainingAccess::train_batch_sample_major(
                                    baseline, inputs, targets);
                                Batch::TrainingPhaseTimings timings;
                                // Cover coarse-only timing as well as nested diagnostics.
                                timings.split_reverse_waves = samples != 8u;
                                const auto actual = Batch::TrainingAccess::train_batch_managed(
                                    candidate, inputs, targets, path, managed, &timings);
                                ARIADNE_TESTING_EXPECT_EQUAL(bits(actual), bits(expected));
                                compare_state(candidate.export_checkpoint(), baseline.export_checkpoint());
                                ARIADNE_TESTING_EXPECT_EQUAL(budget.available(), std::size_t{1});
                                const bool has_waves = timings.split_reverse_waves &&
                                    reverse != Batch::BatchReversePath::Serial &&
                                    scheduler.concurrency() != 0u && samples > 1u;
                                ARIADNE_TESTING_EXPECT_EQUAL(timings.reverse_wave_batches,
                                    has_waves ? std::uint64_t{1} : std::uint64_t{0});
                                ARIADNE_TESTING_EXPECT_EQUAL(timings.reverse_wave_samples,
                                    has_waves ? static_cast<std::uint64_t>(samples) : std::uint64_t{0});
                                ARIADNE_TESTING_EXPECT_EQUAL(timings.reverse_wave_count,
                                    has_waves ? static_cast<std::uint64_t>((samples + 1u) / 2u)
                                              : std::uint64_t{0});
                                ARIADNE_TESTING_PROVE(timings.reverse_wave_setup_ns +
                                    timings.reverse_wave_produce_join_ns +
                                    timings.reverse_wave_reduce_join_ns <= timings.reverse_sweep_ns);
                                auto invalid = inputs;
                                invalid.back().pop_back();
                                const auto before = candidate.export_checkpoint();
                                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                    train(candidate, invalid, targets));
                                ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
                                    train(candidate, inputs, Rows{}));
                                compare_state(candidate.export_checkpoint(), before);
                            }
                        }
                    }

                    // Test finite loss but a nonfinite derivative in a
                    // frozen layer, and a finite derivative sum overflow.
                    const NeuralNetwork two_layers(1u, {{1u, NeuralActivation::Identity},
                                                         {1u, NeuralActivation::Identity}});
                    for (bool frozen_first: {true, false}) {
                        const std::vector<double> params = frozen_first
                            ? std::vector<double>{0.0, 0.0, 1.0, 0.0}
                            : std::vector<double>{1.0, 0.0, 0.0, 0.0};
                        NeuralTrainingSession frozen(NeuralParameterSnapshot(two_layers, params),
                            sgd(), NeuralLossKind::MeanSquaredError, {!frozen_first, frozen_first});
                        (void)train(frozen, {{0.0}, {0.0}}, {{0.0}, {0.0}});
                        const auto before = frozen.export_checkpoint();
                        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                            train(frozen, {{0.0}, {1e308}}, {{0.0}, {-2.0}}));
                        compare_state(frozen.export_checkpoint(), before);
                        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                            train(frozen, {{1e308}, {1e308}}, {{-1.0}, {-1.0}}));
                        compare_state(frozen.export_checkpoint(), before);
                        (void)train(frozen, {{0.0}, {0.0}}, {{0.0}, {0.0}});
                        ARIADNE_TESTING_EXPECT_EQUAL(frozen.steps(), before.steps + 1u);
                    }

                    NeuralTrainingSession overflow(affine(1e308, 0.0), sgd());
                    const auto before_forward = overflow.export_checkpoint();
                    ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                        train(overflow, {{0.0}, {2.0}}, {{0.0}, {0.0}}));
                    compare_state(overflow.export_checkpoint(), before_forward);
                    NeuralTrainingSession loss_failure(affine(0.0, 0.0), sgd());
                    const auto before_loss = loss_failure.export_checkpoint();
                    ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                        train(loss_failure, {{0.0}, {0.0}}, {{0.0}, {1e308}}));
                    compare_state(loss_failure.export_checkpoint(), before_loss);
                    // The gradients and loss are finite; only AdamW's
                    // second moment or SGD's parameter update overflows.
                    for (auto kind: {NeuralOptimizerKind::Sgd, NeuralOptimizerKind::AdamW}) {
                        NeuralOptimizerOptions options;
                        options.kind = kind;
                        options.learning_rate = kind == NeuralOptimizerKind::Sgd ? 1e308 : 0.01;
                        NeuralTrainingSession optimizer(affine(0.0, 0.0), options);
                        (void)train(optimizer, {{0.0}, {0.0}}, {{0.0}, {0.0}});
                        const auto before = optimizer.export_checkpoint();
                        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error,
                            train(optimizer, {{1e200}, {1e200}}, {{-1.0}, {-1.0}}));
                        compare_state(optimizer.export_checkpoint(), before);
                        (void)train(optimizer, {{0.0}, {0.0}}, {{0.0}, {0.0}});
                        ARIADNE_TESTING_EXPECT_EQUAL(optimizer.steps(), before.steps + 1u);
                    }
                    ARIADNE_TESTING_EXPECT_EQUAL(budget.available(), std::size_t{1});
                    // Admission exhaustion must keep the actual optimizer
                    // transaction correct, not just its gradient helper.
                    {
                        auto permit = budget.try_acquire();
                        ARIADNE_TESTING_PROVE(permit.has_value());
                        NeuralTrainingSession fallback(initial, sgd()), baseline(initial, sgd());
                        const Rows inputs(3u, std::vector<double>(7u, 0.5));
                        const Rows targets(3u, std::vector<double>(9u, 0.25));
                        ARIADNE_TESTING_EXPECT_EQUAL(bits(train(fallback, inputs, targets)),
                            bits(Batch::TrainingAccess::train_batch_sample_major(
                                baseline, inputs, targets)));
                        compare_state(fallback.export_checkpoint(), baseline.export_checkpoint());
                        ARIADNE_TESTING_EXPECT_EQUAL(budget.available(), std::size_t{0});
                    }
                }
            }
        } catch (...) {
            scheduler.set_concurrency(previous_workers);
            throw;
        }
        scheduler.set_concurrency(previous_workers);
    }

    void test_production_training_dispatch() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        const NeuralNetwork network(7u, {{33u, NeuralActivation::Tanh},
                                        {65u, NeuralActivation::Relu},
                                        {9u, NeuralActivation::Identity}});
        const auto initial = neural_initialize_parameters(network, 123u);
        const auto compare = [this](const std::vector<double>& actual,
                                const std::vector<double>& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual.at(i)),
                                             std::bit_cast<std::uint64_t>(expected[i]));
        };
        NeuralOptimizerOptions options;
        options.kind = NeuralOptimizerKind::AdamW;
        NeuralTrainingSession baseline(initial, options), candidate(initial, options);
        // Alternate eligible and ineligible batches on a single evolving
        // snapshot, so no path may retain stale packed weights.
        for (std::size_t batch: {7u, 8u, 9u, 10u, 8u}) {
            std::vector<std::vector<double>> inputs(batch, std::vector<double>(7u));
            std::vector<std::vector<double>> targets(batch, std::vector<double>(9u));
            for (std::size_t n = 0; n < batch; ++n) {
                for (std::size_t k = 0; k < 7u; ++k)
                    inputs[n][k] = (static_cast<double>((k + n) % 13u) - 6.0) / 8.0;
                for (std::size_t j = 0; j < 9u; ++j)
                    targets[n][j] = static_cast<double>((n + j) % 7u) / 8.0;
            }
            const auto expected_loss = Batch::TrainingAccess::train_batch_sample_major(baseline, inputs, targets);
            const auto actual_loss = candidate.train_batch(inputs, targets);
            ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual_loss),
                                         std::bit_cast<std::uint64_t>(expected_loss));
            const auto expected = baseline.export_checkpoint();
            const auto actual = candidate.export_checkpoint();
            ARIADNE_TESTING_EXPECT_EQUAL(actual.steps, expected.steps);
            compare(actual.snapshot.values(), expected.snapshot.values());
            compare(actual.first_moment, expected.first_moment);
            compare(actual.second_moment, expected.second_moment);
        }
    }


    void test_reusable_training_trace_lifetime() {
        namespace Detail = Ariadne::NeuralCpu::Detail;
        const NeuralNetwork network(2u, {{33u, NeuralActivation::Softplus},
                                         {35u, NeuralActivation::Relu},
                                         {1u, NeuralActivation::Identity}});
        const auto initial = neural_initialize_parameters(network, 123u);
        NeuralOptimizerOptions options;
        options.kind = NeuralOptimizerKind::AdamW;
        NeuralTrainingSession warm(initial, options);
        const auto compare_bits = [this](const std::vector<double>& a,
                                         const std::vector<double>& b) {
            ARIADNE_TESTING_EXPECT_EQUAL(a.size(), b.size());
            for (std::size_t i = 0; i < a.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(a.at(i)),
                                             std::bit_cast<std::uint64_t>(b.at(i)));
        };
        const auto compare_state = [&](const NeuralTrainingCheckpoint& a,
                                       const NeuralTrainingCheckpoint& b) {
            ARIADNE_TESTING_EXPECT_EQUAL(a.steps, b.steps);
            compare_bits(a.snapshot.values(), b.snapshot.values());
            compare_bits(a.first_moment, b.first_moment);
            compare_bits(a.second_moment, b.second_moment);
        };
        const auto run = [&](std::size_t count, bool candidate, double value) {
            const std::vector<std::vector<double>> inputs(count, {value, -value});
            const std::vector<std::vector<double>> targets(count, {0.5});
            NeuralTrainingSession cold(warm.export_checkpoint());
            ARIADNE_TESTING_EXPECT_EQUAL(Detail::TrainingAccess::retained_trace_capacity(cold),
                                         std::size_t{0});
            const auto update = [&](NeuralTrainingSession& session) {
                return candidate ? session.train_batch(inputs, targets)
                    : Detail::TrainingAccess::train_batch_sample_major(session, inputs, targets);
            };
            const auto a = update(warm);
            const auto b = update(cold);
            ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(a),
                                         std::bit_cast<std::uint64_t>(b));
            compare_state(warm.export_checkpoint(), cold.export_checkpoint());
        };
        run(16u, true, 0.25);
        const auto retained_trace_values = Detail::TrainingAccess::retained_trace_capacity(warm);
        const auto* address = Detail::TrainingAccess::retained_trace_address(warm);
        ARIADNE_TESTING_PROVE(retained_trace_values >= 16u * (2u * 33u + 35u + 1u));
        run(5u, false, -0.5);
        run(16u, true, 0.75);
        ARIADNE_TESTING_EXPECT_EQUAL(Detail::TrainingAccess::retained_trace_capacity(warm), retained_trace_values);
        ARIADNE_TESTING_PROVE(Detail::TrainingAccess::retained_trace_address(warm) == address);

        const auto before = warm.export_checkpoint();
        // Finite labels with an overflowing squared loss: failure after
        // trace production, followed by a fresh successful overwrite.
        const std::vector<std::vector<double>> inputs(16u, {0.25, -0.25});
        const std::vector<std::vector<double>> targets(16u, {1e308});
        ARIADNE_TESTING_EXPECT_THROWS(std::overflow_error, warm.train_batch(inputs, targets));
        compare_state(before, warm.export_checkpoint());
        run(16u, false, -0.25);
        ARIADNE_TESTING_PROVE(Detail::TrainingAccess::retained_trace_address(warm) == address);

        NeuralTrainingSession copied(warm);
        ARIADNE_TESTING_EXPECT_EQUAL(Detail::TrainingAccess::retained_trace_capacity(copied),
                                     std::size_t{0});
        compare_state(copied.export_checkpoint(), warm.export_checkpoint());
        (void)copied.train_batch(inputs, std::vector<std::vector<double>>(16u, {0.5}));
        ARIADNE_TESTING_PROVE(Detail::TrainingAccess::retained_trace_address(copied) != address);
        copied = warm;
        ARIADNE_TESTING_EXPECT_EQUAL(Detail::TrainingAccess::retained_trace_capacity(copied),
                                     std::size_t{0});
        compare_state(copied.export_checkpoint(), warm.export_checkpoint());

        NeuralTrainingSession moved(std::move(warm));
        ARIADNE_TESTING_PROVE(Detail::TrainingAccess::retained_trace_address(moved) == address);
        compare_state(moved.export_checkpoint(), copied.export_checkpoint());
        warm = std::move(moved);
        ARIADNE_TESTING_PROVE(Detail::TrainingAccess::retained_trace_address(warm) == address);
        compare_state(warm.export_checkpoint(), copied.export_checkpoint());
        (void)warm.loss_batch(inputs, std::vector<std::vector<double>>(16u, {0.5}));
        ARIADNE_TESTING_PROVE(Detail::TrainingAccess::retained_trace_address(warm) == address);
        warm = NeuralTrainingSession(initial, options);
        ARIADNE_TESTING_EXPECT_EQUAL(Detail::TrainingAccess::retained_trace_capacity(warm),
                                     std::size_t{0});
        ARIADNE_TESTING_EXPECT_EQUAL(warm.steps(), std::size_t{0});
    }

    void test_multi_epoch_candidate_training() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        const NeuralNetwork network(7u, {{33u, NeuralActivation::Tanh},
                                         {65u, NeuralActivation::Relu},
                                         {9u, NeuralActivation::Identity}});
        const auto initial = neural_initialize_parameters(network, 321u);
        NeuralOptimizerOptions options;
        options.kind = NeuralOptimizerKind::AdamW;
        NeuralTrainingSession baseline(initial, options), candidate(initial, options);
        std::vector<std::vector<double>> inputs(67u, std::vector<double>(7u));
        std::vector<std::vector<double>> targets(67u, std::vector<double>(9u));
        for (std::size_t n = 0; n < inputs.size(); ++n) {
            for (std::size_t k = 0; k < inputs[n].size(); ++k)
                inputs[n][k] = (static_cast<double>((k + 3u * n) % 17u) - 8.0) / 8.0;
            for (std::size_t j = 0; j < targets[n].size(); ++j)
                targets[n][j] = static_cast<double>((j + n) % 11u) / 10.0;
        }
        std::vector<std::vector<double>> validation_inputs(16u, std::vector<double>(7u));
        std::vector<std::vector<double>> validation_targets(16u, std::vector<double>(9u));
        for (std::size_t n = 0; n < validation_inputs.size(); ++n) {
            for (std::size_t k = 0; k < validation_inputs[n].size(); ++k)
                validation_inputs[n][k] = (static_cast<double>((k + n) % 13u) - 6.0) / 8.0;
            for (std::size_t j = 0; j < validation_targets[n].size(); ++j)
                validation_targets[n][j] = static_cast<double>((j + 2u * n) % 9u) / 8.0;
        }
        const auto compare = [this](const std::vector<double>& actual,
                                    const std::vector<double>& expected) {
            ARIADNE_TESTING_EXPECT_EQUAL(actual.size(), expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i)
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual[i]),
                                             std::bit_cast<std::uint64_t>(expected[i]));
        };
        for (unsigned epoch = 0; epoch < 5u; ++epoch) {
            for (std::size_t begin = 0; begin < inputs.size(); begin += 8u) {
                const auto end = std::min(begin + 8u, inputs.size());
                using Difference = std::vector<std::vector<double>>::difference_type;
                const auto first = static_cast<Difference>(begin);
                const auto last = static_cast<Difference>(end);
                const std::vector<std::vector<double>> batch_inputs(
                    inputs.begin() + first, inputs.begin() + last);
                const std::vector<std::vector<double>> batch_targets(
                    targets.begin() + first, targets.begin() + last);
                const auto expected_loss = Batch::TrainingAccess::train_batch_sample_major(
                    baseline, batch_inputs, batch_targets);
                const auto actual_loss = candidate.train_batch(batch_inputs, batch_targets);
                ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual_loss),
                                             std::bit_cast<std::uint64_t>(expected_loss));
            }
            const auto expected_validation = Batch::TrainingAccess::loss_batch_sample_major(
                baseline, validation_inputs, validation_targets);
            const auto actual_validation = candidate.loss_batch(
                validation_inputs, validation_targets);
            ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual_validation),
                                         std::bit_cast<std::uint64_t>(expected_validation));
            const auto expected = baseline.export_checkpoint();
            const auto actual = candidate.export_checkpoint();
            ARIADNE_TESTING_EXPECT_EQUAL(actual.steps, expected.steps);
            compare(actual.snapshot.values(), expected.snapshot.values());
            compare(actual.first_moment, expected.first_moment);
            compare(actual.second_moment, expected.second_moment);
        }
    }


    void test_training_phase_diagnostics() {
        namespace Batch = Ariadne::NeuralCpu::Detail;
        const NeuralNetwork network(32u, {{64u, NeuralActivation::Tanh},
                                          {64u, NeuralActivation::Tanh},
                                          {8u, NeuralActivation::Identity}});
        const auto initial = neural_initialize_parameters(network, 456u);
        NeuralOptimizerOptions options;
        options.kind = NeuralOptimizerKind::AdamW;
        NeuralTrainingSession baseline(initial, options), candidate(initial, options);
        std::vector<std::vector<double>> inputs(8u, std::vector<double>(32u, 0.125));
        std::vector<std::vector<double>> targets(8u, std::vector<double>(8u, 0.25));
        Batch::TrainingPhaseTimings baseline_timings{}, candidate_timings{};
        const auto expected = Batch::TrainingAccess::train_batch_diagnostic(
            baseline, inputs, targets, false, baseline_timings);
        const auto actual = Batch::TrainingAccess::train_batch_diagnostic(
            candidate, inputs, targets, true, candidate_timings);
        ARIADNE_TESTING_EXPECT_EQUAL(std::bit_cast<std::uint64_t>(actual),
                                     std::bit_cast<std::uint64_t>(expected));
        const auto expected_checkpoint = baseline.export_checkpoint();
        const auto actual_checkpoint = candidate.export_checkpoint();
        ARIADNE_TESTING_EXPECT_EQUAL(actual_checkpoint.snapshot.values(),
                                     expected_checkpoint.snapshot.values());
        ARIADNE_TESTING_EXPECT_EQUAL(actual_checkpoint.first_moment,
                                     expected_checkpoint.first_moment);
        ARIADNE_TESTING_EXPECT_EQUAL(actual_checkpoint.second_moment,
                                     expected_checkpoint.second_moment);
        ARIADNE_TESTING_PROVE(baseline_timings.traced_forward_packing_ns > 0u);
        ARIADNE_TESTING_PROVE(baseline_timings.loss_cotangent_ns > 0u);
        ARIADNE_TESTING_PROVE(baseline_timings.reverse_sweep_ns > 0u);
        ARIADNE_TESTING_PROVE(baseline_timings.optimizer_update_commit_ns > 0u);
        ARIADNE_TESTING_PROVE(candidate_timings.traced_forward_packing_ns > 0u);
        ARIADNE_TESTING_PROVE(candidate_timings.loss_cotangent_ns > 0u);
        ARIADNE_TESTING_PROVE(candidate_timings.reverse_sweep_ns > 0u);
        ARIADNE_TESTING_PROVE(candidate_timings.optimizer_update_commit_ns > 0u);
    }

    void test_batch_reduction_failure_is_atomic() {
        NeuralTrainingSession trainer(affine(0.0, 0.0), sgd());
        // Establish nonzero optimizer state without changing the weight:
        // the first step updates only the bias.
        (void)trainer.train_batch({{0.0}}, {{-1.0}});
        const auto before = trainer.export_checkpoint();
        const std::vector<std::vector<double>> inputs{{1e308}, {1e308}};
        const std::vector<std::vector<double>> targets{{-1.1}, {-1.1}};
        ARIADNE_TESTING_PROVE(std::isfinite(trainer.loss_batch(inputs, targets)));
        // The bias is approximately -0.1; each weight derivative is
        // finite (near 1e308), but their unscaled sum overflows.
        ARIADNE_TESTING_EXPECT_THROWS(
            std::overflow_error, trainer.train_batch(inputs, targets));
        const auto after = trainer.export_checkpoint();
        ARIADNE_TESTING_EXPECT_EQUAL(after.steps, before.steps);
        ARIADNE_TESTING_PROVE(after.snapshot.values() == before.snapshot.values());
        ARIADNE_TESTING_PROVE(after.first_moment == before.first_moment);
        ARIADNE_TESTING_PROVE(after.second_moment == before.second_moment);
        (void)trainer.train_batch({{0.0}}, {{0.0}});
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.steps(), before.steps + 1u);
    }

    void test_frozen_derivative_checks_are_preserved() {
        // A frozen layer can have an overflowing derivative even though
        // predictions, loss and all trainable-layer derivatives are finite.
        const NeuralNetwork network(1, {{1, NeuralActivation::Identity},
                                        {1, NeuralActivation::Identity}});
        for (bool frozen_first: {true, false}) {
            const std::vector<double> parameters = frozen_first
                ? std::vector<double>{0.0, 0.0, 1.0, 0.0}
                : std::vector<double>{1.0, 0.0, 0.0, 0.0};
            NeuralTrainingSession trainer(
                NeuralParameterSnapshot(network, parameters), sgd(),
                NeuralLossKind::MeanSquaredError, {!frozen_first, frozen_first});
            // Complete one zero-gradient update before provoking errors.
            (void)trainer.train_batch({{0.0}}, {{0.0}});
            const auto before = trainer.export_checkpoint();
            ARIADNE_TESTING_EXPECT_EQUAL(trainer.loss_batch({{1e308}}, {{-2.0}}), 2.0);
            ARIADNE_TESTING_EXPECT_THROWS(
                std::overflow_error, trainer.train_batch({{1e308}}, {{-2.0}}));
            // Finite individual frozen weight derivatives still overflow
            // their checked batch sum; freezing is not a license to skip it.
            ARIADNE_TESTING_EXPECT_EQUAL(
                trainer.loss_batch({{1e308}, {1e308}}, {{-1.0}, {-1.0}}), 0.5);
            ARIADNE_TESTING_EXPECT_THROWS(
                std::overflow_error,
                trainer.train_batch({{1e308}, {1e308}}, {{-1.0}, {-1.0}}));
            const auto after = trainer.export_checkpoint();
            ARIADNE_TESTING_EXPECT_EQUAL(after.steps, before.steps);
            ARIADNE_TESTING_PROVE(after.snapshot.values() == before.snapshot.values());
            ARIADNE_TESTING_PROVE(after.first_moment == before.first_moment);
            ARIADNE_TESTING_PROVE(after.second_moment == before.second_moment);
            (void)trainer.train_batch({{0.0}}, {{0.0}});
            ARIADNE_TESTING_EXPECT_EQUAL(trainer.steps(), before.steps + 1u);
        }
    }

    void test_validation_and_failure_atomicity() {
        auto opt = sgd();
        opt.learning_rate = 0.0;
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument, (void)NeuralTrainingSession(affine(), opt));
        opt = sgd();
        opt.kind = static_cast<NeuralOptimizerKind>(77);
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument, (void)NeuralTrainingSession(affine(), opt));
        opt = sgd();
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument, (void)NeuralTrainingSession(
                                       affine(), opt, static_cast<NeuralLossKind>(77)));
        NeuralTrainingSession trainer(affine(), sgd());
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument, trainer.train_batch({}, {}));
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument, trainer.train_batch({
                                                           {2.0}
        },
                                                       {{1.0, 2.0}}));
        ARIADNE_TESTING_EXPECT_THROWS(
            std::invalid_argument, trainer.train_batch({{2.0}}, {{std::numeric_limits<double>::infinity()}}));
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.steps(), std::size_t{0});
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.export_snapshot().values().at(0), 1.0);
        ARIADNE_TESTING_EXPECT_EQUAL(trainer.export_snapshot().values().at(1), 0.0);
        NeuralTrainingSession overflow(affine(1e308, 0.0), sgd());
        ARIADNE_TESTING_EXPECT_THROWS(
            std::overflow_error, overflow.train_batch({{1.0}}, {{0.0}}));
        ARIADNE_TESTING_EXPECT_EQUAL(overflow.steps(), std::size_t{0});
        ARIADNE_TESTING_EXPECT_EQUAL(overflow.export_snapshot().values().at(0), 1e308);
    }
};

int main(int argc, char** argv) {
    // Initialize Logging's thread registry before managed work begins.
    (void)ThreadManager::instance();
    ARIADNE_TESTING_SUITE("training");
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_sgd_exact_update_and_freezing);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_sgd_momentum_and_weight_decay);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_adamw_independent_one_step_oracle);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_external_gradient_transaction);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_minibatch_scaling_and_convergence);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_bce_logits_and_classification_convergence);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_deterministic_initialization_and_shuffling);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_optimizer_loss_and_batch_validation);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_checkpoint_restore_validation);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_m5_layer_freeze_sgd_and_adamw);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_m5_head_replacement_and_fine_tuning);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_m5_invalid_freeze_and_head);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_training_reuses_forward_semantics);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_layer_batch_training);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_managed_parallel_training_trace);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_managed_ordered_parallel_reverse);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_managed_training_transaction);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_managed_dispatch_screen_calibration);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_calibrated_dispatch_transaction);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_public_parallel_context);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_production_training_dispatch);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_reusable_training_trace_lifetime);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_multi_epoch_candidate_training);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_training_phase_diagnostics);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_batch_reduction_failure_is_atomic);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_frozen_derivative_checks_are_preserved);
    ARIADNE_TESTING_ADD_TEST(TestTraining, test_validation_and_failure_atomicity);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
