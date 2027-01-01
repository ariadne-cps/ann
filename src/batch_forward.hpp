/***************************************************************************
 *            src/batch_forward.hpp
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

/** @file src/batch_forward.hpp
 *  @brief Private layer-batch forward producer and reusable packed workspace.
 */
#ifndef ARIADNE_ANN_BATCH_FORWARD_HPP
#define ARIADNE_ANN_BATCH_FORWARD_HPP

#include <algorithm>
#include <span>
#include <stdexcept>
#include <vector>

#include "packed_affine.hpp"
#include "ann/network.hpp"

namespace Ariadne {
class ThreadPool;
class ThreadManager;
class ConcurrencyBudget;
}

namespace Ariadne::NeuralCpu::Detail {

enum class BatchAffinePath { Direct, PackedPair };

/** @brief Operation-local storage for one bounded weight panel.
 *  Views expire on the next acquire. Capacity is retained between layers,
 *  but neither packed weights nor snapshot identity are cached.
 */
class ForwardPanelScratch {
  public:
    std::span<double> acquire(std::size_t width, std::size_t rows) {
        const auto count = DenseKernel::packed_affine_elements(width, rows);
        if (count > values_.size())
            values_.resize(count);
        return std::span<double>(values_).first(count);
    }

    std::size_t retained_elements() const noexcept { return values_.size(); }

  private:
    std::vector<double> values_;
};

/** @brief Default inline traversal, with no scheduler or task allocation. */
struct SerialBatchBlocks {
    template<class Work>
    void operator()(std::size_t units, Work&& work) const {
        work(0u, units);
    }
};

/** @brief Produce one layer for independent sample rows.
 *
 *  Panel packing and reuse across a batch follow the macro/microkernel
 *  decomposition of @cite Goto2008AnatomyGEMM and @cite VanZee2015BLIS.
 *  Unlike general GEMM, each output uses ordered checked FMA starting
 *  from its bias. The existing engine supplies one activation-row
 *  callable, selected once for the layer, rather than a scalar callback.
 *  Activation is elementwise and accepts a contiguous subrow. Apply it
 *  immediately after the checked affine row or pair of panels, while
 *  those values are still local. For an identity epilogue the caller may
 *  request omission, but only when affine and output alias for every row.
 *
 *  InputAt, AffineAt and OutputAt return spans for a given sample.
 *  AffineAt may designate the same row as OutputAt (untraced or
 *  compact traced), or a separate retained preactivation row.
 *  All other writable rows are
 *  disjoint from one another and the read-only input/parameter spans.
 *  The caller owns all rows and discards results on failure.
 *  The path and panel limit are explicit experimental choices; this
 *  function does not implement automatic shape dispatch.
 *  RunBlocks must synchronously partition [0, units) into disjoint
 *  ranges and join all work before returning or throwing. Units are
 *  rows for Direct and aligned pairs (plus the final odd row) for
 *  PackedPair. Packing occurs once on the caller; the panel is read-only
 *  throughout each joined compute wave, following the shared packed
 *  operand strategy of @cite Smith2014ManyThreadedGEMM.
 *  Accessors and activation must support concurrent disjoint row access.
 */
template<class InputAt, class AffineAt, class OutputAt, class Activate,
         class RunBlocks = SerialBatchBlocks>
void forward_batch_layer(std::span<const double> weights,
                         std::span<const double> biases,
                         std::size_t width, std::size_t samples,
                         InputAt input_at, AffineAt affine_at,
                         OutputAt output_at, Activate activate,
                         BatchAffinePath path, std::size_t panel_rows,
                         ForwardPanelScratch& scratch,
                         bool omit_identity_epilogue = false,
                         RunBlocks run_blocks = {}) {
    const auto rows = biases.size();
    if (weights.size() != DenseKernel::packed_affine_elements(width, rows))
        throw std::invalid_argument("Invalid batch affine weights");
    if (path != BatchAffinePath::Direct && path != BatchAffinePath::PackedPair)
        throw std::invalid_argument("Unknown batch affine path");
    if (path == BatchAffinePath::PackedPair && panel_rows == 0u)
        throw std::invalid_argument("Zero batch affine panel width");
    for (std::size_t n = 0; n < samples; ++n) {
        const auto affine = affine_at(n);
        const auto output = output_at(n);
        if (input_at(n).size() != width || affine.size() != rows || output.size() != rows)
            throw std::invalid_argument("Invalid batch affine row dimensions");
        if (omit_identity_epilogue && affine.data() != output.data())
            throw std::invalid_argument("Identity epilogue omission requires aliased rows");
    }
    if (samples == 0u || rows == 0u)
        return;

    switch (path) {
        case BatchAffinePath::Direct:
            run_blocks(samples, [&](std::size_t first_row, std::size_t last_row) {
                for (std::size_t n = first_row; n < last_row; ++n) {
                    const auto affine = affine_at(n);
                    DenseKernel::affine_rows_native(weights, input_at(n), biases, affine);
                    if (!omit_identity_epilogue)
                        activate(std::span<const double>(affine), output_at(n));
                }
            });
            break;
        case BatchAffinePath::PackedPair: {
            const auto panel = std::min(panel_rows, rows);
            auto buffer = scratch.acquire(width, panel);
            for (std::size_t first = 0; first < rows;) {
                const auto count = std::min(panel, rows - first);
                auto packed = buffer.first(width * count);
                DenseKernel::pack_affine_panel(weights, width, rows, first, count, packed);
                const auto panel_biases = biases.subspan(first, count);
                const auto units = samples / 2u + samples % 2u;
                run_blocks(units, [&](std::size_t first_unit, std::size_t last_unit) {
                    std::size_t n = 2u * first_unit;
                    const auto last_row = last_unit == units ? samples : 2u * last_unit;
                    for (; last_row - n >= 2u; n += 2u) {
                        const auto a0 = affine_at(n).subspan(first, count);
                        const auto a1 = affine_at(n + 1u).subspan(first, count);
                        DenseKernel::affine_panel_packed_pair(packed, input_at(n), input_at(n + 1u),
                            panel_biases, a0, a1);
                        if (!omit_identity_epilogue) {
                            activate(std::span<const double>(a0), output_at(n).subspan(first, count));
                            activate(std::span<const double>(a1), output_at(n + 1u).subspan(first, count));
                        }
                    }
                    for (; n < last_row; ++n) {
                        const auto affine = affine_at(n).subspan(first, count);
                        DenseKernel::affine_panel_packed_candidate(packed, input_at(n),
                            panel_biases, affine);
                        if (!omit_identity_epilogue)
                            activate(std::span<const double>(affine), output_at(n).subspan(first, count));
                    }
                });
                first += count;
            }
            break;
        }
        default:
            throw std::invalid_argument("Unknown batch affine path");
    }
}

/** @brief Shared conservative E6c whole-network dispatch policy.
 *  Return the packed panel limit, or zero for sample-major E5.
 *  Bounds derive from the measured E6c2 envelope and focused E6c3b
 *  evidence; they are not a guarantee for every shape or processor.
 *  The explicit capability argument allows deterministic policy tests.
 *  Public native CPU batch inference and training share this policy;
 *  no public backend selector or duplicated operation-specific kernel
 *  is introduced.
 */
inline std::size_t candidate_packed_panel_rows(const NeuralNetwork& network,
                                               std::size_t samples,
                                               bool simd_available) {
    if (!simd_available || samples < 8u || samples > 256u || samples % 2u != 0u)
        return 0u;
    const auto& layers = network.layers();
    if (layers.size() < 3u || layers.size() > 4u ||
        network.input_dimension() < 2u || network.input_dimension() > 64u ||
        network.output_dimension() > 16u)
        return 0u;
    std::size_t widths[2]{0u, 0u};
    for (std::size_t i = 0; i + 1u < layers.size(); ++i) {
        const auto width = layers[i].outputs;
        if (width < 32u || width > 512u || (width > 256u && samples > 64u))
            return 0u;
        widths[i % 2u] = std::max(widths[i % 2u], width);
    }
    // Maximum logical hidden scratch observed in the E6c2 campaign:
    // two 256-wide buffers at batch 256 (1 MiB in binary64).
    constexpr std::size_t max_hidden_elements = 2u * 256u * 256u;
    if (samples > max_hidden_elements / (widths[0] + widths[1]))
        return 0u;
    return 16u; // at most 64 KiB of packed weights in this envelope
}

inline std::size_t candidate_packed_panel_rows(const NeuralNetwork& network,
                                               std::size_t samples) {
    return candidate_packed_panel_rows(network, samples,
        DenseKernel::neon_available || DenseKernel::avx_fma_available());
}

/** @brief Fixed E5 sample-major control independent of production dispatch. */
std::vector<std::vector<double>> infer_batch_sample_major(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs);

/** @brief Experimental independent-row parallel sample-major producer (E8a).
 *
 *  The caller owns the scheduler and optional shared spawn budget. Both
 *  outlive this synchronous call. The lane limit includes the caller and
 *  must be positive, as must the minimum number of rows per block.
 *  No scheduler is created or resized here. This is not the production
 *  dispatch: the qualified E6/E7 automatic path remains unchanged.
 */
std::vector<std::vector<double>> infer_batch_parallel_sample_major(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    ThreadPool& scheduler, std::size_t minimum_block_rows, std::size_t lane_limit,
    ConcurrencyBudget* spawn_budget = nullptr);

/** @brief Managed independent-row candidate, using the existing shared scheduler.
 *  The caller supplies a spawn budget shared by nested operations and
 *  keeps the manager configuration stable for the synchronous call.
 *  A zero worker setting or unavailable permit selects serial work.
 *  This does not change the public production dispatch.
 */
std::vector<std::vector<double>> infer_batch_parallel_sample_major(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    ThreadManager& scheduler, std::size_t minimum_block_rows, std::size_t lane_limit,
    ConcurrencyBudget& spawn_budget);

/** @brief Shared automatic path used by public native CPU batch inference.
 *  The sample-major function remains the fixed E5 control.
 */
std::vector<std::vector<double>> infer_batch_candidate(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs);

/** @brief Private explicit layer-batch inference path for tests and experiments.
 *  Direct means the layer-batch traversal with E5 kernels, not the public
 *  sample-major E5 baseline. No public backend selector is introduced.
 */
std::vector<std::vector<double>> infer_batch_with_path(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    BatchAffinePath path, std::size_t panel_rows);

/** @brief Private managed layer-batch inference candidate (E8b2).
 *  One panel workspace, one set of hidden/output rows and one admission
 *  plan across layers and panels. Grain rounds up to pairs for PackedPair.
 *  Production dispatch is unchanged.
 */
std::vector<std::vector<double>> infer_batch_parallel_with_path(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    BatchAffinePath path, std::size_t panel_rows,
    ThreadManager& scheduler, std::size_t minimum_block_rows, std::size_t lane_limit,
    ConcurrencyBudget& spawn_budget);

} // namespace Ariadne::NeuralCpu::Detail

#endif // ARIADNE_ANN_BATCH_FORWARD_HPP
