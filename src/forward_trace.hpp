/***************************************************************************
 *            src/forward_trace.hpp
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

/** @file src/forward_trace.hpp
 *  @brief Private activation-aware forward trace storage.
 */
#ifndef ARIADNE_ANN_FORWARD_TRACE_HPP
#define ARIADNE_ANN_FORWARD_TRACE_HPP

#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "ann/network.hpp"

namespace Ariadne::NeuralCpu::Detail {

/** @brief Sample-major forward intermediates for reverse-mode AD.
 *
 *  Retain the intermediates required by the local reverse formulas
 *  (see the primal/adjoint formulation in @cite Baydin2018AutomaticDifferentiation).
 *  Identity, ReLU, Tanh and Sigmoid need only the activated row:
 *  ReLU's strict positivity test is identical before and after the
 *  activation for finite affine results. Softplus retains the original
 *  affine row for its stable sigmoid derivative. No intermediate is
 *  reconstructed numerically from a rounded activation.
 *
 *  Affine production writes directly into the activation row unless
 *  a distinct preactivation is required. The activation is then
 *  applied in place. All samples have the same compact layout.
 *  Views borrow storage for the lifetime of the operation. Training
 *  can supply exclusive reusable storage; every active affine/activation
 *  slot is overwritten before being read. Standalone operations own
 *  their storage. No view or primal value escapes into checkpoint state.
 *  After construction, distinct samples can be written concurrently:
 *  offsets and storage ownership remain fixed, no resize or replacement
 *  is permitted until all work joins. Layer-batch execution also joins
 *  before consuming a previous layer's activations.
 */
class ForwardTraceBatch {
  public:
    // Bound the retained double-buffer capacity, not the size of a
    // valid operation. Oversized operations still use local storage.
    static constexpr std::size_t retained_value_limit = (1024u * 1024u) / sizeof(double);

    ForwardTraceBatch(const NeuralNetwork& network, std::size_t samples,
                      std::vector<double>* retained = nullptr) {
        const auto limit = values_.max_size();
        offsets_.reserve(network.layers().size());
        for (const auto& layer: network.layers()) {
            const bool retain = layer.activation == NeuralActivation::Softplus;
            const std::size_t slots = retain ? 2u : 1u;
            if (layer.outputs > (limit - stride_) / slots)
                throw std::length_error("Neural forward trace size overflow");
            const auto affine_offset = retain ? stride_ + layer.outputs : stride_;
            offsets_.push_back({stride_, affine_offset});
            stride_ += slots * layer.outputs;
        }
        // A validated network has at least one layer with positive width.
        if (samples > limit / stride_)
            throw std::length_error("Neural forward trace batch size overflow");
        const std::size_t count = samples * stride_;
        if (retained && count <= retained_value_limit) {
            if (retained->capacity() < count || retained->capacity() > retained_value_limit) {
                // Do not let geometric vector growth exceed the cache cap.
                std::vector<double> replacement(count);
                if (replacement.capacity() > retained_value_limit) {
                    // The standard permits excess capacity even at construction.
                    // Keep that allocation operation-local in this case.
                    values_.swap(replacement);
                    std::vector<double>().swap(*retained);
                    return;
                }
                retained->swap(replacement);
            }
            retained->resize(count);
            retained_ = retained;
        } else {
            if (retained)
                std::vector<double>().swap(*retained);
            values_.resize(count);
        }
    }

    ForwardTraceBatch(const ForwardTraceBatch&) = delete;
    ForwardTraceBatch& operator=(const ForwardTraceBatch&) = delete;

    std::span<double> sample(std::size_t n) {
        return std::span<double>(storage()).subspan(n * stride_, stride_);
    }

    std::span<const double> sample(std::size_t n) const {
        return std::span<const double>(storage()).subspan(n * stride_, stride_);
    }

    template<class T>
    std::span<T> activation(std::span<T> row, std::size_t index,
                            std::size_t width) const {
        return row.subspan(offsets_[index].activation, width);
    }

    /** @brief Empty unless this layer retains the original affine row. */
    template<class T>
    std::span<T> preactivation(std::span<T> row, std::size_t index,
                               std::size_t width) const {
        const auto& offsets = offsets_[index];
        if (offsets.affine == offsets.activation)
            return {};
        return row.subspan(offsets.affine, width);
    }

    /** @brief Writable affine row before activation, possibly aliased. */
    std::span<double> affine_destination(std::span<double> row, std::size_t index,
                                         std::size_t width) const {
        return row.subspan(offsets_[index].affine, width);
    }

  private:
    struct LayerOffsets {
        std::size_t activation;
        std::size_t affine;
    };

    std::vector<double>& storage() noexcept {
        return retained_ ? *retained_ : values_;
    }
    const std::vector<double>& storage() const noexcept {
        return retained_ ? *retained_ : values_;
    }

    std::vector<LayerOffsets> offsets_;
    std::size_t stride_ = 0u;
    std::vector<double> values_;
    std::vector<double>* retained_ = nullptr;
};

} // namespace Ariadne::NeuralCpu::Detail

#endif // ARIADNE_ANN_FORWARD_TRACE_HPP
