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
 *  Views borrow storage for the lifetime of the operation.
 */
class ForwardTraceBatch {
  public:
    ForwardTraceBatch(const NeuralNetwork& network, std::size_t samples) {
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

    std::vector<LayerOffsets> offsets_;
    std::size_t stride_ = 0u;
    std::vector<double> values_;
};

} // namespace Ariadne::NeuralCpu::Detail

#endif // ARIADNE_ANN_FORWARD_TRACE_HPP
