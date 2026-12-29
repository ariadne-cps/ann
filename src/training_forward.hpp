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

#include <functional>
#include <vector>

#include "ann/network.hpp"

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

} // namespace Ariadne::NeuralCpu
#endif // ARIADNE_ANN_TRAINING_FORWARD_HPP
