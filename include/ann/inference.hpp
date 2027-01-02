/***************************************************************************
 *            ann/inference.hpp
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

/** @file ann/inference.hpp
 *  @brief Native CPU inference and reverse-mode derivative operations.
 */

#ifndef ARIADNE_ANN_CPU_INFERENCE_HPP
#define ARIADNE_ANN_CPU_INFERENCE_HPP
#include <cstddef>
#include <vector>

#include "ann/derivatives.hpp"
#include "ann/network.hpp"
namespace Ariadne {
class ThreadManager;
class ConcurrencyBudget;

/** @brief Explicit reference calibration, not hardware detection.
 *
 *  The presets have been measured on the named reference hosts.
 *  Neither is inferred from ISA, processor count or SIMD support.
 *  Performance on other hosts or workloads is not guaranteed.
 */
enum class NeuralCpuParallelProfile {
    M3Reference,
    XeonReference
};

/** @brief Borrowed synchronous execution context for native CPU batches.
 *
 *  Keep scheduler configuration stable and both references alive for the
 *  call. Share the budget with other potentially nested operations.
 *  lane_limit includes the caller and must be positive. The profile
 *  may select the original serial producer; fewer lanes may be admitted
 *  than selected. No scheduler resize or retained references, and no
 *  effect on model or checkpoint identity.
 */
struct NeuralCpuParallelContext {
    ThreadManager& scheduler;
    ConcurrencyBudget& spawn_budget;
    std::size_t lane_limit;
    NeuralCpuParallelProfile profile;
};
} // namespace Ariadne

namespace Ariadne::NeuralCpu {
/** @brief Evaluate a frozen model on one finite input vector. */
std::vector<double> infer(const NeuralParameterSnapshot& snapshot,
                          const std::vector<double>& input);
/** @brief Evaluate independent input rows using the native CPU backend.
 *  Selects the bounded SIMD batch path for eligible runtime capabilities
 *  and network/batch shapes; otherwise uses the sample-major E5 path.
 */
std::vector<std::vector<double>> infer_batch(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs);
/** @brief Opt-in calibrated batch execution with the existing serial fallback.
 *  The ordinary infer_batch remains unchanged. Throws invalid_argument
 *  for an unknown profile or zero lane limit.
 */
std::vector<std::vector<double>> infer_batch_with_context(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const NeuralCpuParallelContext& context);
/** @brief Compute a reverse-mode vector-Jacobian product for one sample. */
NeuralGradientResult differentiate(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<double>& input,
    const std::vector<double>& output_cotangent);
/** @brief Compute the full Jacobian of outputs with respect to inputs. */
std::vector<std::vector<double>> input_jacobian(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<double>& input);
/** @brief Reduce per-sample gradients by sum or mean across a batch. */
NeuralBatchGradientResult differentiate_batch(
    const NeuralParameterSnapshot& snapshot,
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& output_cotangents,
    NeuralGradientReduction reduction);
} // namespace Ariadne::NeuralCpu
#endif // ARIADNE_ANN_CPU_INFERENCE_HPP
