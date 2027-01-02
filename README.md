# Ariadne ANN

[![Format](https://github.com/ariadne-cps/ann/actions/workflows/format.yml/badge.svg)](https://github.com/ariadne-cps/ann/actions/workflows/format.yml)
[![macOS Status](https://github.com/ariadne-cps/ann/actions/workflows/macos.yml/badge.svg)](https://github.com/ariadne-cps/ann/actions/workflows/macos.yml)
[![Ubuntu Status](https://github.com/ariadne-cps/ann/actions/workflows/ubuntu.yml/badge.svg)](https://github.com/ariadne-cps/ann/actions/workflows/ubuntu.yml)
[![Windows Status](https://github.com/ariadne-cps/ann/actions/workflows/win.yml/badge.svg)](https://github.com/ariadne-cps/ann/actions/workflows/win.yml)
[![Sanitizers Status](https://github.com/ariadne-cps/ann/actions/workflows/sanitizers.yml/badge.svg)](https://github.com/ariadne-cps/ann/actions/workflows/sanitizers.yml)
[![Coverage Status](https://github.com/ariadne-cps/ann/actions/workflows/coverage.yml/badge.svg)](https://github.com/ariadne-cps/ann/actions/workflows/coverage.yml)
[![codecov](https://codecov.io/gh/ariadne-cps/ann/branch/main/graph/badge.svg)](https://codecov.io/gh/ariadne-cps/ann)

Ariadne ANN is a standalone C++20 library for dense feed-forward neural networks.
Its current implementation provides canonical network topology, frozen binary64
parameter snapshots and native-CPU inference for individual samples and batches,
reverse-mode input/parameter derivatives, input Jacobians, and per-batch gradient
sum or mean reductions, plus native-CPU minibatch training with
MSE and binary cross entropy with logits, SGD (optionally with momentum)
and AdamW. Deterministic seeded initialization and sample shuffling are provided.
Supported layer activations are identity, ReLU, tanh, sigmoid and softplus.
Fine-tuning supports per-layer trainability masks (with exact freezing of
unchanged parameters for SGD and AdamW) and deterministic replacement of the
final dense output head. A new training session resets optimizer state; masks
are not saved in model-only snapshots. An optional three-file training
checkpoint preserves the optimizer state and trainability mask.
C++ and Python interfaces expose model metadata, parameter snapshots, backend
capability queries, CPU inference, derivatives and training. C++ also exposes
opt-in calibrated parallel batch inference, training and validation loss with
a shared Threading budget; the ordinary methods remain sequential.
Although independently maintained and usable, this repository is also part of the [Ariadne repository structure](https://github.com/ariadne-cps/ariadne/blob/main/doc/structure.md).

## Dependencies

Direct Git submodules, pinned to specific commits:

- [Threading](https://github.com/ariadne-cps/threading) (`ss/thr`, for scheduling and Logging).
- [Build](https://github.com/ariadne-cps/build) (`ss/bui`, for CMake).
- [Testing](https://github.com/ariadne-cps/testing) (`ss/tst`, for tests).
- [PythonCommon](https://github.com/ariadne-cps/python-common) (`ss/pyc`, for optional Python bindings and pybind11).

The ANN C++ model, inference, Jacobian, training and serialization code
does not depend on Function or Symbolic. Function-based and symbolic adapters
belong in the planned `neural-set` repository. Threading remains a direct
dependency for the native parallel CPU implementation and the Ariadne
command-line/logger benchmark.

## Layout

- `include/ann/`: public headers, including `inference.hpp`.
- `include/ariadne-ann.hpp`: umbrella header.
- `src/`: implementation sources, including `inference.cpp`.
- `tests/`: C++ tests.
- `python/bindings/` and `python/tests/`: Python bindings and tests.
- `tutorial/`: C++ and Python examples.
- `doc/ann_design.md`: design journal and roadmap.

## Build and test

```sh
git clone https://github.com/ariadne-cps/ann.git
cd ann
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel --target tests
ctest --test-dir build --output-on-failure
```

CMake initializes the required Git submodules.

To build and install the release library and Python bindings:

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel --target ariadne-ann bindings
cmake --install build-release --prefix /path/to/install
```

Python bindings require Python 3.11+ development headers and are composed into
the `pyariadne_ann` module. Set `-DBUILD_PYTHON_BINDINGS=OFF` to disable them.

## Canonical model persistence (M5)

Ariadne ANN saves a frozen network in two open files: a versioned JSON
manifest describing the dense topology and activations, and a standard
Safetensors file containing named, row-major F64 weights and biases.
The binary64 parameter bits (including signed zero) are preserved exactly.
C++ and Python expose `neural_save_snapshot` and
`neural_load_snapshot` for this canonical format.

```python
neural_save_snapshot(snapshot, "model.json", "model.safetensors")
restored = neural_load_snapshot("model.json", "model.safetensors")
```

The current-only schema and strict size/type validation rules are recorded
in [the design journal](doc/ann_design.md). File pairs must be published together. Each manifest contains a canonical
SHA-256 snapshot digest (exposed as `neural_snapshot_sha256`) binding topology,
activations and exact binary64 parameter bits. The digest is a content
identifier, not an authenticated signature. There is no legacy manifest
version support, atomic two-file commit, ONNX import/export yet; optimizer state is stored separately
in a three-file training checkpoint.

## Resumable training checkpoints (M5)

A model snapshot contains **only topology and frozen weights**. To resume a
native CPU training session, save its complete optimizer state too:

```python
neural_save_training_checkpoint(
    trainer, "model.json", "model.safetensors", "optimizer.safetensors")
resumed = neural_load_training_checkpoint(
    "model.json", "model.safetensors", "optimizer.safetensors")
```

The optimizer Safetensors file holds the F64 moment buffers and exact
optimizer hyperparameters (binary64-encoded), loss, frozen-layer mask, step
count, model digest and independent state SHA-256 digest. A resumed SGD
momentum or AdamW session starts with the same update state rather than
resetting the moments. The files must all belong to the same checkpoint;
tampering and mix-and-match snapshots are rejected by hash checks, but hashes
do not authenticate who created them. Publishing three files atomically is
not supported. The checkpoint format is for the native CPU training
implementation and has no external-backend interoperability guarantee.

## Atomic checkpoint directory publication (M5)

For a new, immutable checkpoint, use the directory-based API instead of
writing multiple files directly:

```python
neural_save_training_checkpoint_atomic(trainer, "checkpoints/step-100")
resumed = neural_load_training_checkpoint_atomic("checkpoints/step-100")
```

The model-only equivalents are `neural_save_snapshot_atomic` and
`neural_load_snapshot_atomic`. The parent directory must exist and the
destination must **not** exist. Each saver writes a private staging
directory beside the destination, validates all files and then renames
the directory once. The files remain the same JSON/Safetensors format.
Previously published checkpoints are not intentionally overwritten;
use a new destination for subsequent steps.

Directory rename gives atomic visibility only when the underlying
filesystem supports it. This does not provide crash-durable persistence
or portable atomic no-replace semantics for concurrent writers; clients
must serialize writers to the same destination. Low-level multi-file
save APIs remain available but are not atomic.

## External objective gradients (C++ and Python)

A training session can apply a parameter gradient computed by the caller,
without evaluating its built-in supervised loss. For example, in Python:

```python
frozen = trainer.export_snapshot()
digest = neural_snapshot_sha256(frozen)
# gradient is the caller's derivative in canonical parameter order.
trainer.apply_gradient(digest, gradient)
```

The same method is available in C++. Supply one finite value for every
canonical weight and bias, including frozen layers. The digest must match
the current model's topology and exact parameter bits. It identifies model
content, not a session version or the provenance of the gradient. Identical
model contents may accept the same digest again. The caller must compute
and scale the gradient for its own objective; there is no implicit
averaging, clipping or loss evaluation. SGD/AdamW, decay, trainability,
moments and step counting use the same atomic update as supervised training.
A rejected gradient or failed optimizer update leaves the checkpoint unchanged.

## Opt-in parallel CPU batches (C++)

The ordinary batch APIs keep their existing sequential execution policy
(including native SIMD). To opt into managed parallelism, supply a
`NeuralCpuParallelContext` with the application's existing Threading
scheduler and a shared spawn budget:

```cpp
#include "ariadne-ann.hpp"
#include "threading/concurrency_budget.hpp"
#include "threading/thread_manager.hpp"

// Inside the application, after configuring its shared scheduler:
auto& scheduler = Ariadne::ThreadManager::instance();
// Reuse this budget across operations that may compete for workers.
Ariadne::ConcurrencyBudget budget(3u);
const Ariadne::NeuralCpuParallelContext context{
    scheduler, budget, 4u,
    Ariadne::NeuralCpuParallelProfile::M3Reference
};

// execution and trainer are existing ANN sessions.
const auto predictions = execution.infer_batch_with_context(inputs, context);
const auto loss = trainer.train_batch_with_context(inputs, targets, context);
const auto validation_loss =
    trainer.loss_batch_with_context(validation_inputs, validation_targets, context);
```

The example permits at most three additional workers plus the caller;
it does not configure or resize the scheduler. The budget must be shared
with other competing or nested operations, not created afresh for each
one. The scheduler configuration must remain stable and both borrowed
objects must outlive the synchronous call. The actual admitted worker
count can be smaller, including zero. A mutable training session is
not made safe for simultaneous updates by this context.

Choose `M3Reference` or `XeonReference` explicitly. These are calibrations
measured on the MacBook Air M3 and Xeon W-2155 reference hosts, not
architecture detection or a performance guarantee on other machines.
Small batches or insufficient permits use the original serial producer.
The Xeon calibration currently selects serial training, with inference
and validation loss independently eligible for parallelism. No change
to snapshot identity, optimizer semantics or checkpoint format is implied.
See the [E8 evidence in the design journal](doc/ann_design.md) for
the measured envelope and residual performance limitations.

The borrowed context is currently C++ only. Python retains its existing
sequential batch API; shared scheduler/budget ownership and lifetime
bindings must be designed before exposing a parallel context there.

## Performance benchmark

Build a Release executable to compare the same three training algorithms on
matched, seeded regression networks:

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel --target benchmark_optimizers
./build-release/benchmarks/benchmark_optimizers \
    --iterations 50 --samples 7 --batch-size 16 --width 32 \
    --seed 42 --seeds 3 --target-loss 0.001 --max-steps 500 \
    --sgd-lr 0.01 --sgd-momentum 0.9 --adamw-lr 0.01 --concurrency 0
```

The optimizer variants are **SGD**, **SGD with classical momentum**, and
**AdamW**. Each variant receives the same initialized 8 -> hidden -> 1 network
and the same fixed synthetic regression batch at each seed. The loss is the
half-squared-error sum over output features averaged across samples; it is
not the usual unscaled mean squared error.

Two experiments are measured independently. The *fixed-step* experiment
reports median nanoseconds per complete training update and the final loss
after `--iterations` updates. The *time-to-target* experiment reports
milliseconds and the number of updates needed to first reach
`--target-loss`, up to `--max-steps`. It includes an extra loss evaluation
after each update, so the timing figures from the two experiments must not
be compared as equivalent operation costs. A target not reached within
the budget is reported as **censored**, including its final loss; it is
not silently omitted or assigned an invented completion time.

Both experiments use one unmeasured warm-up, odd-sample median timing,
rotating optimizer execution order, and reproducibility checks. `--seeds`
runs paired experiments on consecutive initial seeds. The summary reports
hit counts for all seeds, but only summarizes time-to-target when **every**
paired seed reached the threshold. Each optimizer has configurable learning
rate, momentum (SGD only), and weight decay. Defaults do not imply equal
hyperparameter tuning.

Arguments, `--help`, logging and `--concurrency` are handled by Ariadne's
`ThreadingCommandLineInterface`. Native M4 training remains sequential;
only `--concurrency 0` is accepted. A lightweight Debug CI smoke test
checks the benchmark without imposing timing or convergence thresholds.
For meaningful comparisons record compiler, build flags and hardware.

### Native engine baseline (E0)

Build the separate engine benchmark in Release mode and run it locally:

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel --target benchmark_engine
./build-release/benchmarks/benchmark_engine --concurrency 0 --warmups 2 --samples 7 2>&1 | tee ann-engine-baseline.csv
```

The default sweep covers controller-shaped synthetic workloads; it is not
a closed-loop controller qualification. Timing rows report nanoseconds
(median, minimum, maximum, MAD and nearest-rank p95), trial and warm-up
counts and effective workers. Small sample counts are not reliable estimates
of tail latency. The engine is sequential (one effective worker).

For fresh-process profiling of a specific operation, select shape and batch:

```sh
./build-release/benchmarks/benchmark_engine --shape quadrotor --batch-size 64 --operation train_step --concurrency 0 --warmups 2 --samples 11 2>&1 | tee ann-engine-quadrotor-step.csv
./build-release/benchmarks/benchmark_engine --shape cartpole --batch-size 1 --operation infer_single --concurrency 0 --warmups 5 --samples 51 2>&1 | tee ann-engine-cartpole-latency.csv
./build-release/benchmarks/benchmark_engine --shape pendulum --batch-size 64 --operation time_to_target --epochs 20 --dataset-size 1024 --target-loss 0.001 --concurrency 0 --warmups 1 --samples 5 2>&1 | tee ann-engine-pendulum-target.csv
```

Available operations: `infer_batch`, `infer_single`, `input_jacobian`,
`batch_vjp`, `train_step`, `train_epochs`, `time_to_target`.
Single inference and Jacobian require batch size one. Epoch operations
require an epoch budget, and only time-to-target accepts a target loss.
Validation and process peak RSS are diagnostic records on stderr, not timing
rows. Peak RSS includes common setup and verification, and may be unavailable
on some platforms. Keep stderr separate from stdout if consuming strict CSV.
Record checkout SHA, executable hash, compiler, flags and hardware. Compare
the same work and seeds before and after each optimization; do not infer
speedups from CI runners.

### E0 reproducible local campaign and allocation profiling

With Python 3.11+ (standard library only), collect a manifest and separate
timing CSV and diagnostic stderr files. Rebuild first; the script checks
the checkout and executable identity but cannot prove a binary was built
from that checkout. Use a single-configuration Release build.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-release --parallel --target benchmark_engine
python3 benchmarks/run_engine_baseline.py --output ann-e0-evidence --fixed-work
```

Omit --fixed-work to run only the new epoch and time-to-target cases.
The exploratory epoch campaign uses five epochs on 1024 training states
and a separate 256-state validation set, on pendulum (batch 16), cartpole
(batch 64) and quadrotor (batch 64); the pendulum time-to-target case
uses batch 64, target 0.001 and a 20-epoch budget. Failure to reach the
target is a valid censored result. These selections are an initial
subset, not the complete scalability matrix. The script refuses an
existing output directory and preserves failed-run diagnostics. Review
the manifest for local paths before sharing it.

Profile allocations in a separate run, not as timing evidence. Do not
replace global new/delete or add allocator hooks to the production engine.
On macOS with full Xcode, check that the Allocations template is available
(`xcrun xctrace list templates`) and record a single selected operation:

```sh
xcrun xctrace record --template Allocations --output ann-quadrotor-allocations.trace --launch -- \
    "$PWD/build-release/benchmarks/benchmark_engine" --shape quadrotor --batch-size 64 \
    --operation train_step --concurrency 0 --warmups 0 --samples 11
```

Inspect the Allocations trace in Instruments, including allocation counts,
total requested bytes and call stacks. For CPU sampling use Time Profiler
with a longer workload (e.g. train_epochs), in a separate trace.
On Linux, use the optional local heaptrack tool:

```sh
heaptrack ./build-release/benchmarks/benchmark_engine --shape quadrotor --batch-size 64 \
    --operation train_step --concurrency 0 --warmups 0 --samples 11
```

Run heaptrack_print on the generated profile to inspect allocation call
counts, temporary allocations and peak consumers. See
https://github.com/KDE/heaptrack and the local xctrace manual.
Repeat with infer_batch and batch_vjp, matching the shape, batch and trial
count. Profiled processes include setup, resets and verification; classify
allocation stacks by caller and do not divide the process total by trial
count as if it represented pure kernel allocations. Keep symbolized traces
or use a separate optimized build with debug information if necessary.
Record profiler version and build identity separately. Neither profiler
nor the collection script is a production or CI dependency.

### E0 macOS profiling without full Xcode

The native `sample` and `malloc_history` tools can collect the initial
profiling evidence without Instruments. Build with optimization and debug
symbols in a separate directory; do not compare these timings against the
Release baseline.

```sh
cmake -S . -B build-profile -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build-profile --parallel --target benchmark_engine
python3 benchmarks/profile_engine_macos.py --build-dir build-profile --output ann-e0-profile
```

The collector samples a long quadrotor epoch workload and separately logs
malloc/free events and high-water allocations for quadrotor inference,
VJP and training (batch 64, three trials, no warm-ups). It sets
MallocStackLoggingNoCompact only in the allocation-profile child and
uses a benchmark-only stdin handshake after computation, outside timed
regions. Closing stdin releases the process. The default benchmark
never waits. The event logs include setup, resets, verification and
temporary allocations; high-water reports describe live allocations,
not cumulative allocation traffic. The manifest retains failures, build
and executable identities. Native tools may require local permission to
inspect the child; consult `man sample` and `man malloc_history` if an
inspection fails. Do not disable system security or interpret partial
reports as complete evidence. No profiler execution in CI.

Review the output before sharing; malloc event logs may be large.
```sh
tar -czf ann-e0-profile.tar.gz ann-e0-profile
```

### Native scalar dense-kernel baseline (E4)

The separate hot-row benchmark calls the same private checked arithmetic
primitives used by the engine. Build both benchmarks in Release and collect
the engine and kernel sweeps with identified executable hashes:

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-release --parallel --target benchmark_engine benchmark_dense_kernels
python3 benchmarks/run_engine_baseline.py --output ann-e4-evidence --fixed-work --dense-kernels
```

For isolated kernel investigation:

```sh
./build-release/benchmarks/benchmark_dense_kernels --concurrency 0 --width 127 --iterations 4096 --warmups 3 --samples 11
```

The default sweep covers 19 feature widths from 1 to 1024, including odd
widths and SIMD tail cases. It reports affine row, reverse overwrite and
reverse accumulation separately, normalized nanoseconds per row call
(not per feature or network evaluation). Each trial repeats 4096 calls by
default, with bounded varying dyadic coefficients, preallocated operands,
and exact checks outside timing. Reverse destination reset is outside the
timer; row calls and the small loop/observation overhead are inside.
This is hot-row arithmetic, not a cold-cache, matrix throughput or
end-to-end training measurement. Compare identical arguments and compiler
settings across revisions. CI builds the executable but does not measure it.

### Native portable reverse microkernel (E5)

The hot-row benchmark can select a reverse implementation independently of
the production choice: `--reverse-kernel selected` (default), `scalar`,
`portable` or `neon` when compiled for AArch64 with ACLE NEON support. The affine row workload and CSV columns are unchanged; the
selected reverse implementation is reported on stderr. The portable
candidate uses four independent feature lanes and the scalar remainder.
It is not enabled for engine calls pending qualification. For example:

```sh
./build-release/benchmarks/benchmark_dense_kernels --concurrency 0 --reverse-kernel scalar --width 127 --iterations 4096 --warmups 3 --samples 11
./build-release/benchmarks/benchmark_dense_kernels --concurrency 0 --reverse-kernel portable --width 127 --iterations 4096 --warmups 3 --samples 11
```

Compare equal workloads in repeated alternating process order; retain
stderr and executable identity. Short-width variability requires separate
investigation; do not infer SIMD instruction use from source tiling.

The explicit NEON candidate uses two binary64 feature lanes, checked
vector products and fused multiply-add, and a scalar odd-width tail.
It is initially available on ACLE AArch64 builds (AppleClang, Clang,
GCC with NEON); Microsoft ARM64 remains on the existing portable/scalar
paths pending explicit support for its intrinsic header. An unavailable
`--reverse-kernel neon` request is rejected, never silently replaced.
The production engine still selects the scalar reference.

```sh
./build-release/benchmarks/benchmark_dense_kernels --concurrency 0 --reverse-kernel neon --width 127 --iterations 4096 --warmups 3 --samples 11
```

The x86-64 AVX+FMA candidate uses four binary64 feature lanes and a
scalar remainder. It requires both AVX (including OS support for vector
state) and FMA, not AVX2. On GCC/Clang x86-64, only the candidate's
target-specific functions use those ISA extensions; the ordinary
build does not acquire a global AVX requirement. MSVC remains on
scalar/portable paths until a separately compiled ISA implementation
is qualified. Explicit unavailable requests are rejected. The timed
AVX+FMA row call includes its runtime guard and non-inlined call;
do not interpret the shortest-width values as pure SIMD throughput.

```sh
./build-release/benchmarks/benchmark_dense_kernels --concurrency 0 --reverse-kernel avx-fma --width 127 --iterations 4096 --warmups 3 --samples 11
```

### Independent forward output accumulators (E5)

Use `--forward-group scalar|portable|neon|avx-fma` to benchmark only
a four-output affine group with the same canonical row-major weights
and input, preserving bias initialization and increasing feature
order within every output. The portable and AVX+FMA candidates use
four independent accumulators; NEON uses two at a time. ISA availability
and rejection follow the reverse candidate rules. No packing is used;
assembling lanes from different weight rows can cost more than it saves.

```sh
./build-release/benchmarks/benchmark_dense_kernels --concurrency 0 --forward-group scalar --width 127 --iterations 4096 --warmups 3 --samples 11
./build-release/benchmarks/benchmark_dense_kernels --concurrency 0 --forward-group neon --width 127 --iterations 4096 --warmups 3 --samples 11
```

Group mode reports operation `affine_group4`, normalized nanoseconds
per output row, and CSV iterations equal to four times the requested
group iterations. All four row checksums and final results are verified.
The original default sweep and reverse benchmark workload remain
unchanged. Group and reverse selections cannot be combined. Compare
group mode against its own scalar control, not against single-row
timings. No forward candidate is enabled in production yet.

### Matched local SIMD qualification (E5e1)

Build the same revision on each host with a clean Release checkout,
without global ISA flags. Requires Python 3.11+ (baseline digest helper)
and llvm-objdump or objdump.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-release --parallel --target benchmark_dense_kernels
# ARM64 macOS:
python3 benchmarks/run_dense_kernel_comparison.py --isa neon --output ann-e5-arm64
tar -czf ann-e5-arm64.tar.gz ann-e5-arm64
# x86-64 GCC/Clang on Linux/macOS, AVX and FMA required:
python3 benchmarks/run_dense_kernel_comparison.py --isa avx-fma --output ann-e5-x86
tar -czf ann-e5-x86.tar.gz ann-e5-x86
```

Run only the matching host commands. Six balanced candidate-order
rounds, full width sweeps and isolated short cases. Preflight results
are not performance observations. The manifest identifies the measured
binary and contains the exact commands and disassembly identity.
Compare candidates to each host's scalar control, not across hosts.
An unavailable candidate or invalid CSV fails the campaign; retain
partial evidence. Use a fresh output directory for each run. No
performance execution in CI. The engine is still scalar.

### Scalar hardware FMA control (x86 E5e3a)

On a supported GCC/Clang x86-64 build, `scalar-fma` is an explicit
candidate for both `--reverse-kernel` and `--forward-group`.
It uses scalar hardware FMA inside a guarded target-specific
function, without a global ISA compiler flag. Compare baseline
scalar, scalar-fma and avx-fma on the same host to distinguish
hardware-FMA/library-call effects from packed SIMD effects.
The row call includes the guard and target-call overhead.
For forward group mode, `--forward-outputs 1..4` (default 4)
selects output count; operation is affine_groupN, timings and
iterations remain normalized per output row. Compare equal
output counts. The default four-output CSV schema and existing
comparison collector remain compatible; reverse mode retains
the original affine_row control. For example:

```sh
./build-release/benchmarks/benchmark_dense_kernels --concurrency 0 --forward-group scalar-fma --forward-outputs 1 --width 16 --iterations 32768 --warmups 20 --samples 21
./build-release/benchmarks/benchmark_dense_kernels --concurrency 0 --reverse-kernel scalar-fma --width 16 --iterations 32768 --warmups 20 --samples 21
```

The reverse scalar-FMA candidate is selected in production for widths
1..3 on supported GCC/Clang x86-64 builds; packed AVX+FMA is selected
from width 4. The dedicated scalar-FMA forward control remains
experimental. The production forward path uses the guarded AVX-target
scalar tail for one to three outputs and packed AVX+FMA for groups of four.

### Targeted x86 scalar-FMA control and engine qualification (E5e3c)

The x86 control campaign compares baseline scalar, guarded scalar
hardware FMA and packed AVX+FMA on identical feature widths and
forward output counts 1..4. Run only on a native x86-64 Linux/macOS
GCC or Clang Release build with AVX+FMA support; no global ISA flags.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-release --parallel --target benchmark_dense_kernels
python3 benchmarks/run_x86_fma_control.py --build-dir build-release --output ann-e5-x86-fma-control
tar -czf ann-e5-x86-fma-control.tar.gz ann-e5-x86-fma-control
```

Six balanced launch-order rounds, seven feature widths, four forward
output counts and reverse write/accumulate. Preflight results are not
timing observations. The manifest records binary/compiler/host identity,
commands, raw CSV and stderr, and disassembly of the measured executable.
All launches are retained, including slow ones. Compare paired ratios
within host, width, output count and operation. This campaign is
complementary to, not a replacement for, the earlier full E5e2 sweep.

For matched engine qualification, use the E3 scalar reference and
the current E5 checkout. E3 runtime SHA:
54140748c435c0c85250be990f59247a9e08d11d. Keep the current checkout
as E5; do not create a second E5 worktree. From the ANN repository root:

```sh
git worktree add --detach ../ann-e3 54140748c435c0c85250be990f59247a9e08d11d

for dir in ../ann-e3 .; do
    cmake -S "$dir" -B "$dir/build-release" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build "$dir/build-release" --parallel --target benchmark_engine
done
```

After an architecture's production dispatch has changed, run three
alternating paired trials on that host. Use `../ann-e3` for E3 and
`.` for the current E5 checkout, with distinct output directories.
The current main now selects scalar hardware FMA below width 4 and
packed AVX+FMA from width 4. The earlier E3/E5 engine timings predate
this dispatch change and must be repeated before E5 can be qualified.
No cross-host absolute timing comparison. Benchmark only locally,
never in CI. Inspect the loaded ANN shared library, not just the
benchmark driver, before declaring E5 qualified.

### E5 qualification and E6 next steps

E5 is qualified. The ARM64 and x86-64 E3/E5 loaded-library manifests
identify the expected source revisions, clean worktrees and matching
submodule pins. The E3 libraries contain no selected SIMD path; E5
contains the expected NEON and AVX+FMA instructions. All 18 CI checks
on E5 inspector source `01c92f34f18e6ba355d7a246ad7137a4b47afe06`
passed.

The three Xeon end-to-end campaigns produced 243/243 fixed-work wins
for E5, with a median E5/E3 speedup of 3.31x. Epoch and time-to-target
workloads also favored E5. Do not repeat the ARM or Xeon performance
campaigns.

E6 begins with a packed affine-panel candidate and isolated
pack-plus-compute benchmark. It will preserve the per-output
bias-first, increasing-feature checked-FMA sequence, use bounded
scratch, and keep direct E5 kernels as fallback until host-local
measurements justify shape dispatch. No external CPU backend, JIT,
fast-math or threading is introduced in E6; threading remains E8.

### E6a1 candidate status

Experimental packed affine panels now have portable, NEON and guarded
AVX+FMA candidates and E5 oracle tests. Production dispatch is unchanged.
The E6a1 functional CI is green; the E6a2 local benchmark collector is now available.
Temporary ARM64 reference: MacBook Air Mac15,13 (Z1JC000ENT/A),
Apple M3, 8 CPU cores (4P+4E), 10 GPU cores, 24 GB unified memory,
Metal 4. Keep M3 results separate from M2 Ultra and record power and
thermal conditions automatically.


### E6a3b2 local register-blocking campaign

The initial E6a2 campaigns are complete on M3 and Xeon; do not rerun
them independently. The E6a3b1 register-blocked kernel has passed
all 18 functional CI checks. The new benchmark compares the same
E5 direct and original packed paths with a two-sample packed
microtile. After E6a3b2 compile CI is green, from ANN repository root:

```sh
git pull --ff-only origin main
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-release --parallel --target benchmark_packed_affine
python3 benchmarks/run_packed_affine.py --build-dir build-release --output ann-e6a3b2-m3
tar -czf ann-e6a3b2-m3.tar.gz ann-e6a3b2-m3
```

On Xeon, replace the output and archive stem with ann-e6a3b2-x86.
Use fresh directories. The default campaign adds odd batch size 3,
uses all six orders for the three full-layer candidates and for
the first-panel diagnostics, and records the actual disassembly,
hardware and power conditions. On M3 use AC power and disable Low
Power Mode. Keep host results separate. The first-panel diagnostics
are not full-layer timings. No timing in CI or production dispatch
change. The two-round option is exploratory only.


### E6c3d shared production batch dispatch (2026-12-31)

The native CPU batch inference and training entry points now use the
same conservative whole-network dispatch policy. On a supported NEON
or runtime AVX+FMA host, eligible even batches use the bounded
PackedPair P16 path; unsupported capabilities and shapes retain the
sample-major E5 path. The policy remains internal: there is no public
backend selector, and single-sample inference and derivative APIs are
unchanged. Loss evaluation uses the same dispatched batch inference.

The fixed E5 controls remain available to the maintainer benchmark.
For batch inference and one-step training, `--forward-path e5` forces
the sample-major reference and `--forward-path candidate` exercises
the public automatic path. Direct and explicit packed modes remain
experimental controls. E6c3b's focused M3 and Xeon evidence supports
the current envelope, but this integration is not the E6d end-to-end
performance qualification. Fixed-work, epoch/time-to-target and
memory comparisons remain required; no benchmark runs in CI.


### E6d matched E3/E5/production-dispatch qualification

E6d compares the E3 reference, forced sample-major E5, and public
automatic dispatch on the same host. It includes fixed batch inference
and one-step training, fixed-epoch training, held-out time-to-target,
and per-process peak RSS. The E3 checkout is pinned to
54140748c435c0c85250be990f59247a9e08d11d; E5 and candidate use
the same current Release binary, with --forward-path e5 and
--forward-path candidate. Epoch datasets are exact multiples of the
batch size. The E5 arm forces sample-major training and validation
loss; the candidate arm uses public automatic dispatch for both.
The collector requires bitwise-identical E5/candidate epoch outcomes.
A censored target run is retained but is not reported as a successful
time-to-target comparison.

Create a separate E3 worktree and build both checkouts independently.
CMake initializes only the dependencies required by each checkout:

    git worktree add --detach ../ann-e3 54140748c435c0c85250be990f59247a9e08d11d
    cmake -S ../ann-e3 -B ../ann-e3/build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build ../ann-e3/build-release --parallel --target benchmark_engine
    cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build build-release --parallel --target benchmark_engine
    python3 benchmarks/run_engine_dispatch.py --build-dir build-release --e3-build-dir ../ann-e3/build-release --output ../ann-e6d-m3
    tar -czf ../ann-e6d-m3.tar.gz -C .. ann-e6d-m3

Use a fresh output/archive stem on each host (for example
ann-e6d-xeon). Default three balanced rounds; six rounds are
available with --rounds 6. Keep M3 and Xeon evidence separate.
Inspect all paired observations, adverse rounds, RSS and target
censoring; process peak RSS is a high-water mark, not isolated
operation allocation accounting. No performance execution in CI.


### E6d Xeon focused regression retest

The E6d archives show a specific Xeon W-2155 concern: multidimensional
B64 one-step training was slower than E5 in two of three rounds,
while inference and multi-epoch training were positive. Before
changing the shared dispatch policy, repeat only the two outlier
workloads in a six-round, three-mode retest (E3, forced E5, automatic
candidate). The collector refuses non-Linux, non-x86-64 hosts and
checks the reported CPU model is Xeon W-2155. All six permutations
of the three launch positions are used once; every case therefore
has six observations per mode and balanced launch positions.

From the Xeon repository root, after pulling main and building the
pinned E3 worktree plus current Release benchmark_engine:

    python3 benchmarks/run_engine_dispatch.py --focused-xeon --build-dir build-release --e3-build-dir ../ann-e3/build-release --output ../ann-e6d-xeon-focused
    tar -czf ../ann-e6d-xeon-focused.tar.gz -C .. ann-e6d-xeon-focused

The focused campaign has 36 measured processes (two cases, three
modes, six rounds). It retains each process CSV/stderr, timing
distribution, peak RSS, build identity, executable hashes and energy
conditions. No preflight or CI timing is added. Do not compare
absolute times with M3. If multidimensional B64 training regresses
again, profile forward-trace production, reverse sweep and optimizer
update separately before changing dispatch. The existing policy
remains unchanged pending this evidence.


### E6d4 Xeon training phase diagnostics

The optional instrumented benchmark records each measured Runner
trial, separating traced forward/packing, loss/cotangents, reverse
sweep, optimizer update/commit and timed held-out validation.
Phase totals for fixed epochs sum all training calls in the trial;
the residual includes uninstrumented work and timer overhead.
Preparation and verification remain outside timing. No timing
calls are enabled in ordinary training.

From the current ANN repository root on Xeon W-2155, after pulling
main, configure and rebuild the current Release executable:

    cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build build-release --parallel --target benchmark_engine
    python3 benchmarks/run_engine_phase_diagnostics.py --build-dir build-release --output ../ann-e6d-xeon-phases
    tar -czf ../ann-e6d-xeon-phases.tar.gz -C .. ann-e6d-xeon-phases

No E3 build is needed for this diagnostic. Use a new output directory
if a prior run was interrupted. The collector executes 24 processes
(two cases, two modes, six balanced rounds), seven measured trials
and two warmups each, and validates all 168 raw trial rows against
the original CSV statistics. Both modes use the same executable.
The one-step oracle compares loss, parameters and optimizer moments
bitwise; the epoch campaign compares reported validation records
across modes. Phase timing can perturb the workload: use these data
to localize variations, not as final uninstrumented speedup claims.
No diagnostic performance execution in CI.


### E6d5 final uninstrumented Xeon comparison

The phase diagnostic localized the median improvement to forward
production; intermittent slow trials were not isolated to that phase.
The final gate compares the same two training workloads without phase
timers, in the normal inherited CPU affinity and with one allowed
logical CPU pinned. Six rounds per stratum, E5 and candidate from
the same Release binary, seven measured trials and two warmups per
process. All 48 processes and 336 individual measured trials are kept.
No E3 build is required.

From the ANN checkout root on Xeon W-2155:

    git pull --ff-only origin main
    cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build build-release --parallel --target benchmark_engine
    python3 benchmarks/run_engine_final_dispatch.py --build-dir build-release --output ../ann-e6d-xeon-final
    tar -czf ../ann-e6d-xeon-final.tar.gz -C .. ann-e6d-xeon-final

The collector defaults to the lowest inherited allowed CPU with readable
core/SMT topology; optionally select another with --cpu. It verifies
effective affinity, retains the SMT sibling list (not reserved or
isolated), raw trials and process CPU usage/context switches/page
faults. Main-thread migration counter and sysfs frequency endpoint
snapshots are collected where available; unavailable values are null.
These are not trial-level hardware counters or proof of clock stability.
No root, governor changes, or system-wide affinity changes are needed.
Do not start the collector inside taskset with a single allowed CPU.
Use a fresh output directory if a prior attempt was interrupted.
No performance execution in CI.


### E7d matched E6/E7 activation qualification

Run on each maintainer host independently (macOS ARM64 and Ubuntu
x86-64). E6 is pinned to d1efd040864f9e58244a7da7ee3555ff975cd117;
E7 runtime sources are pinned to 268a79da37e1b4a8f55961b03e0ba511098ebc8c.
Use the same current harness and CMake hook for both separate
Release worktree builds; CMake 3.19+ and Python 3.11+ are required.
From the current ANN repository root:

    git pull --ff-only origin main
    git worktree add --detach ../ann-e6 d1efd040864f9e58244a7da7ee3555ff975cd117
    hook="$PWD/benchmarks/e7_common_harness.cmake"
    cmake -S ../ann-e6 -B ../ann-e6/build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_PROJECT_AriadneAnn_INCLUDE="$hook"
    cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_PROJECT_AriadneAnn_INCLUDE="$hook"
    cmake --build ../ann-e6/build-release --parallel --target benchmark_engine
    cmake --build build-release --parallel --target benchmark_engine

If ann-e6 already exists, verify its exact checkout instead of
recreating it. Keep the two builds separate, with the same compiler,
configuration and no loader overrides. CMake initializes needed
dependencies. Do not edit historical sources. The hook remains in
the cache; use -U CMAKE_PROJECT_AriadneAnn_INCLUDE on a subsequent
ordinary configuration if desired.

    python3 benchmarks/run_engine_e7.py --build-dir build-release --e6-build-dir ../ann-e6/build-release --output ../ann-e7-qualification
    tar -czf ../ann-e7-qualification.tar.gz -C .. ann-e7-qualification

Use a distinct archive name per host and a fresh output directory
for any retry. The collector performs untimed library probes before
and after the campaign, checks the common source and normalized
compile commands, Release configuration and dependency pins,
and records actual loaded ANN library and executable hashes.
It runs 47 cases, four balanced rounds (376 processes, 2632
measured trials, two warmups per process). It verifies raw trial
statistics, path markers, exact binary result and workload hashes
and epoch records, rejecting mismatches instead of calculating
a speedup for them. The digest covers the final verified trial;
existing per-trial oracles remain in force. Peak RSS is not
allocator accounting. All data are host-local; no CI timing runs.


### E7d3 focused three-build epilogue isolation

After the full E7d comparison, reuse the existing E6 and current
E7c2 builds and add only the E7c1 historical runtime. The current
checkout can include benchmark/documentation commits, but its runtime
trees must still match E7c2. Use the same common harness and exact
generator/compiler/settings as in the full campaign. From the ANN root:

    git pull --ff-only origin main
    git worktree add --detach ../ann-e7c1 8ef1d68215d64935547817a241636e9b6c22302a
    hook="$PWD/benchmarks/e7_common_harness.cmake"

On macOS M3 (existing E6 build-release-ninja, E7 build-release):

    cmake -S ../ann-e7c1 -B ../ann-e7c1/build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_PROJECT_AriadneAnn_INCLUDE="$hook"
    cmake --build ../ann-e7c1/build-release --parallel --target benchmark_engine
    python3 benchmarks/run_engine_e7.py --build-dir build-release --e6-build-dir ../ann-e6/build-release-ninja --e7c1-build-dir ../ann-e7c1/build-release --output ../ann-e7-isolation-m3
    tar -czf ../ann-e7-isolation-m3.tar.gz -C .. ann-e7-isolation-m3

On Xeon (existing E6 and E7 build-release):

    cmake -S ../ann-e7c1 -B ../ann-e7c1/build-release -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_PROJECT_AriadneAnn_INCLUDE="$hook"
    cmake --build ../ann-e7c1/build-release --parallel --target benchmark_engine
    python3 benchmarks/run_engine_e7.py --build-dir build-release --e6-build-dir ../ann-e6/build-release --e7c1-build-dir ../ann-e7c1/build-release --output ../ann-e7-isolation-xeon
    tar -czf ../ann-e7-isolation-xeon.tar.gz -C .. ann-e7-isolation-xeon

If ann-e7c1 exists, verify its exact checkout instead of recreating it.
The existing builds may be reused because this increment changes only
the collector and documentation, not the harness or numerical sources.
If their compiler/configuration or identities changed, resolve those
differences before measuring. Do not remove the previous archives.

The focused campaign is selected by --e7c1-build-dir; without it the
original full two-build protocol is retained. It selects 15 existing
cases, six permutations of the three launch orders per case,
270 measured processes, 90 matched three-build blocks and 1890
raw trials per host. Seven trials and two warmups per process, as
before. Each block contains E6/E7c1, E7c1/E7c2 and E6/E7c2 ratios;
the legacy speedup_e6_over_e7 field in isolation denotes E6/E7c2.
The same numerical fingerprints must match across all three builds
and rounds. The existing loader probes and build/configuration gates
apply to all three. No phase instrumentation or CI timing.

### E7d4 focused three-build phase diagnostics

Reuse the three already-built E6/E7c1/E7c2 executables from E7d3.
No new worktree or reconfiguration is needed if the builds and
common harness are unchanged. This is a separate instrumented
campaign; do not combine its timings with E7d3 uninstrumented
performance evidence. From the ANN repository root:

    git pull --ff-only origin main

On M3:

    python3 benchmarks/run_engine_e7.py --phase-diagnostics --build-dir build-release --e6-build-dir ../ann-e6/build-release-ninja --e7c1-build-dir ../ann-e7c1/build-release --output ../ann-e7-phases-m3
    tar -czf ../ann-e7-phases-m3.tar.gz -C .. ann-e7-phases-m3

On Xeon:

    python3 benchmarks/run_engine_e7.py --phase-diagnostics --build-dir build-release --e6-build-dir ../ann-e6/build-release --e7c1-build-dir ../ann-e7c1/build-release --output ../ann-e7-phases-xeon
    tar -czf ../ann-e7-phases-xeon.tar.gz -C .. ann-e7-phases-xeon

Four Tanh workloads (Quadrotor step, Multidimensional step and
five epochs, Cartpole five epochs), each with automatic candidate
and forced sample-major E5 paths, B64. Six balanced three-build
orders, eight cases, 144 measured processes, 48 three-build
blocks and 1008 individual phase trials per host. Seven measured
trials and two warmups per process. Keep all raw phase samples,
phase medians and signed phase-median differences, residual,
work counts and epoch validation. All three builds and both
paths must match workload and final-result fingerprints.
The final validation pass is timed for fixed epochs; the initial
validation is preparation outside Runner timing. Trace allocation,
input checking and prediction production are included in the
forward/packing timer. Individual phase medians need not sum
to the median total. Process RSS includes diagnostic/oracle
overhead and is not an allocation measurement. The existing
phase-only CLI does not emit the raw-samples affinity markers.
No production changes, no CI timing runs.

### E7d5a earlier-change and optimizer diagnostics

Use the existing E6 and E7c1 builds, and add E7a and E7b only.
The current checkout supplies the unchanged common harness and
collector; its E7c2 executable is not used in this campaign.
From the ANN checkout root, on each host:

    git pull --ff-only origin main
    git worktree add --detach ../ann-e7a abb38397e2aa8c99bc85edaa30cccc8c802b2009
    git worktree add --detach ../ann-e7b 79b0649920675a23ada7614e06485da954089bda
    hook="$PWD/benchmarks/e7_common_harness.cmake"

Use generator Ninja on M3 or "Unix Makefiles" on Xeon, consistent
with the existing E6/E7c1 builds:

    generator=Ninja
    # On Xeon instead: generator="Unix Makefiles"
    for revision in e7a e7b; do
        cmake -S "../ann-$revision" -B "../ann-$revision/build-release" -G "$generator" -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_PROJECT_AriadneAnn_INCLUDE="$hook" &&
        cmake --build "../ann-$revision/build-release" --parallel --target benchmark_engine || break
    done

If either worktree exists, verify its pinned SHA instead of
recreating it. Do not mix generators or compiler settings.

On M3:

    python3 benchmarks/run_engine_e7.py --phase-diagnostics --e6-build-dir ../ann-e6/build-release-ninja --e7a-build-dir ../ann-e7a/build-release --e7b-build-dir ../ann-e7b/build-release --e7c1-build-dir ../ann-e7c1/build-release --output ../ann-e7-earlier-m3 &&
    tar -czf ../ann-e7-earlier-m3.tar.gz -C .. ann-e7-earlier-m3

On Xeon:

    python3 benchmarks/run_engine_e7.py --phase-diagnostics --e6-build-dir ../ann-e6/build-release --e7a-build-dir ../ann-e7a/build-release --e7b-build-dir ../ann-e7b/build-release --e7c1-build-dir ../ann-e7c1/build-release --output ../ann-e7-earlier-xeon &&
    tar -czf ../ann-e7-earlier-xeon.tar.gz -C .. ann-e7-earlier-xeon

Four revisions, four balanced Williams sequences per case (each
revision occupies every launch position and each directed adjacent
pair occurs once), the same eight diagnostic cases as E7d4, seven
measured trials and two warmups: 128 measured processes, 32 matched
four-build blocks, 896 measured trials per host. Retain the six
pairwise phase and elapsed contrasts, exact fingerprints, raw data
and original build/loader gates.

For each measured child, capture whole-process CPU seconds,
minor/major page faults and voluntary/involuntary context switches.
These counters include startup, preparation, warmups, verification
and teardown and cannot identify the optimizer phase or allocation
sites. Record inherited allocator environment; do not change it.
On Linux, also retain training.cpp object SHA-256, relocation-aware
object disassembly, symbol table, loaded ANN shared library
disassembly and symbol tables after the timed campaign; record tool
versions, failures and missing tools. GNU objdump and nm (binutils)
are useful for this inspection. The object must be the one named
by the compile database and its hash must remain unchanged.
Code identity needs inspection of instructions, relocations and
linked symbols, not raw address-dependent disassembly equality.
No allocator interposition, privileged profiling or system tuning.
A controlled allocator-policy experiment remains a separate next
step if the onset evidence warrants it. No performance work in CI.


### E7d6 controlled Xeon allocator experiment

Reuse the existing E7b and E7c1 Unix Makefiles Release builds.
No compilation or M3 run is needed if the builds are unchanged.
From the ANN checkout root:

    git pull --ff-only origin main
    python3 benchmarks/run_engine_e7_allocator.py --output ../ann-e7-allocator-xeon &&
    tar -czf ../ann-e7-allocator-xeon.tar.gz -C .. ann-e7-allocator-xeon

The collector requires Linux/glibc and Xeon W-2155, an unmodified
allocator/loader environment, matched compile settings and common
harness, and the historical pinned revisions. It compares default
glibc against GLIBC_TUNABLES=glibc.malloc.mmap_threshold=524288
for each child only. It does not change the shell, system or
production settings. Six existing B64 cases (Quadrotor step,
Multidimensional five epochs, Cartpole five epochs, each in both
forward paths), four balanced Williams sequences, 96 processes,
24 matched four-arm blocks and 672 measured phase trials.
Whole-child page faults, phase medians, raw records, RSS and
numerical equivalence are retained, including the revision-by-policy
interaction. Optional strace runs follow the timed campaign,
one process per candidate case and arm (12 extra processes),
retaining mmap/munmap/brk/mremap/madvise logs and digests.
No traced duration is used as performance evidence. Missing or
failed tracing is reported; --skip-strace explicitly opts out.
Use a fresh output directory for a retry, preserving partial data.
No privileged installation or tuning is required; if strace is
already available it will be used. No CI timing.

### E7d7 reusable training trace qualification

Use the existing E6 build and create a separate historical E7c2
worktree before rebuilding the current checkout. The current runtime
must match E7d7a ff4c7ff0c7bbceaa57e47c8b9a6b449a588d1c81
(src/include/ss/CMakeLists trees, so test/documentation fixes are
permitted). The common harness is unchanged. From the ANN root:

    git pull --ff-only origin main
    git worktree add --detach ../ann-e7c2 268a79da37e1b4a8f55961b03e0ba511098ebc8c
    hook="$PWD/benchmarks/e7_common_harness.cmake"
    generator=Ninja
    # On Xeon instead: generator="Unix Makefiles"
    cmake -S ../ann-e7c2 -B ../ann-e7c2/build-release -G "$generator" -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_PROJECT_AriadneAnn_INCLUDE="$hook" &&
    cmake --build ../ann-e7c2/build-release --parallel --target benchmark_engine &&
    cmake -S . -B build-release -G "$generator" -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_PROJECT_AriadneAnn_INCLUDE="$hook" &&
    cmake --build build-release --parallel --target benchmark_engine

If ann-e7c2 already exists, verify its exact checkout first.
Rebuild current consumers because the session private layout changed.
Reuse the existing E6 executable only if its source/build identities
and common harness still match.

On M3:

    python3 benchmarks/run_engine_e7.py --e6-build-dir ../ann-e6/build-release-ninja --e7c2-build-dir ../ann-e7c2/build-release --output ../ann-e7-reuse-m3 &&
    tar -czf ../ann-e7-reuse-m3.tar.gz -C .. ann-e7-reuse-m3

On Xeon:

    python3 benchmarks/run_engine_e7.py --e6-build-dir ../ann-e6/build-release --e7c2-build-dir ../ann-e7c2/build-release --output ../ann-e7-reuse-xeon &&
    tar -czf ../ann-e7-reuse-xeon.tar.gz -C .. ann-e7-reuse-xeon

Default allocator environment only. Fifteen cases: Quadrotor,
Multidimensional and Cartpole B64 Tanh cold steps and five epochs
(80 updates on one session), both candidate and forced sample-major;
Stress B64 Tanh step and Cartpole B64 ReLU/Identity candidate steps.
Six permutations per case, 270 processes, 90 three-build blocks,
1890 measured trials per host. Seven trials and two warmups as before.
A cold step includes initial trace allocation; epoch timing includes
the first update and subsequent reuse, dataset batch construction
and final validation. It does not isolate a warm single-step latency.
Preserve raw timing, exact numerical fingerprints, all three matched
ratios, RSS and whole-child CPU/fault/context-switch counters.
Optional --phase-diagnostics with a DIFFERENT output directory
runs the same matrix separately, with phase medians rather than
uninstrumented speedup fields. Do not mix the two campaigns or
change allocator tunables. No CI timing runs.
