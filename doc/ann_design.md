# ANN: design objectives and initial architecture

## Status and scope

This document records the initial design decisions for the `ariadne-cps/ann`
repository. It is a design journal and roadmap, **not** a claim that the
features below have already been implemented. The initial repository bootstrap established build infrastructure and smoke
bindings. M1 implements canonical network topology and frozen binary64 snapshots;
M2 implements approximate native CPU inference, and M3 implements native CPU
reverse-mode derivatives. Training, persistence, and validation remain planned.

Ariadne ANN aims to provide an autonomous, portable, CPU-first C++20
framework for neural-network inference and learning. Its distinctive goal is
to preserve enough mathematical structure to support validated computation,
structural guarantees, and rigorous analysis by the rest of Ariadne.

The primary applications are dense feed-forward controllers and candidate
barrier, Lyapunov, and related certificate functions for dynamical systems.
Neural is not intended to become a competing general-purpose deep learning
ecosystem, nor to own the system-level proof workflow.

## Dependency and responsibility boundaries

Production depends on **Threading** (and its Logging/Utility transitive
dependencies) and **Configuration** for CMake. Function is deliberately
not part of the Neural dependency graph. Python bindings use the standalone
PythonCommon/pybind11 facilities; Testing remains test-only. Git-submodule commits must be consistent
across all shared transitive paths.

- **Neural owns:** network architecture, parameters, activations, CPU
  inference, training, neural-specific numerical bounds, structural constraints,
  transfer learning, model serialization, and portable backend interfaces.
- **Symbolic/Function own:** expression manipulation and mathematical
  function abstractions. Their ANN integration belongs in the future
  `neural-set` repository, which depends on Neural and Symbolic;
  Neural must not depend on Function or Symbolic.
- **Threading owns:** generic task scheduling, parallel loops, fixed-block
  reductions, cancellation and concurrency budgeting. Neural determines
  DNN-specific workload partitioning, buffering, and synchronization.
- **Reasoning owns:** formulation and proof of properties, neural safety
  verification, system-level controller/barrier synthesis, solver orchestration,
  counterexample-guided inductive synthesis (CEGIS), and composition with
  System, Evolution, SMT, SAT, and other reasoning components.
- **SMT owns:** general bounded-real constraint solving and logical result
  semantics. Neural has **no direct SMT dependency**.

Neural's evaluated networks, enclosures, derivatives, and structural
properties must be usable by Reasoning, preferably through existing Function
interfaces. A neural-specific adapter may be implemented in Reasoning; Neural
must not depend on Reasoning or on any solver.

No direct production dependency on Linear Programming, Nonlinear Programming,
Constraint Solving, System, or Evolution is needed at bootstrap. Some future
training algorithms may justify optional, directly pinned optimization
dependencies. Such a decision must follow a concrete use case and a DAG
consistency review, not the mere existence of a solver.

## Architectural principles

1. **One canonical model.** Network topology, layer metadata, activation
   definitions, parameter tensor shapes/layout, and parameter values have
   an unambiguous, backend-independent representation.
2. **Separate model from execution.** The canonical network and its parameter
   snapshot are independent from backend-owned tensors, execution graphs,
   devices, and optimizer state. Approximate CPU, validated Ariadne, LibTorch,
   and MLX must implement compatible model semantics; they need not use the
   same algorithms, memory layout, derivatives, or numerical precision.
   An optimized floating-point backend is not a certified implementation.
3. **Use dedicated dense kernels where appropriate.** The native CPU engine
   needs efficient batched forward/backward propagation and gradients with
   respect to trainable parameters. External backends should use their own
   tensor operations, autodiff and optimizers rather than emulate the native
   backpropagation engine. Function's reverse differentiation can help with
   interoperability or checking, not as the default DNN training engine.
4. **No mandatory external machine-learning runtime.** The portable
   implementation relies on standard C++20 and the existing Ariadne stack.
   LibTorch and MLX are optional, independently compiled C++ integrations,
   isolated from core public headers and validated execution. The backend
   abstraction must be defined before implementing native CPU inference.
5. **Preserve mathematical evidence.** Approximate results, rigorous interval
   enclosures, and proven structural properties must never be conflated.
   Failure to prove a property is not proof of its negation.
6. **Minimize premature abstractions.** The first implementation targets
   sequential dense feed-forward networks; general tensor/autograd engines,
   convolutions, recurrent models and attention are outside the initial scope.

## Multi-backend model and execution architecture

**Design decision (2026-11-03; specified, not yet implemented):** The
general neural-network abstraction is a backend-independent *model definition
and parameter snapshot*, with several materially different execution
implementations. A common public facade is desirable; a common internal tensor
engine, universal autodiff tape, or base class inherited by all backend
tensors is not. In particular, native CPU implementation details must not
become assumptions of the PyTorch and MLX integrations.

### Three conceptual layers

1. **Model and parameter semantics (backend-neutral):** immutable topology
   and activation descriptors; dimension and parameter-shape validation;
   layer and parameter identities; semantic restrictions and structural
   constraints; explicit weight and bias order; parameter-value format;
   serialization and frozen model identity. The canonical model contains
   no `torch::Tensor`, `mlx::core::array`, device handle, task pool, or
   execution graph.
2. **Backend-specific execution and learning:** a lightweight C++ facade
   dispatches a *whole evaluation, derivative request, or training step* to
   a backend implementation or execution session. The native CPU backend
   can use Ariadne arrays and specialized loops; LibTorch uses the PyTorch
   C++ frontend; MLX uses the MLX C++ array/transformation API; validated
   evaluation uses Ariadne's rigorous arithmetic. Do not insert virtual
   calls or canonical-tensor conversions into individual neuron operations.
3. **Backend-independent orchestration:** inference and training requests,
   loss and optimizer *descriptors*, checkpoint policies, freeze masks, and
   test reporting refer to model semantics. Their implementation is delegated
   to the selected backend, which may reject unsupported capabilities.
   A universal `Optimizer` instance or identical internal optimizer state
   across runtimes is explicitly **not** required.

Illustrative control flow (not a committed C++ API):

```text
                CanonicalNetwork + ParameterSnapshot
                                   |
                    Backend selection / capabilities
                                   |
        +--------------------------+------------------------+
        |             |            |                       |
    Native CPU    Ariadne validated    LibTorch C++       MLX C++
        |             |            |                       |
    inference     interval bounds    inference/train    inference/train
    training      derivative bounds  native autograd     native autodiff
    backprop      no default train   native optimizer    native execution
        |             |            |                       |
        +-------------+------------+-----------------------+
                      |
          explicit parameter export / snapshot
                      |
            Function-compatible frozen view
                      |
          Reasoning verification (outside Neural)
```

Each implementation may privately compile or cache an efficient model
representation. Cache keys must include model topology, parameter snapshot
identity, numeric type, device, and every option that affects execution
semantics. Training updates a backend's mutable working parameters; exporting
a frozen snapshot is an explicit operation. It must not silently mutate a
previously exported snapshot or invalidate an already established certificate
without recording that change.

### Planned backend capabilities

The following table states intended development targets, **not functionality
present in the repository at this date**.

| Backend | Approximate inference | Training/derivatives | Rigorous enclosures | Dependency |
| --- | --- | --- | --- |
| 2026-11-03 | Layout and README correction | Implemented; CI pending | Relocated the CPU inference public header to `include/ann/inference.hpp` and source to `src/inference.cpp` (no nested folders). Updated CMake and include directives. README now lists only actual capabilities and dependencies and adds the standard five workflow badges and Codecov badge. No inference behavior changed; test/build CI still required. | --- |
| Native CPU | Yes, reference and optimized implementations | Manual backpropagation and native optimizers | No, unless executed through a validated evaluator | Existing Ariadne dependencies only |
| Ariadne validated | Rigorous input/output evaluation | Validated input derivative enclosures; no default optimizer | Yes, with stated arithmetic/domain hypotheses | Existing Ariadne numerical stack |
| LibTorch | Yes | PyTorch C++ autograd and optimizers, subject to capability checks | No | Optional LibTorch integration |
| MLX | Yes | MLX C++ differentiation and framework-native training steps, subject to capability checks | No | Optional Apple/MLX integration |

Capability negotiation must be explicit and feature-granular: operations,
activations, data types, device, batch support, gradient mode, training,
serialization/conversion and validated computation. Unsupported combinations
must fail clearly or require an *explicit* fallback; they must never silently
lose requested validation guarantees. Backend support must be confirmed by
builds and tests against selected library versions, not guessed from the
existence of a Python API.

The first public facade should make backend selection and capabilities
observable but keep the exact class names provisional until M1 tests its
requirements. Internal implementations may use compile-time templates,
type-erasure or PIMPL as convenient. Do **not** force a virtual per-layer
or per-scalar interface, a generic high-level tensor language, or a dependency
on LibTorch/MLX just to build a native-only consumer.

### M1 implemented contracts and explicit limitations

The M1 C++ public API is in `include/ann/network.hpp` and
`include/ann/backend.hpp`; implementations are confined to
`src/network.cpp` and `src/backend.cpp`. Declarations are documented with
Doxygen, including exceptions, mathematical indexing and implementation
limits. The existing `include/ariadne-ann.hpp` umbrella includes both.

- `NeuralNetwork(input_dimension, layers)` requires a positive input
  dimension and at least one dense layer, with a positive output dimension
  and a recognized elementwise activation at each layer. A zero-layer or
  zero-dimensional network is unsupported; this is a deliberate initial
  restriction rather than silently modeling an identity network.
- Every layer's `weights_offset` denotes a row-major logical
  `[outputs, inputs]` array, followed immediately by its bias vector
  starting at `biases_offset`. All counts and offsets are checked for
  `size_t` overflow *before* allocating parameter arrays. Activation
  evaluation itself is not yet implemented.
- `NeuralParameterSnapshot` owns a frozen copy or moved instance of
  its topology plus an exact-length vector of finite `double` values.
  Copying or exporting it produces independent values. In this phase
  binary64 values are the canonical approximation parameter format;
  future exact/validated parameter representations must be separately
  specified, not silently converted. Signed zero is preserved.
- `NeuralExecutionSession` owns its imported frozen snapshot.
  Only `NativeCpu` is currently marked available; only
  `ImportSnapshot` is marked supported. Selecting AriadneValidated,
  LibTorch or MLX raises an error rather than silently falling back.
  Calling `require(Inference)`, `require(Training)` or
  `require(ValidatedBounds)` on the CPU session raises an error. These
  capability results must be updated **only alongside actual backend
  implementation and its tests**.
- Python bindings expose the same metadata and snapshots, with exported
  parameter vectors returned as Python-owned copies, not borrowed
  mutable storage. The tutorial examples illustrate construction and
  capability inspection, **not** forward inference.

The native session currently stores the snapshot directly, with no
backend-specific graph, execution cache or device state. An execution
request interface may be added in M2, and a mutable training workspace in
M4; neither should alter the frozen snapshot semantics.

**Validation commands for this increment:**

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug -DWARNINGS_AS_ERRORS=ON
cmake --build build --parallel --target tests
ctest --test-dir build --output-on-failure
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel --target ariadne-ann bindings
```

Test files added in M1: `tests/test_network.cpp`,
`tests/test_backend.cpp`, and `python/tests/test_network.py`.
These cover indexing, validation, overflow, finite parameters, copies,
rejection of unavailable backends, and capability declarations.
The existing Python CTest command now discovers the full
`python/tests/` directory.

At authorship, compiling the full Ariadne stack locally was not possible
because the execution environment could not resolve github.com to fetch
Git submodules. CI is the independent compilation and runtime gate.
The existing GCC coverage failure due to an unused `include/*` pattern
is unchanged; as previously agreed, this phase does not suppress it.

### Representation, conversion and numerical contracts

Define the canonical dense affine operator as
`y[o] = bias[o] + sum_i weight[o,i] * input[i]`, with
`weight` shaped `[out_features, in_features]`. Define batched inputs
as logical `[batch, features]`. These are **logical indexing contracts**,
not a requirement that every runtime stores tensors identically.

- Specify element type/precision, array orientation, parameter ordering,
  strides, activation conventions, and treatment of non-finite values.
  Each adapter must map the canonical format to its native representation.
- Store canonical checkpoints using a documented, backend-independent
  representation that can preserve the intended numeric values/bit patterns.
  External framework checkpoints and optimizer states may be supported as
  separate, backend-specific artifacts; they do not replace the canonical
  interchange format.
- Parameter transfer is explicit. Materialize asynchronous/lazy data and
  synchronize devices as needed; report precision conversions and reject
  unsupported dtypes rather than silently losing mathematical information.
  A conversion that changes parameters produces a distinct snapshot.
- Checkpoints used for validation identify the *frozen* model and semantic
  activation behavior, not an opaque external execution graph. Rigorous
  validation starts from explicitly represented parameter values and
  rounding assumptions, **not** from an unvalidated GPU output.
- Mathematical equivalence and bounded approximate numerical error are
  the interoperability goal, not bitwise equality across CPU, CUDA, Metal
  or differing execution orders. Optimizer trajectories may diverge.
- Distinguish input derivatives, parameter gradients, reverse-mode
  vector-Jacobian products and full Jacobians. The backend advertises
  which are supported. ReLU and other nonsmooth activations require
  documented derivative conventions.

### Model exchange and persistence format decision (2026-11-03)

**Status: design agreed; JSON/Safetensors implementation in M5.** There are two separate
interfaces with different purposes:

- **Portability: ONNX.** Import/export supported model graphs using the
  public ONNX specification. Initially support the exact sequential dense
  topology and activation set actually implemented by Neural, with explicit
  weight orientation, bias semantics, operator/opset handling, and data type
  conversion. Unsupported graph constructs or semantically incompatible
  operators must fail with an informative error, never silently approximate
  or discard parts of a model. No mandatory ONNX runtime dependency is
  introduced into the Neural core.
- **Canonical storage: JSON + Safetensors.** Persist Neural
  topology, activations, declared numeric representation, tensor
  names/shapes, semantic conventions, and compatibility metadata in a
  documented JSON manifest. Store weights and biases in an open
  Safetensors file, not an executable pickle or a new ad hoc binary
  container. The manifest has a single supported current schema as an
  *Ariadne-specific* contract; Safetensors by itself does not describe
  a complete neural-network architecture.

The canonical representation remains
`NeuralNetwork + NeuralParameterSnapshot`; neither ONNX nodes nor
Safetensors object types enter the mathematical model or execution APIs.
For the existing binary64 snapshots, internal round trips must preserve
each parameter's binary representation, including signed zero, and
reject mismatched dimensions, missing/duplicate
tensors, invalid types and malformed metadata. Import/export must
apply resource limits when parsing untrusted files. Model identity
and future certificate references should be bound to a well-defined
canonical topology, activation semantics and exact parameter values;
the SHA-256 digest scheme is defined in the M5 implementation section.

ONNX conversion has a distinct **semantic equivalence** obligation:
mapping `Gemm`, transpositions, activations and parameter types to Neural
must be explicit, and ONNX round trips need not preserve arbitrary graph
layout, execution order or runtime-specific numerical rounding. Importing
ONNX never, by itself, grants a validated-inference guarantee. Any
conversion of parameters which changes their values produces a different
canonical snapshot and must be reported; binary32 inputs are not silently
relabelled native binary64. Direct loaders for native PyTorch, TensorFlow
or Keras checkpoints are **not** part of this decision: framework-specific
conversion can be performed externally.

**Planned order:** formalize the manifest schema and canonical exact
round-trip tests as part of M5, implement JSON + Safetensors checkpoint
support, then add ONNX import/export for the supported dense subset
with independent Python/C++ compatibility fixtures. The choice of
transport/serialization libraries is deferred until a dependency and
portability review. These statements describe planned adapters, not
implemented features.

### Build and test separation

The current layout keeps public headers directly in `include/ann/` and
implementation sources directly in `src/`, with no nested directories in either.
The CPU inference header is `include/ann/inference.hpp`; its compiled
implementation is `src/inference.cpp`.

The core CMake targets and default CI must not require external runtime
headers, libraries or Python packages. Optional integrations should be
enabled explicitly, with independent dependency discovery, version
compatibility checks, and CI on suitable machines. MLX integration is
platform-constrained; it cannot be made a mandatory Windows/Linux test
dependency. Do not assume the higher-level MLX Python `mlx.nn` API has
a class-for-class equivalent in C++; use the C++ array and differentiation
capabilities as the integration baseline.

### Compatibility test protocol

For each external backend, test a common fixture set that includes an
affine network, a multilayer smooth network, a ReLU network (excluding kink
points for classical gradient comparison), and at least one minibatch
training step.

1. Export a canonical snapshot; import it into the backend; compare
   inference against a separate analytic or reference CPU oracle.
2. Compare input derivatives and parameter gradients against independently
   established formulas away from nondifferentiable points.
3. For training, compare one update with an independently calculated step
   **only** when optimizer definitions, loss reduction and numerical
   precision match. Record differences in weight decay, epsilon placement,
   scheduling, gradient accumulation and RNG semantics.
4. Export a trained snapshot; ensure the validated native backend can
   consume its explicitly typed parameters, with conversion errors
   accounted for. Do not regard external-backend predictions as validated.
5. Verify capability rejection, precision and device errors, model identity,
   frozen parameters and copy/synchronization semantics.

A small optional LibTorch/MLX integration spike should be considered after
M2 (and an autodiff/training spike after M3/M4) to reveal API incompatibilities
early. Full optional backend packaging and performance tuning remain in M9;
the abstraction itself is a required deliverable of M1.

## Candidate public model and inference concepts

The primary model is a sequential composition of affine dense layers and
per-layer activations:

```text
z[0] = x
z[k+1] = activation[k](weights[k] * z[k] + bias[k])
```

Planned activations and output transformations include identity/linear, ReLU,
tanh, sigmoid, softplus, and bounded or positive outputs. Follow-on candidates
include leaky ReLU, ELU, SiLU, GELU, softmax and residual connections.

Smoothness is part of the mathematical contract. Classical derivatives need
not exist at ReLU kinks; any nonsmooth evaluation or derivative interface
must specify its mathematical meaning. Smooth activations are especially
relevant when system-level proof obligations involve Lie derivatives.

Approximate and validated inference should use the same frozen model
parameters, with explicit conversion rules and reproducible serialization.
Validated evaluation may start with interval bound propagation, followed by
affine bounds, Taylor models, derivative enclosures, and tighter specialized
propagators. In particular, ordinary interval propagation suffers from
dependency overestimation; its enclosure guarantees must not be presented
as tightness guarantees.

## Learning, optimization and transfer learning

The initial planned native training engine includes:

- Dense-layer backpropagation, mini-batching, shuffling, reproducible
  initialization, and explicit data/gradient buffers.
- SGD, momentum, Nesterov, Adam, and AdamW; learning-rate schedules later.
- MSE, MAE, Huber, binary and multiclass cross-entropy where appropriate.
- Freeze/unfreeze, trainable parameter groups, replacement of output heads,
  fine-tuning, checkpoints, and explicit optimizer-state handling.
- CPU scheduling through Threading, preferably batching independent
  examples and computing thread-private or block-private gradients before
  reductions. Fixed-block reductions improve reproducibility across worker
  counts but do not guarantee identical floating-point results across
  platforms or correctly rounded whole sums.

Transfer learning is a first-class design requirement: saved parameter names,
shapes, activation semantics, and optimizer state should permit selective
loading and fine-tuning. A previously certified frozen model loses its
certificate's applicability after any relevant parameter or semantic change.

## Constraints and guarantees by construction

The framework must distinguish four mechanisms:

1. **Soft penalties in the loss:** encourage, but do not prove, constraint
   satisfaction.
2. **Projected updates:** can preserve a feasible parameter set if the
   projection or feasibility-restoring operation is correctly implemented.
3. **Structural parameterizations:** can enforce properties independently
   of training progress, subject to their mathematical assumptions.
4. **External certification:** Reasoning proves properties that do not
   follow solely from architecture, using rigorous numerical tools or SMT.

Candidate intrinsically enforced properties include nonnegative weights,
parameter bounds, monotonicity under admissible connectivity/activation
conditions, bounded outputs, and conservative Lipschitz bounds. Input-convex
architectures may be useful. Each guarantee must state precisely which
variables, domains, arithmetic model, and assumptions it covers.

A Lipschitz bound for a composition can be conservatively inferred from
layer operator-norm bounds and activation Lipschitz constants; the result is
valid only when those component bounds are established.

General nonlinear constraints on parameters may require specialized
optimization algorithms, but that does not imply including
`nonlinear-programming` in the core dependency graph now. Similarly,
linear constraints can be useful for later bounds and LP relaxations, while
Euclidean projection onto general linear constraints is a quadratic problem
and not automatically an LP.

A structurally admissible barrier network does **not** in general satisfy
a dynamical Lie-derivative inequality automatically. For example, constructions
of the form `B(x) = g(x) + h(x) * N(x)` may enforce boundary conditions when
`h` vanishes on a prescribed boundary, but remaining system-level conditions
must be checked by Reasoning.

## Reasoning integration and proof lifecycle

Neural should expose a frozen network through Function-compatible approximate
and validated interfaces, along with optional specialized bounds and input
derivatives. Reasoning translates these objects into proof obligations,
calls SMT and other solvers, and organizes counterexamples and subsequent
training attempts.

The existing SMT Barr3 fixture (published tanh 2-64-64-1 network with 4,417
parameters) is a useful end-to-end regression and performance baseline. Once
there is a real Neural model API, compare the model-based path with the
existing manually constructed expressions and Lie derivatives. Avoid claiming
a speedup until matching mathematical obligations are tested with controlled
budgets, machine conditions, and solver configurations.

Proof results must include the property, domain, network snapshot identity,
numerical semantics, assumptions, and solver outcome. In particular, SMT
`UNSAT`, `EPSILON_SAT`, and `UNKNOWN` are distinct; `UNKNOWN` does
not constitute certification, and epsilon-satisfiability is not an exact
counterexample without additional validation.

Once trained weights are frozen, any mathematically certified property must
remain tied to that exact model (including architecture and activation
semantics). A serialized snapshot hash is planned for this purpose.

## Implementation roadmap and delivery criteria

Development is incremental. Each milestone below should produce a reviewable
vertical slice: real C++ implementation, focused semantic tests, matching Python
coverage where a public binding is available, and a usable example in the
shared `tutorial/` directory. No API should be advertised as implemented
solely because it appears in this roadmap.

The milestones are **ordered by technical dependency**, not by calendar date.
Do not start the next milestone with known baseline CI regressions unless
those failures are understood and explicitly recorded. Cross-platform
reproducibility is evaluated as a documented contract, not inferred from
deterministic scheduling alone.

### M0 — Stabilize the repository baseline

**Deliverables:** Diagnose and fix the Linux/GCC coverage job; establish
stable, reproducible Debug and Release builds, tests, installation, and
C++/Python tutorial checks. Verify dependency gitlink consistency and the
five existing CI workflows (Ubuntu, macOS, Windows, sanitizers, coverage).

**Acceptance:** All required CI jobs pass at one revision; the fix does not
weaken test assertions, suppress relevant instrumentation, or mask real
failures. Existing bootstrap APIs and the shared `tutorial/` layout remain
unchanged.

**Initial observation (2026-11-03):** On earlier completed runs, the
Ubuntu, macOS, Windows, and sanitizer workflows passed. The coverage
workflow failed in its Ubuntu/GCC job during the build/test/coverage
generation step, while its macOS job passed. Root cause has **not yet**
been established. Treat this as an open investigation, not as a diagnosed
code defect.

### M1 — Canonical model, parameter invariants and backend contracts

**Deliverables:** Define the sequential dense feed-forward architecture,
activation descriptors, logical parameter shapes and order, weights, biases,
immutable snapshot semantics and explicit dimension validation. Specify
whether numeric representation is part of the model or its executor, and
distinguish a mathematical model from a concrete floating-point execution.
Define backend selection, capabilities, request/response semantics, parameter
import/export and execution-session ownership **before** writing the native
CPU evaluator. Keep backend-private tensor, graph, device and optimizer types
out of public headers.

**Acceptance:** Construct and inspect networks from C++ and Python with
identical layer and parameter metadata. Reject invalid shapes and
nonrepresentable configurations without silent truncation. Define empty
network and zero-dimensional cases explicitly rather than accidentally.
Exercise a minimal native backend contract and unsupported-capability case;
show that the same canonical network and frozen snapshot can be handed to a
future external backend without introducing its headers into the core.
No general-purpose tensor/autograd engine.

**M1 implementation status:** topology, frozen binary64 parameter vectors,
backend enumeration, capabilities and snapshot-import sessions are implemented
with C++ and Python APIs and focused tests. The current NativeCpu backend can
only import a snapshot; it has no forward pass or training. Backend-specific
device configuration, general-purpose execution requests, persistent
serialization and non-binary64 parameters are explicitly deferred.


### M2 — Reference CPU inference

**Deliverables:** Implement native CPU as the first concrete execution
backend behind the M1 contract, with one-sample and batched dense forward
evaluation using dedicated kernels and stable elementary activations: identity,
tanh, sigmoid, ReLU, and softplus. Add a sequential reference evaluator
and define non-finite input/parameter policies, dimension checks,
storage orientation, and numerical comparison rules.

**Acceptance:** Independently calculated small-network examples agree
within explicitly justified approximate tolerances; identity and
single-layer affine cases agree with analytic results; consistent
inference is exposed through C++ and Python and demonstrated in both
`tutorial_ann.cpp` and `tutorial_ann.py`.

**M2 implementation (2026-11-03):** Native CPU now implements synchronous
`NeuralExecutionSession::infer(input)` and `infer_batch(inputs)`, mirrored in
Python. Inputs are logical [batch, input_dimension] rows and results are
[batch, output_dimension] rows; an empty batch produces an empty result.
Every row is dimension- and finiteness-validated before the batch evaluates.
The dedicated `src/inference.cpp` evaluates canonical output-major
weights, accumulating from the bias with binary64 `std::fma` in feature
order. Identity, ReLU, tanh, sigmoid (sign-conditional exponential), and
softplus (stable `log1p` formulation) are supported. This is approximate
binary64 inference, not validated arithmetic; cross-platform bit-for-bit
equivalence is not claimed. Nonfinite affine intermediate/output values
raise `std::overflow_error` instead of silently propagating NaNs/Infs.
Frozen snapshots remain immutable; derivatives, training and all
non-NativeCpu backends remain unsupported. Focused C++ and Python tests
cover two-layer ReLU, batch, empty batch, shape errors, nonfinite inputs,
overflow, activation extremes and frozen-state invariants, and both
tutorials demonstrate inference. Validation gate: run CMake builds and
all CI workflows at the new revision, particularly Windows/MSVC.
The earlier Ubuntu/GCC coverage issue was green at `3bde4b7`, while
Windows/MSVC builds remained red. Neither is claimed repaired by
M2 without a new green run. Next steps: address M0 Windows, verify
M2 on platforms, then proceed to M3 derivatives.

### M3 — Derivatives and backpropagation

**Deliverables:** Implement native CPU layerwise reverse-mode derivatives
with respect to inputs and to trainable weights/biases, plus per-batch gradient
accumulation. Backend-native autodiff remains an implementation alternative. Differentiate losses from activations, parameter storage,
and optimizer state. Define the ReLU kink policy for approximate training;
never present this convention as a classical derivative valid at zero.

**Acceptance:** Analytical cases and independent centered finite
differences agree away from nonsmooth points; gradient shapes, scaling
(sum versus mean), bias accumulation, and input Jacobians are tested.
Do not use finite differences themselves as a formal guarantee.

**M3 native CPU implementation (2026-11-03):** The existing frozen
`NeuralExecutionSession` exposes a scalar-output vector-Jacobian product
`differentiate(input, output_cotangent)` returning the input gradient and
flattened canonical parameter gradient; `input_jacobian(input)` returns
`[output_dimension, input_dimension]` rows; `differentiate_batch(inputs,
output_cotangents, reduction)` returns per-row input gradients and a
sum/mean-reduced parameter gradient. The output cotangent specifies the
per-sample scalar objective as its dot product with the network output;
no loss, optimizer or mutable training workspace is assumed. For mean
reduction **both** parameter gradients and per-sample input gradients are
divided by the batch size. Empty sum batches yield a zero parameter
gradient and no input rows; empty mean batches are rejected.
The CPU implementation shares M2's forward activation and affine kernels
and caches per-layer preactivations/outputs only when reverse mode is
requested. Backpropagation uses reverse layer order, transposed linear
maps, and outer products for weight gradients. The ReLU computational
derivative at exactly zero is **0**, a chosen subgradient convention,
not a mathematical differentiability claim. Sigmoid and softplus use
stable exponentials; tanh uses `1 - tanh(z)^2`.
Parameters and input/cotangent shapes must match the canonical snapshot.
Non-finite inputs/cotangents are rejected; non-finite products or
accumulations throw instead of silently exporting invalid gradients.
FMA order, overflow behavior, and floating-point results are
approximate and not certificates. The `InputDerivatives` and
`ParameterGradients` capability flags become true for NativeCpu only;
Training and ValidatedBounds remain unsupported. C++ tests cover
analytic affine Jacobians/VJPs, independent centered finite-difference
checks on a multilayer smooth network, kink policy, activation extremes,
batch sums/means, validation/overflow, and snapshot immutability.
Matching Python tests and tutorials exercise the public binding.
The Python CTest test registration is corrected to discover the
entire Python tests directory; previously it only ran `test_neural.py`.
The full CI gate for this increment remains pending; do not infer success
from prior green M2 runs.

### M4 — Native training and optimizers

**Deliverables:** Add backend-neutral training requests plus native-CPU
datasets/batches, reproducible initialization and shuffling, MSE and at least
one classification loss, SGD (with optional momentum), and AdamW; extend with Adam, Huber, and other losses
when semantics and tests are established. Introduce Threading-based
mini-batch execution after a correct sequential implementation exists.

**Acceptance:** Convergence is exercised on deterministic small regression
and classification tasks; optimizer update steps match independent
calculations; learning-rate, loss reduction, random seeds, exception
behavior, and deterministic fixed-block reduction policies are tested.
Thread counts must not change the mathematical API contract.

The global capability query `neural_backend_supports(NativeCpu, Training)`
is backend-wide and returns true, but the frozen
`NeuralExecutionSession::supports(Training)` returns false and
`require(Training)` fails: actual training requests are supported only
through the separate mutable `NeuralTrainingSession`. This distinction
is now covered in C++ and Python tests (M4 contract clarification).

**M4 native CPU implementation (2026-11-03):** Implemented sequential
mini-batch training as a separate `NeuralTrainingSession` that owns its
working parameter snapshot, first/second optimizer moments, and completed
step count. `NeuralExecutionSession` remains a frozen inference/derivatives
view. Training imports and exports independent immutable
`NeuralParameterSnapshot` instances; failed validation or arithmetic does
not commit parameters, moments, or step count. No dataset pointers or
mutable references are exported. The `NeuralOperation::Training` capability
now reflects the native CPU training implementation; other backends still
advertise no training.

`MeanSquaredError` evaluates `0.5 * sum_o (y_o - t_o)^2` per sample.
`BinaryCrossEntropyWithLogits` uses a numerically stable softplus
decomposition with independent binary targets in [0,1], requires
an Identity output activation, and has output cotangent
`sigmoid(logit) - target`. All batches are nonempty, have matching
input/target row counts and fixed input/output dimensions, and reject
nonfinite inputs and targets. Losses and gradients are **mean-reduced over
samples only**, not over output components. The existing M3 VJP provides
the layerwise parameter gradients. CPU accumulation is deliberately
sequential; no Threading-based parallel reductions are yet added.

SGD uses a classical momentum buffer `v = momentum*v + (g + wd*p)`,
followed by `p -= lr*v`; its weight decay is coupled L2, including
biases. AdamW uses standard first and second moments with power-based
bias correction and epsilon **outside** the square root:
`p = p*(1 - lr*wd) - lr*mhat/(sqrt(vhat) + epsilon)`; its decay is
decoupled and also applies to all parameters, including biases.
All optimizer hyperparameters are checked; arithmetic overflow fails
explicitly. `neural_initialize_parameters` generates Xavier-uniform
weights with zero biases from a fixed SplitMix64 generator; and
`neural_shuffled_indices` provides a reproducible Fisher-Yates order
with rejection sampling to avoid modulo bias. These are deterministic
given the same C++ implementation and seed, not a guarantee of
cross-platform bit-identical transcendental results.

Added focused C++ `tests/test_training.cpp` with analytic optimizer
step oracles, batch mean scaling, small regression/classification
convergence, initialization/shuffling reproducibility, and atomic failure
checks. Python tests exercise the same public contracts; both tutorials
demonstrate native training. Supported features are present in C++ and
the `pyariadne` binding. Full cross-platform CI remains the acceptance
gate; performance, parallel batch execution, persistence/transfer
learning, and validated training guarantees remain outside M4.
No serialization format is implemented: the agreed M5 storage plan
remains JSON plus Safetensors and ONNX for portability.

### M4 performance benchmark baseline (2026-11-03)

**Implemented as a benchmark harness; performance results not yet established.**
`benchmarks/benchmark_optimizers.cpp` compares end-to-end native CPU
SGD and AdamW over the same sequential 8→hidden-width→1 Tanh/Identity
regression model, fixed finite synthetic input/target batch and
`neural_initialize_parameters` snapshot. The fixed seed, initial model,
batch, number of optimizer steps, and loss function are identical.
Optimizer-specific learning rates, SGD momentum and weight decay are
explicit command-line choices. The reported **median nanoseconds per
training step** comes from an unmeasured full warm-up followed by an odd
number of timed trials, with alternating optimizer order. Each trial
restarts from the identical frozen snapshot so stateful training
does not contaminate measurements; final sample-mean MSE is evaluated
after timing. A deterministic replay check detects unexpected variation
in the outcome of repeated trials.

The command line follows Numeric's benchmark patterns (strict numeric
option parsing, named arguments, logger output and medians), using
`ThreadingCommandLineInterface` and initializing ThreadManager to
attach the logger's thread registry. Only `--concurrency 0` is valid
because native M4 training is sequential; nonzero thread counts are
rejected instead of misleadingly advertising scalability. All timing
includes forward/loss/backward passes, gradient accumulation, optimizer
and snapshot/state update; model generation, session construction and
final loss inspection are outside the timed interval. MSE after the
same number of steps is reported as a separate metric, **not** a
time-to-equal-quality claim. No performance ratios are reported here
until run on an identified system in a specified build configuration.

The standalone `benchmarks` target builds the executable. A fast Debug
CTest smoke invocation is included in the `tests` target to check CLI
integration and compilation under all CI warning settings, without
enforcing unstable latency thresholds. Future optimization work must
compare against this baseline using matched workloads and document
hardware, build type, compiler and scheduler settings. No new
production dependency, Neural API, or backend is introduced.

**M4 comparison extension (2026-11-04; implemented, CI pending):**
The benchmark now separates two observables: fixed-update cost (timed
training without additional loss evaluations) and first-passage time to
reach a user-specified half-squared-error threshold (including a loss
evaluation after each update). It compares SGD without momentum, SGD with
classical momentum and AdamW on exactly paired seeds and fixed batches.
`--max-steps` is a censoring horizon, not a convergence guarantee. Final
loss and target attainment are always reported; aggregate median
time-to-target is suppressed when any paired seed fails. This avoids
survivor-only timing statistics misrepresenting the result.
The `--seeds` option enumerates consecutive deterministic seeds; fixed
optimizer options are held across seeds, so this is *not* a hyperparameter
sweep. Repeatable initialized snapshots, warm-ups, trial order rotation
and replay checks are retained. The workload remains sequential and
nonvalidated. No matched-accuracy or hardware superiority claim is
established by implementation alone.

### M5 — Persistence, freezing, and transfer learning

**Deliverables:** Backend-neutral canonical JSON manifest plus
Safetensors parameter checkpoint, following the agreed open-format decision
above; ONNX is the separate portable model-exchange interface. Specify exact
binary64 preservation, schema compatibility and explicit conversion failures.
Additionally implement the originally planned
exact topology/activation metadata, typed parameter import/export,
compatibility checks, frozen parameter groups, replacement of output heads,
fine-tuning, and clear handling of optional backend-specific optimizer state
and reproducible model identity.

**Acceptance:** Round trips preserve serialized parameter values and
semantics as specified; intentional incompatible loads fail explicitly;
frozen weights do not change after optimizer steps; both language
tutorials demonstrate a small fine-tuning workflow. A certificate
attached to a snapshot must be invalidated by relevant changes.

### M5 canonical persistence implementation (2026-11-04)

**Implementation status: canonical persistence implemented, digest extension CI pending.** Public
`neural_save_snapshot(snapshot, manifest_path, safetensors_path)` and
`neural_load_snapshot(manifest_path, safetensors_path)` in C++ and Python
write/read two separate files, with no mandatory new dependency:
a single current-format JSON manifest and a Safetensors F64 tensor collection.
The format is purposefully narrower than arbitrary ONNX or Safetensors
graphs and represents only the implemented sequential dense Neural
topology. The frozen network/snapshot remains the canonical in-memory type.

**Current manifest schema** (example):
```json
{
  "format": "ariadne-neural",
  "numeric": "IEEE754-binary64",
  "input_dimension": 2,
  "layers": [
    {"outputs": 3, "activation": "tanh"},
    {"outputs": 1, "activation": "identity"}
  ],
  "tensors": "safetensors",
  "snapshot_sha256": "<64 lowercase hexadecimal characters>"
}
```

For each layer `N`, the Safetensors file has exactly two entries,
`layers.N.weight` (dtype `F64`, shape `[outputs,inputs]`) and
`layers.N.bias` (dtype `F64`, shape `[outputs]`), ordered consecutively
by offsets into the data buffer. The weights are row-major, biases follow
weights for each layer; no reordering is imposed on the model beyond its
canonical layout. Safetensors uses an unsigned little-endian 64-bit JSON
header length; the JSON header maps tensor names to dtype, shape and
byte offsets relative to the beginning of the payload. F64 payload bytes
are little-endian IEEE-754 bit patterns, copied with `std::bit_cast` to
preserve signed zero exactly. No float32 or implicit type conversion.

The loader rejects unknown/duplicate manifest/header fields, missing
or extra tensors, unsupported activation/dtype/schema, invalid shapes,
nonconsecutive or overlapping tensor offsets, truncated or trailing
payloads, nonfinite parameters and dimension/parameter overflows.
The parser deliberately accepts only unescaped printable ASCII in
JSON strings (all defined names and schema tokens are ASCII), and
nonnegative integer fields, rather than providing a general JSON API.
The limits are 1 MiB each for manifest and Safetensors header, 256 MiB
for parameter payload, and 4096 layers. Import failures are explicit.

**Non-goals and limitations:** A two-file write is not atomic; callers
must publish both files together and secure against concurrent writers.
The manifest now records a SHA-256 digest of the canonical binary
topology and parameter bits; loading fails on a mismatch, including a
same-shaped weight swap or activation change. There is exactly one
supported current schema, with no manifest version field and no backward
compatibility with earlier checkpoints. The digest is a content identifier,
not a signature, provenance claim or authentication; replacing both files
and recomputing the digest is not prevented. Atomic publication,
optimizer-state checkpointing and persistent freeze masks are implemented
only in the separate native CPU training-checkpoint artifact, not in the
two-file model snapshot. Atomic publication remains separate M5 work. ONNX remains the agreed, later portability
interface and is not implemented by this slice. No validation or
interval enclosure is implied by successful loading.

### M5 canonical SHA-256 snapshot identity (2026-11-04)

**Implementation status: implemented, CI pending.** The manifest contains
`snapshot_sha256`, the lowercase SHA-256 of a domain-separated canonical
binary stream: the ASCII string `ariadne-neural-model` plus NUL byte;
input dimension (little-endian u64); layer count (little-endian u64);
for each layer, output count (little-endian u64) and activation tag
(one byte: Identity=0, Relu=1, Tanh=2, Sigmoid=3, Softplus=4); then
all canonical row-major weight and bias IEEE-754 binary64 bit patterns
(each little-endian u64). The digest is independent of JSON layout and
Safetensors header formatting. Signed zero contributes its original bits.
The loader validates shapes and numeric finiteness before checking the
digest. This is content integrity, not cryptographic authentication or
certificate validation. A self-contained SHA-256 implementation follows
FIPS 180-4 without adding a mandatory crypto library; its declaration lives
in `include/ann/sha256.hpp` and implementation in `src/sha256.cpp`. The current-only
schema intentionally removes the earlier `version` field; legacy
manifests are rejected, not migrated. The file pair is still non-atomic.

### M5 layer freezing and transfer-learning slice (2026-11-04)

**Implementation status: implemented, CI pending.** A
`NeuralTrainingSession` accepts an optional per-layer Boolean trainability
mask. The empty mask means all layers trainable; nonempty masks must match
the network's layer count and contain at least one trainable layer.
Frozen layers retain their exact binary64 weights and biases for SGD with
momentum and AdamW, including when weight decay is enabled. This is a true
optimizer-update freeze, not merely a zero-gradient substitution. All
samples still propagate through frozen layers to obtain gradients for
trainable layers. The mask is immutable for the life of the session.

`neural_replace_output_head(source, new_head, seed)` creates a new
snapshot with the same input topology and all preceding layers unchanged
bit-for-bit. It replaces only the final dense layer with a fresh
seeded Xavier-uniform head and zero biases. The final layer may have
different output dimensions and activation. The source remains unchanged.
For a single-layer network, replacing the head replaces the entire model.
This is not a generic internal layer surgery API.

A new training session (possibly with an unfrozen mask) is built from
the exported snapshot. Optimizer moments and step counters are reset
rather than silently transferred between different model topologies or
trainability policies. Optimizer-state serialization and persistent freeze metadata are now
supported only in a separate three-file training checkpoint; model-only
snapshots remain free of optimizer/mask details. Per-parameter rather
than per-layer masks, authenticated provenance and atomic multi-file
publication remain open. Model SHA-256 identity is already available.
Replacing any parameter invalidates prior model-specific certificates.

### M5 native CPU training state checkpoint (2026-11-04)

**Implementation status: implemented, full CI pending.** The
`NeuralTrainingCheckpoint` contains a frozen snapshot, optimizer options,
loss kind, per-layer trainability mask, first and second moment arrays and
completed update count. `NeuralTrainingSession::export_checkpoint()` exposes
a value copy, and constructing a session from that value restores its state
after validating dimensions, finiteness, nonnegative AdamW second moments,
and that frozen parameters have zero optimizer moments. A fresh session
from a model-only snapshot still starts with zero moments and step count.

`neural_save_training_checkpoint(session, manifest, weights, optimizer)`
writes the existing model JSON/Safetensors pair and a third standard
Safetensors file. The third file stores two F64 arrays named
`first_moment` and `second_moment`, with string-valued Safetensors
`__metadata__` containing the loss, optimizer algorithm, hyperparameters
encoded as exact 16-character lowercase binary64 hex, step count,
trainable-layer bitmask, frozen model `snapshot_sha256` and the
training-state `checkpoint_sha256`. The training-state digest hashes
a domain-separated canonical byte stream containing the model digest,
algorithm, loss, all hyperparameters, step count, trainable mask and exact
moment bits; each integer is little-endian u64. This is a single current
format and intentionally has no schema version negotiation.

`neural_load_training_checkpoint` rejects malformed schemas, mismatched
model identities, altered finite moments, invalid numeric options,
nonfinite moments, wrong tensor offsets/shapes and malformed masks.
Independent C++ and Python replay tests compare resumed SGD-momentum and
AdamW trajectories with uninterrupted training, including frozen layers,
and reject finite payload corruption and same-shaped model swaps.
Both language tutorials demonstrate restoring optimizer steps.

**Limitations:** The three-file write is not an atomic transaction and may
leave a partial checkpoint after an I/O error. All three files must be
published together. The digests provide content integrity against
accidental corruption, not authentication against a malicious writer
who controls both files and digests. Checkpoints encode the native CPU
optimizer state, not arbitrary third-party backends; RNG state for external
data shuffling or training schedule is not recorded. No additional
runtime/cryptography dependency is introduced.

### M5 atomic checkpoint directory publication (2026-11-04)

**Implementation status: implemented, CI pending.** Added dedicated
directory APIs for model-only snapshots and complete training checkpoints:
`neural_save_snapshot_atomic`, `neural_load_snapshot_atomic`,
`neural_save_training_checkpoint_atomic` and
`neural_load_training_checkpoint_atomic` (C++ and Python). Each saver
creates a private staging directory under the existing destination
parent, uses the unchanged JSON/Safetensors writers, loads the staged
files to verify content integrity, then performs one directory rename
into the specified previously absent checkpoint directory. The staged
directory is removed on exceptions. Destination paths already present
(including empty directories or symlinks) are rejected prior to writes.
This is create-only publication: each subsequent checkpoint must have
a new directory name. Direct file-path APIs remain available with
explicitly non-atomic semantics.

**Concurrence and durability limits:** Directory rename on supported
local filesystems gives atomic visibility of the complete file collection.
C++ standard filesystem rename does **not** universally provide
atomic no-replace when several writers concurrently target the same
absent path: callers must coordinate competing writers externally.
The preflight existence test is not an interprocess lock. Publication
is not guaranteed durable after a power loss, because no platform-specific
fsync of staged files and parent directories is performed. Directory
staging is intentionally confined to the same parent filesystem. No
version field, new mandatory dependency or different model representation
is introduced.

C++ and Python tests cover complete publication, exact restored model
identity/training step, rejection of an existing destination, unchanged
published bytes after rejected writes, invalid parent directories and
rejection of incomplete directories. Both tutorials demonstrate the
new directory API.

### M6 — Validated integration boundary (delegated to neural-set)

**Responsibility:** Neural must NOT gain a direct Numeric, Interval,
Symbolic or Function dependency merely to support mathematical validation.
It owns frozen canonical binary64 snapshots, topology, activation semantics,
and approximate CPU evaluation/derivatives. Validated interval-bound
propagation, exact conversion of model parameters to directed-rounding
arithmetic, and certified derivative enclosures belong in the future
`ariadne-cps/neural-set` repository, which consumes Neural and Ariadne's
mathematical modules. This milestone remains a contract/design integration
boundary within Neural, not an evaluator implementation.

**Acceptance in Neural:** The standalone model API exposes enough immutable
information to implement such an adapter downstream; dependency checks
confirm no Numeric/Interval/Symbolic/Function submodule is added. Existing
`AriadneValidated` enum values are reserved/unsupported in Neural until
an explicitly external integration is designed. No approximate inference
is advertised as validated. Mathematical inclusion/oracle tests belong
to the downstream implementation, not to the Neural CI.

### M7 — Structural constraints and construction guarantees

**Deliverables:** Constraints such as nonnegative weights and bounded
parameters, monotone subnetworks with explicit activation conditions,
conservative Lipschitz certificates, and selected bounded-output
parameterizations. Begin with transformations that preserve feasibility
at every optimizer update; add more general constrained learning only
when justified by an actual use case.

**Acceptance:** Each construction has a mathematical statement of the
property, documented hypotheses and domain, direct invariant tests
across initialization/training/checkpoint transfer, and no reliance on
soft loss penalties as a proof. Generic LP/NLP dependencies are not
introduced without an explicit design and dependency-DAG review.

### M8 — Neuro-symbolic interoperability boundary (delegated)

**Deliverables in Neural:** Keep the public frozen snapshot and activation
contract stable and provide standalone C++/Python interoperability fixtures
without importing downstream mathematical modules. All Function-compatible
adapters, symbolic expansion, differentiation of expressions, interval
evaluation, and reasoning-oriented composition belong in the future
`ariadne-cps/neural-set` repository (and proof orchestration in
`reasoning`).

**Acceptance:** Neural remains buildable independently of Function, Symbolic,
Numeric and Reasoning. Downstream neural-set tests must establish
conversion semantics, differentiability assumptions and enclosure
correctness. The existing Barr3 fixture remains a future downstream
integration/performance benchmark; an `UNKNOWN` result is not a certificate.

### M9 — Performance and optional backend completion

**Deliverables:** Profile and improve CPU kernels and batching without
changing the canonical model; compare supported worker counts and
approximate/validated evaluation costs. Complete optional LibTorch/MLX C++
implementations behind the backend contract defined in M1, with capability
checks, conversion tests, and independent optional build targets. Perform
small, scoped compatibility spikes after M2–M4 instead of discovering
structural incompatibilities only at the end.

**Acceptance:** Benchmarks report workload, precision, hardware, baseline,
error tolerance, and numerical equivalence criteria. No mandatory new
machine-learning dependency; accelerated inference must not inherit
validation claims without separate error analysis or certification.
Optional native accelerator packaging must additionally satisfy the
runtime-optional binary distribution acceptance contract below. A
GPU-enabled release package must remain usable on a CPU-only host
without installing accelerator toolkits or drivers.

### Milestone implementation order

```text
M0 baseline CI
  -> M1 model
  -> M2 CPU forward
  -> M3 derivatives
  -> M4 training
  -> M5 persistence / transfer
  -> M6 validated integration boundary (in neural-set)
  -> M7 structural guarantees
  -> M8 neural-set interoperability boundary
  -> M9 optional optimization / backends
```

Some interfaces (especially numeric semantics, parameter freezing,
backend capabilities, external framework conversions, and the Function
adapter) may need small proof-of-concept tests in an earlier milestone to
detect architectural incompatibilities. Such experiments
must remain bounded and their results must be recorded here; they do
not change the committed dependency direction.

## Implementation documentation discipline

**Mandatory for every implementation increment:** Modify
`doc/ann_design.md` **in the same commit or pull request as the
implementation**, not in a later undocumented follow-up. Keep this
document as the design journal and living contract. Each increment
must add or update an entry in the implementation log below covering:

- **Scope and status:** milestone ID, implementation completed, and public
  API changes, including any explicit deviations from the original plan.
- **Design decisions:** mathematical model, data representation,
  numerical assumptions, precision, rounding, concurrency, and relevant
  trade-offs. Record rejected alternatives when they affect later work.
- **Tests and evidence:** exact new or changed tests and reproducible
  commands. Note CI success, failures, or checks still pending truthfully.
- **Limitations and next step:** known edge cases, unsupported features,
  remaining proof obligations, and what is required before proceeding.

Update the existing design sections whenever an implemented choice
supersedes a proposed one. Mark claims as **planned**, **implemented**,
**tested**, or **formally established** as appropriate; test success and
sample checks alone are not mathematical proof. C++ and Python source files
must carry the standard Ariadne ANN copyright/GPL header; CMake files
must **not** carry this header.

### Implementation log

| Date (UTC) | Milestone | Status | Changes, evidence, limitations |
| --- | --- | --- | --- |
| 2026-11-04 | Revert misallocated M6 validated evaluator | Corrected architecture; CI pending | Reverted commit f24f861 (Numeric-backed interval propagation, Numeric gitlink, CMake and Python/CPU backend changes and tests) because validated mathematics belongs downstream in future neural-set. Neural must retain independent frozen model/inference/training responsibilities and not depend on Numeric, Interval, Function or Symbolic. Reworded M6 and M8 roadmap as downstream integration boundaries. The reserved AriadneValidated backend remains explicitly unavailable; CI verification pending. |
| 2026-11-04 | M5 atomic directory publication | Implemented; CI pending | Added C++/Python model-only and training checkpoint directory APIs. Staging in a sibling directory uses existing JSON/Safetensors serialization and validates round trips before one rename makes a complete immutable checkpoint visible. Existing destinations are rejected; staging cleanup on failure; concurrency no-replace is not portable and power-loss durability is not guaranteed. Added cross-language tests and tutorials without changing file formats or introducing versioning. |
| 2026-11-04 | M5 checkpoint header compilation fix and memory efficiency | Fixed; CI pending | Corrected malformed C++ JSON header string literals from the initial training checkpoint commit using C++ raw string literals; fixed both the syntax and ensured exact Safetensors metadata structure. Changed canonical training digest code to iterate over const pointers to moment vectors rather than copying potentially large arrays. Initial checkpoint commit failed sanitizer build; re-run all compilers and tests on the corrected code. |
| 2026-11-04 | M5 resumable native CPU optimizer checkpoints | Implemented; full CI pending | Added NeuralTrainingCheckpoint and native session export/restore preserving SGD momentum or AdamW first/second moments, optimizer options, loss, layer trainability and update counter. Added separate optimizer Safetensors file with exact F64 moments, strict metadata and SHA-256 digest bound to the model snapshot; loader rejects mismatched files and tampering. Added C++/Python deterministic replay and corruption tests plus both tutorials, README and design documentation. No new dependencies; three-file persistence is non-atomic, not authenticated, and external data-stream RNG state is not captured. |
| 2026-11-04 | Coverage CI: Codecov token check and report upload | Implemented; CI pending | Restored missing Codecov upload in Neural Coverage workflow, following Threading: macOS job checks `secrets.CODECOV_TOKEN` and fails explicitly when unavailable, then uploads `${{ runner.workspace }}/build/coverage.info` using codecov/codecov-action@v7.1.1 with disable_search, fail_ci_if_error and verbose enabled. Ubuntu/macOS continue generating coverage; only macOS uploads. Secret presence and external Codecov receipt cannot be verified from repository contents and require workflow execution; fork PRs without secrets will fail macOS by design. |\n| 2026-11-04 | M5 SHA-256 header/source separation | Implemented; CI pending | Split SHA-256 helper into declaration include/ann/sha256.hpp and implementation src/sha256.cpp, removed src/sha256.hpp, updated serialization include and NEURAL_SRC source list. Preserved the existing FIPS 180-4 hashing algorithm, canonical model digest and no external crypto dependencies. Added direct SHA-256 known-answer tests (empty, incremental abc, 1,000,000 a) to C++ serialization suite. Previous SHA snapshot commit had five green workflows; cross-platform CI of this refactor pending. |\n| 2026-11-04 | M5 canonical snapshot SHA-256 and current-only manifest | Implemented; CI pending | Removed manifest version field rather than introducing v1/v2 compatibility; required SHA-256 digest over canonical topology, activation tags and exact binary64 parameters. Added C++ and Python API neural_snapshot_sha256, FIPS SHA-256 implementation, same-shaped finite payload tamper detection, signed-zero identity checks and independent Python hashlib reference. Legacy manifests without digest intentionally rejected. Two-file publication remains non-atomic; no signature/authentication or optimizer-state checkpoint. |
| 2026-11-04 | M5 per-layer freezing, output head replacement and fine-tuning | Implemented; CI pending | Added optional per-layer trainable mask to native CPU training and explicit rejection of zero trainable layers or malformed masks; SGD momentum/decay and AdamW update only trainable parameters, preserving frozen binary64 values exactly. Added seeded output head replacement preserving all preceding layers bit-for-bit, independent optimizer state for fine-tuning, C++/Python tests and tutorials. No serialization of trainable masks, optimizer states, cryptographic identity or ONNX. |
| 2026-11-04 | Fix JSON field error text after C-string key change | Implemented; CI pending | Corrected compile error in serialization parser: after changing field() key type to const char* for GCC 13 -Wdangling-reference, the missing-field exception attempted to add two C-string pointers. Explicitly construct std::string before concatenating the key. Previously published intermediate commit c0f6964 had build failures across compiler configurations; preserve this regression record and verify all workflow builds on the updated commit. |
| 2026-11-04 | Remove Function dependency from Neural | Implemented; CI pending | Removed Function gitlink, submodule, direct and transitive dependency assertions; retained Threading for planned parallel training, CLI and Logging. Refactored Python bindings to depend on PythonCommon + pybind11 directly, adding PythonCommon as a pinned submodule instead of using pyariadne-function. Preserves combined pyariadne entry for standalone and parent repositories; C++20 neural model/inference/training/serialization logic unchanged. Future neural-set module consumes Neural and Symbolic (which depends on Function), not vice versa. Full CI and embedding integration pending. |
| 2026-11-04 | M5 GCC 13 dangling-reference diagnostic | Implemented; CI pending | Replaced temporary std::string argument in JSON field lookup with a literal C-string key, eliminating GCC 13 -Wdangling-reference false positive on references to shape/offsets/layers held in the parsed JSON object; their storage is owned by the Json tree and remains live. No suppression of -Werror or parser validation. Verified source patch; CI not yet completed. |
| 2026-11-04 | M5 JSON plus Safetensors persistence | Implemented; CI pending | Introduced version-1 JSON topology manifest and standard Safetensors F64 layer tensors, exact binary64 bit patterns including signed zero, strict input bounds/schema/shape/offset checks, C++/Python save/load API and tests. Remains a two-file non-atomic checkpoint without a cryptographic identity; ONNX, freezing and transfer not yet implemented. No new mandatory dependency. |
| 2026-11-04 | M4 benchmark GCC Debug lifetime fix | Fixed; CI pending | GCC 13 Debug -Werror=dangling-reference reported an iteration over `trainer.export_snapshot().values()` in benchmark checksum(). Since export_snapshot() returns a temporary and values() returns a reference, retain the snapshot as a named local for the full iteration. Semantics, timings and test coverage are unchanged; keep compiler warnings as errors. Ubuntu GCC Debug build, sanitizer/coverage failures and complete CI require verification on this commit. |
| 2026-11-04 | M4 optimizer time-to-target benchmark | Implemented; CI pending | Added three-way SGD, SGD with momentum, AdamW comparison with paired seeded workloads, fixed-step median timings and a separate first-passage time-to-target experiment. Each target run includes per-update loss checks; failures to reach the requested loss within max steps are explicitly censored, and no aggregate target time is reported unless all seeds succeed. Added `--seeds`, `--target-loss`, `--max-steps`, updated CI smoke to use small budgets, and revised README. Initial benchmark baseline had GCC Debug and sanitizer/coverage failures; these require separate diagnosis, not a weakening of this benchmark. |
| 2026-11-03 | M4 benchmark standalone linkage | Fixed; CI pending | The initial macOS Release link failed with `ld: library 'ariadne-threading' not found`. In a standalone Neural build `setup_project_library()` bundles all transitive Threading/Logging object targets into `ariadne-neural`; no independent `ariadne-threading` or `ariadne-logging` target exists. Linked `benchmark_optimizers` only to `ariadne-neural` and the existing `neural` interface, and removed invalid Windows CTest target-file-directory references. No change to benchmark workload, algorithms or performance thresholds. Recheck Release link and Debug smoke on CI. |
| 2026-11-03 | M4 comparative optimizer benchmark | Implemented; CI pending | Added standalone SGD-versus-AdamW sequential end-to-end training benchmark with ThreadingCommandLineInterface, logger-backed reporting, strict options, repeated warm-up/median measurements, same seeded initial model/data, alternating order, fixed-step final MSE and deterministic replay checks. Added CMake benchmarks target and Debug CI smoke with no speed thresholds; README and benchmark contract updated. Does not claim parallel execution or optimizer superiority. |
| 2026-11-03 | M4 frozen-session capability contract | Fixed; CI pending | Debug Python CTest on Ubuntu/macOS/Windows exposed two expectations that frozen NeuralExecutionSession rejects Training. M4 had incorrectly made its per-session supports()/require() accept Training merely because backend-wide NativeCpu supports it. Restored the intended distinction: neural_backend_supports(NativeCpu, Training) remains true, while frozen sessions reject Training and only mutable NeuralTrainingSession performs updates. Added both sides of this contract to C++ and Python assertions; no training algorithm, numerical oracle, or coverage removed. |
| 2026-11-03 | M4 sequential CPU training | Implemented; CI pending | Added separate mutable training workspace, sample-mean MSE and stable BCE with logits, SGD with momentum/coupled decay, AdamW with decoupled decay, deterministic Xavier initialization and shuffled sample indices. C++/Python tests and tutorials cover independent step oracles, convergence, shape errors and frozen snapshot/failed-step invariants. No parallel training, persistence or validation guarantee; rerun platform CI. |
| 2026-11-03 | Model storage/exchange format decision | Design agreed; not implemented | Selected ONNX for external model portability and versioned JSON manifest + Safetensors for canonical Neural storage. Required binary64-preserving internal round trips, semantic checks for ONNX, clear rejection of unsupported operators/metadata and no mandatory ML runtime. Schema, identity digest, dependencies, parsers, and tests remain M5 implementation work; this change contains no runtime code. |
| 2026-11-03 | M3 Python CI test oracle | Corrected; CI pending | Python CTest discovery in M3 exposed a pre-existing malformed M1 topology assertion in `python/tests/test_network.py`: the second layer's canonical `biases_offset` is 12 for a 2→3→1 network (weights offset 9, three weights), but the expected tuple omitted that fourth field. Updated only the expected metadata tuple; verified it against the M1 row-major offset formula and reported CI actual output. Model, bindings and semantic coverage unchanged; rerun all CI, especially Python CTest. |
| 2026-11-03 | Windows CI sccache startup | CI mitigation; verification pending | On Windows x64/MSVC the Debug build failed before compiler execution because sccache timed out starting its server while compiling transitive Utility `command_line_interface.cpp`; this is a compiler-launcher failure, not evidence of a Utility source defect. Disabled sccache only in `.github/workflows/win.yml` for both main build and installed C++ tutorial, allowing direct MSVC compilation. No production code, test assertion, compiler warnings, matrix or dependency pin changed. Validate all four Windows matrix jobs on the new main commit; note possible slower uncached builds. |
| 2026-11-03 | M3 CPU autodiff | Implemented; CI pending | Native CPU reverse-mode input and canonical parameter gradients, full input Jacobian, batch sum/mean VJP accumulation and ReLU-at-zero subgradient=0; C++ analytic and finite-difference tests, Python tests, tutorial examples, README and Python CTest discovery correction. No training or validated claims; run all platform CI. |
| 2026-11-03 | Bootstrap | Implemented (CI under observation) | Project skeleton, pinned Configuration/Testing/Function/Threading, source and binding smoke tests, shared `tutorial/` directory, CI workflows. No neural model or training implementation. |
| 2026-11-03 | M0 | Planned / investigation open | Linux/GCC coverage job fails in completed earlier runs; macOS coverage passes. Establish root cause and fix before M1. |
| 2026-11-03 | Planning | Recorded | Milestones M0–M9 and mandatory per-implementation design-log update policy established; no new runtime functionality in this change. |
| 2026-11-03 | Multi-backend architecture | Design agreed; not implemented | Split canonical model/snapshot, execution backend and high-level operations; plan native CPU, Ariadne validated, optional LibTorch C++ and MLX C++ implementations. M1 must define backend capabilities and data conversion; no runtime API or code added yet. |
| 2026-11-03 | M1 core implementation | Implemented; CI pending | Added `NeuralNetwork`, `NeuralDenseLayerSpec`, `NeuralDenseLayerLayout`, `NeuralParameterSnapshot`, `NeuralExecutionSession`, backend/operation enums and truthful capability queries. Added C++ `test_network`/`test_backend`, Python `test_network.py`, matching tutorial updates and umbrella headers. No inference, gradients, training, or persistence yet. Validation: positive dimensions, nonempty layers, known activations, overflow-checked weight/bias offsets, finite binary64 parameters, matching array lengths, and rejection of unsupported backends. |

| 2026-11-03 | M2 compile integration fix | Implemented; full CI pending | Corrected the initial CPU source header resolution, and explicitly rejected unexpected activations with a `default` case so `-Wswitch-default -Werror` remains clean. Trigger: macOS arm64 Clang failed before tests at missing header; verify all platform CI at this commit. |
| 2026-11-03 | M2 CPU inference | Implemented; full CI pending | Added NativeCpu single/batch forward API, row-major FMA kernels, stable activation functions, input and intermediate checks; C++/Python tests and tutorials. No gradients or validated evaluation. Windows regression must be rerun and diagnosed. |
| 2026-11-03 | Testing performance regression | Dependency propagation; CI pending | Updated Testing, Function, and Threading gitlinks after fixing eager operand rendering for successful console assertions. Numeric oracle checks are unchanged; no neural architecture or runtime semantics altered. |

## Engineering and CI policy

Follow the modular Ariadne layout: flat `include/neural`, flat `src`, `tests`,
`python/bindings`, `python/tests`, a single `tutorial/` directory holding
both `tutorial_ann.cpp` and `tutorial_ann.py`, and `doc`; provide
`include/ariadne-ann.hpp` as the umbrella header.

Follow Function's standalone build conventions: CMake 3.15+, C++20,
configuration bootstrap, test-only pinned Testing, installed bundled
headers, optional composed `pyariadne`, and `everything`, `tests`,
`bindings`, `coverage`, and `uninstall` integration where applicable.
CI should include Ubuntu, macOS, Windows, sanitizers, and coverage.

New behavior requires focused C++ and Python tests, sanitizer checks,
validated numerical oracles for rigorous paths, and documentation of
performance claims. Never weaken a semantic test just to satisfy CI or to
increase coverage. Keep runtime-optional backends out of the mandatory CI
matrix until a supported backend integration exists.


## Repository rename (2026-11-06)

The library repository is now `ariadne-cps/ann` (formerly `ariadne-cps/neural`).
The module entry points are `ariadne-ann.hpp`, `ann/ann.hpp`, `ann_version()`,
CMake `ann` / `ariadne-ann`, and Python `pyariadne_ann`.
Neural-domain C++ class and function names remain intentionally unchanged.
The downstream validated/function/set adapter is `ariadne-cps/neural-set`.
The existing serialized manifest format identifier `ariadne-neural`,
SHA-256 domain separators (including `ariadne-neural-model`) and training
checkpoint identifiers are preserved byte-for-byte for compatibility.
Historical entries above describe their original state at the time.


## M9 native CPU efficiency and scalability campaign (2026-12-29)

This section supersedes earlier proposals for external CPU execution backends.
NativeCpu is a production engine, not merely a reference implementation.
No external CPU BLAS, Eigen, LibTorch, MLX or oneDNN execution dependency or
silent fallback is permitted. External execution backends are optional and
exclusively for GPU/NPU acceleration. External CPU libraries may be used in
separate experimental comparisons, never as production dependencies.

### Baseline and contracts

At baseline 6526e4ea651cdb8ffc757c78ed45fe026c47c634, training and batch inference are sequential.
Training evaluates predictions before invoking reverse mode, which recomputes
forward traces. Reverse mode allocates per-sample parameter gradients and
computes input gradients even when training does not need them. Input Jacobians
repeat forward evaluation per output. These are source observations, not measured
bottleneck rankings. Preserve binary64, canonical parameter layout, frozen
snapshots, checkpoint compatibility, loss/reduction semantics, activation
derivative conventions, finite-arithmetic checks and transactional failed-step
behavior. Any change in floating-point accumulation order requires explicit
numerical qualification; do not silently enable fast-math.

Use shared forward/backward operators, contiguous internal batch views,
reusable workspaces, selective derivative requests and direct accumulation.
Keep public API compatibility where feasible. Separate execution planning,
neural operators, native matrix/vector primitives and architecture-specific
microkernels. Use Ariadne Threading for concurrency budgets and deterministic
fixed-block reductions; avoid nested oversubscription. Bound scratch memory,
especially for large parameter counts and worker counts. Select GEMV, small
rectangular GEMM or blocked GEMM according to measured shape-dependent costs.
Retain portable C++20 kernels; evaluate NEON and AVX2/FMA, then AVX-512 or
other ISA extensions only where justified. Dispatch safely on supported CPUs.

### Scientific attribution (mandatory)

Every nontrivial adopted method must be attributed in Doxygen at its actual
implementation site (function, class or module as appropriate), including
existing algorithms when touched and a systematic retrospective audit before
campaign closure. Use @cite with a shared BibTeX bibliography and configure
CITE_BIB_FILES when establishing Doxygen generation. Verify authors, title,
publication and DOI or stable primary-source identifier before adding entries.
Distinguish faithful implementations, adaptations and original contributions.
Design-document citations alone do not satisfy this requirement.

Literature investigation targets (verify primary bibliographic records before
implementation): Goto and van de Geijn on high-performance matrix multiplication;
BLIS on portable microkernel decomposition; Smith et al. on many-threaded
matrix multiplication; LIBXSMM on small matrix kernels; GEMMFIP on fused
packing. Study register/cache blocking, packing amortization, rectangular
kernels, vectorized activations and deterministic parallel reductions.
Do not copy third-party code without license review.

### E0 benchmark design

Keep benchmark_optimizers as a convergence/optimizer comparison; its repeated
linear-target mini-batch is not a representative scalability workload.
Add separate engine benchmarks using the existing Benchmarking infrastructure.
Initial proposed shapes (input, hidden layers, output) are:

| Workload proxy | Shape |
|---|---|
| Pendulum | 2-32-32-1 |
| Cart-pole | 4-64-64-1 |
| Manipulator | 12-128-128-6 |
| Quadrotor | 12-128-128-128-4 |
| Multidimensional control | 32-256-256-256-8 |
| Stress (not claimed representative) | 64-512-512-512-16 |

These are provisional proxies, not validated controller specifications.
Include nonlinear bounded teacher policies, independent training/validation
samples and state-domain coverage; later add documented trajectory-derived
datasets and scalar Lyapunov/barrier candidates with input derivatives.
System-level synthesis and verification remain downstream; do not add a
production dependency on System or Reasoning.

Sweep batch sizes 1,16,64,256,1024,4096; dataset sizes 1k through 1M;
effective workers 1,2,4,8,16 and available maximum; depth, width, activation,
optimizer and frozen-layer fraction in targeted rather than Cartesian sweeps.
Record actual parameter count, worker count, seed, data generation, shapes,
precision and optimizer settings. Measure single inference latency (including
tail percentiles), batch throughput, VJP/Jacobian, training step/epoch,
time-to-target on held-out data, success rate, peak memory and allocation
counts where available. Separate microkernel, operator and end-to-end costs.
Use identical initial snapshots and work for OLD/NEW comparisons, warmups,
repeated paired trials and numerical checks outside timed regions except
where evaluation is part of the defined workload. Report failed convergence
rather than discarding it. Record hardware, compiler, flags and executable
identity. Maintainer runs Release performance measurements locally, not in CI;
CI compiles benchmarks and qualifies correctness. Keep tabular output unwrapped
and capture stdout/stderr. Compare external references separately at matched
precision, shapes, semantics and worker budgets. No arbitrary speedup threshold.

### Roadmap

| Phase | Deliverable | Status |
|---|---|---|
| E0 | Benchmark suite, baseline and profiling | Initial local evidence gate completed; expanded scalability qualification remains in E8–E12 |
| E1 | Reuse forward trace during training | Implemented; 18 available CI checks passed and paired local benchmark reviewed; small-batch anomaly tracked in E2/E12 qualification |
| E2 | Reusable workspaces and contiguous layouts | E2a/b CI green; E2c local qualification reviewed, initial gate complete; residual noisy cases tracked for E3/E12 |
| E3 | Selective backpropagation and direct gradient accumulation | E3a/b CI green; E3c initial local gate complete under strict arithmetic contract; residual controls and full qualification in E12 |
| E4 | Shared native matrix/vector primitives | E4a/b CI green; E4c matched engine comparison and initial scalar baseline recorded; short-row variability to control in E5 |
| E5 | Portable and SIMD microkernels | Qualified: ARM64 and x86-64 source-pinned loaded-library/disassembly gates complete; Xeon E3/E5 end-to-end comparison complete with 243/243 paired fixed-work wins and consistent epoch/time-to-target gains; 18/18 CI checks green |
| E6 | Cache blocking, packing and shape dispatch | Qualified within current FP64 dispatch envelope: production CI green, M3/Xeon end-to-end E6d evidence and focused final Xeon affinity campaign complete (24/24 paired median wins); residual variability, allocator accounting and wider-envelope/full-system qualification remain tracked for E12 |
| E7 | Operator fusion and activation optimization | Closed with documented performance reservations; bounded reuse retained, numerical and functional evidence complete within tested scope; residual cases tracked for E10/E12 |
| E8 | Threading and bounded deterministic reductions | Closed within the measured M3/Xeon reference envelope; E8f3b/c 18/18 Actions checks and Codecov green (97.46% project, 100% public API patch); residual fallback and sustained Xeon training limitations and Python parallel context follow-up tracked in E10/E12 |
| E9 | External-gradient updates (CEGIS L1), inference/VJP/Jacobian optimization, directional and mixed input-parameter derivatives (CEGIS L2) | E9a external-gradient C++/Python API and tests implemented, CI pending; E9b/c planned |
| E10 | Dataset and training-loop scalability | Planned |
| E11 | Matched external experimental comparisons | Planned |
| E12 | Qualification, attribution audit and cleanup | Planned |

Update this master in the same commit as every non-pure-fix increment.
Record implementation scope, evidence, remaining limitations and qualification
status; never claim measured speedups or green CI without evidence.

### Campaign journal

- 2026-12-29: E0 design policy and workload matrix recorded. No runtime or
  benchmark implementation changes in this increment. Baseline timings and
  primary-source bibliography verification remain pending.


### E0 first fixed-work engine benchmark

Added benchmark_engine with five controller-shaped proxies, deterministic
nonlinear synthetic targets, binary64 AdamW, batch sizes 1/16/64/256 and
separate inference and single-update timings. Each trial resets the trainer
outside timing; two warmups and five measured trials per operation, median
nanoseconds, direct CSV stdout without Logging wrapping. Sequential baseline
only. This is a first slice, not a complete E0 qualification: independent
validation datasets, derivative timings, stress cases, configurable sweeps,
memory metrics and convergence campaigns remain pending. Build and CI
qualification pending; no performance measurements yet.

### E10 monitoring and cooperative termination (approved)

Use Ariadne Logging above default verbosity, with configurable reporting
intervals and coordinator-only output. Disabled logging must not construct
messages or compute diagnostic metrics. Reuse already available loss; schedule
validation and expensive diagnostics explicitly, independently of verbosity
when needed for stopping. Keep monitoring separate from stopping policies:
target loss, patience/tolerance, iteration/time budget, external cooperative
cancellation and caller-defined criteria. Stop at committed step boundaries;
optionally retain best snapshot and matching optimizer state. Logging alone
must not alter numerical work or results. Benchmark disabled/enabled overhead
and verify cancellation and checkpoint consistency. Cite adopted methods in
Doxygen with verified primary references. Do not advance E10 ahead of E0-E9.

- 2026-12-29: E0 first benchmark implementation and E10 monitoring policy.
  Published qualification and local timings remain to be established.

### E0 derivative and latency baseline extension

Added single-input inference and full input Jacobian timings at batch one,
mean-reduced batch VJP timings at each batch size, and a 64-512-512-512-16
stress shape (limited to batches 1/16/64 for this initial sweep). Check output
shapes and finite values outside timing. The VJP measures the existing public
API including both parameter and input gradients, not an isolated kernel.
The preceding benchmark compiled on completed Linux/macOS jobs; Format failed
and three Windows jobs were pending at inspection. New qualification pending.
Configurable sweeps, independent validation and convergence remain open.

### E0 configurable fixed-work campaigns

Added shape selection, explicit batch size (up to 4096), sample count and
seed controls to benchmark_engine; use Benchmarking's common warmup option.
CSV includes the seed. Default shape/batch sweep remains bounded, while
explicit selection permits larger stress cases. The previous tip had 18
successful check runs at inspection; Format was not present in that response.
No runtime changes or measured performance claims. Independent validation,
convergence and memory measurement remain pending.


### E0 independent validation and fixed-epoch workload

Optional --epochs enables a deterministic 1024-state training set and
independently seeded 256-state held-out set, with a nonlinear teacher.
Fixed-order minibatches include the final partial batch. Timing includes
batch materialization, optimizer updates and final validation; initial
validation and dataset generation are outside timing. Report initial/final
held-out loss and completed steps separately on stderr. This is a synthetic
behavioral-cloning proxy, not a closed-loop controller qualification or
time-to-target benchmark. The prior tip returned 18 successful checks;
Format was absent from the response. New qualification pending.

### Learning paradigm independence (architectural requirement)

The common native engine must support both imitation learning and reinforcement
learning without separate numerical implementations. Current supervised
MSE/BCE training supports behavioral cloning only; complete RL is not yet
implemented. Design future objective interfaces around reusable forward traces,
caller-supplied output cotangents and explicit parameter-gradient optimizer
updates, with shape, snapshot identity, reduction and finite-value checks.
Support coordinated independent sessions (actor/critic and target networks),
policy distributions, trajectory/replay data and generic progress metrics as
later requirements. Preserve transactional optimizer updates and canonical
snapshot/checkpoint contracts. ANN owns generic learning algorithms and
abstract environment contracts; System/Evolution/Reasoning or application
adapters own dynamics, rollout execution, reward formulation and formal
verification. No reverse production dependency. Prioritize continuous control;
investigate behavioral cloning, DAgger, PPO, TD3 and SAC with verified primary
citations in Doxygen before implementation. Add paradigm-specific benchmarks
when those capabilities exist; do not interrupt E0 or claim RL support now.

### E0 time-to-target and dataset scaling

Added --dataset-size (up to one million states) and optional --target-loss
with --epochs as the budget. Check held-out loss after each completed epoch
in target mode; include those evaluations in timing, report completed epochs,
steps, initial/final loss and reached/censored status. An already satisfied
initial target requires zero updates. Fixed-epoch mode retains final-only
validation. This benchmark-specific stopping loop is not the E10 production
stopping API. Prior tip: 18 successful available checks; Format not returned.
Memory profiling, repeatability of convergence outcomes across trials, and
local baseline measurements remain pending. No runtime changes.

### E0 replay and memory instrumentation

Epoch trials now compare initial/final validation loss, completed epochs,
steps and exact parameter values against the first trial, outside timing.
CSV floating-point output uses max_digits10. Report process-wide peak RSS
in bytes on Linux/macOS via getrusage; unsupported platforms explicitly
report unavailable. This high-water mark includes setup, all operations and
replay verification; isolate a shape/batch in a fresh process for comparisons.
It is not a per-operation allocation count or a kernel workspace measurement.
Allocation profiling and platform-specific memory extensions remain open.
No runtime changes. New CI and local execution remain unverified.

### E0 isolated operations and timing distributions

Use the pinned Benchmarking Runner's warm-up policy directly rather than
repeating one-sample runs; preparation and replay checks remain outside
timing. Retain the median CSV column and append minimum, maximum, MAD,
nearest-rank p95, sample count, warm-up count and effective workers (one
for this sequential engine). The default five samples do not establish
a reliable tail-latency estimate; use more samples for latency campaigns.
An explicit --operation requires a named shape and batch size and rejects
incompatible single-sample or epoch/target options. It executes only the
selected measured operation, enabling fresh-process profiling and RSS
comparisons. Common setup (including sessions, inputs and cotangents) and
verification still contribute to peak RSS; it is not isolated workspace
memory or an allocation count. No new numerical algorithm or production
dependency is introduced. README documents local Release baseline commands.
Parent b7c2272028a8e5630d1719af4a35991986fa0e4e had 18 successful available
checks across Ubuntu, macOS, Windows, coverage and sanitizers; Format was
not returned. This increment requires build and local benchmark verification.

### E0 maintainer fixed-work baseline (2026-12-29)

Maintainer supplied `ann-engine-baseline.csv` in the development conversation
following publication of 759d3d3ebf7aaed497016c1bdd7dced494caa5ca.
Input file SHA-256:
`5d23af604503b0f2dc41af3c108b29c0ca982a13bcc85473b9e0191c6e3baa85`.
The CSV schema matches that commit, but checkout SHA, executable hash,
compiler, flags and machine metadata are not embedded in the supplied
file; attribution to that revision is provisional until confirmed.
All 18 available CI checks at that revision succeeded; Format was not
reported. Local run contains 81 distinct timing rows, seed 42, seven
measured trials, two warm-ups and one effective worker throughout.
No duplicate operation/configuration rows or inconsistent min/median/max
ordering observed. All reported p95 values equal the maximum (nearest
rank with seven observations); do not infer tail latency from them.

Median elapsed times in nanoseconds per complete operation:

| Shape | Batch | Inference | VJP | Training step |
|---|---:|---:|---:|---:|
| pendulum | 1 | 5042 | 11708 | 29833 |
| pendulum | 16 | 67708 | 130834 | 200000 |
| pendulum | 64 | 219208 | 466000 | 628875 |
| pendulum | 256 | 638708 | 1323083 | 1632166 |
| cartpole | 1 | 6375 | 17833 | 43459 |
| cartpole | 16 | 111500 | 248417 | 367958 |
| cartpole | 64 | 395542 | 897083 | 1244500 |
| cartpole | 256 | 1381250 | 3174125 | 4423084 |
| manipulator | 1 | 19459 | 46500 | 128333 |
| manipulator | 16 | 341500 | 712084 | 1138791 |
| manipulator | 64 | 1298334 | 2873292 | 4185291 |
| manipulator | 256 | 5237708 | 11410917 | 16845417 |
| quadrotor | 1 | 36667 | 87417 | 237084 |
| quadrotor | 16 | 623541 | 1299625 | 2039958 |
| quadrotor | 64 | 2409583 | 5257167 | 7735125 |
| quadrotor | 256 | 9768208 | 20885833 | 30705208 |
| multidimensional | 1 | 153625 | 357375 | 1031042 |
| multidimensional | 16 | 2463541 | 5362750 | 8330042 |
| multidimensional | 64 | 9877583 | 21304833 | 31704750 |
| multidimensional | 256 | 39754500 | 85605583 | 125547458 |
| stress | 1 | 657500 | 1520625 | 4390166 |
| stress | 16 | 10288542 | 22289958 | 34802166 |
| stress | 64 | 40788542 | 88865250 | 131771833 |

| Shape | Parameters | Single inference (ns) | Input Jacobian (ns) |
|---|---:|---:|---:|
| pendulum | 1185 | 4208 | 9666 |
| cartpole | 4545 | 6250 | 11959 |
| manipulator | 18950 | 19375 | 208042 |
| quadrotor | 35204 | 36625 | 256500 |
| multidimensional | 142088 | 160375 | 2093125 |
| stress | 566800 | 629417 | 17227250 |

The median of the 81 per-row relative MAD values (MAD/median) is 0.81%;
73/81 are at most 3%. Maximum relative MAD is 7.44%. Whole-process
peak RSS is 80,642,048 bytes (76.91 MiB); this is the sweep high-water
mark, not a per-operation workspace measure.

At batch 64, VJP/inference median ratios are 2.13--2.27 and training
step/inference ratios are 2.87--3.23. Larger networks exhibit almost
linear batch scaling, unlike the smallest pendulum proxy where fixed
costs can be amortized. These ratios compare different complete API
operations and do not decompose the time into forward, backward,
optimizer, allocations or validation. Source evidence of duplicate
forward computation motivates E1, but its actual speedup must be
measured. Jacobian/single-inference ratios grow to 13.05 and 27.37
on the multidimensional and stress proxies respectively; retain
Jacobian optimization in E9, not ahead of shared infrastructure.

E0 remains open: collect machine/build identity, operation-specific
profiling/allocation evidence and fixed-epoch/held-out convergence
baseline before claiming complete qualification. The supplied sweep
does not measure epoch training, convergence, allocation counts,
parallel scaling or comparisons with external engines. Preserve
these medians for matched OLD/NEW runs; repeat paired measurements
on the same hardware before drawing causal speedup conclusions.
No runtime implementation change in this evidence update.

### E0 local evidence collector and profiling protocol

Added benchmarks/run_engine_baseline.py (Python 3.11 standard library,
maintainer-only) to collect checkout and direct dependency identities,
executable SHA-256, CMake configuration, available compiler and hardware
metadata and available ANN compilation commands. Separate CSV stdout from
diagnostic stderr; refuse an existing output directory, dirty tracked
checkout or non-Release configuration, retain exit codes and check
identity again at completion. The script cannot prove a pre-existing
binary came from the recorded checkout, so explicitly rebuild first.
The optional fixed-work sweep repeats the previous parameters. Default
new cases: five fixed epochs, 1024 training states, 256 held-out states,
pendulum B16, cartpole B64, quadrotor B64; exploratory pendulum B64 target
0.001 with a 20-epoch budget. All use seed 42, one effective worker and
three measured trials with one warm-up (except the optional fixed-work
sweep, seven trials/two warm-ups). These are selected initial cases,
not an exhaustive workload matrix or convergence target qualification.

Documented independent allocation profiling using macOS Instruments
Allocations and Linux heaptrack. Record allocation counts and requested
bytes by stack, not misleading per-trial quotients of process-wide totals.
Run CPU sampling separately. No global allocator interception, production
dependency, CI performance run or runtime numerical change. Profiled
timings are not baseline timings. No claim that allocation profiling
has been executed yet. Tool usage checked against the xctrace manual
and the upstream heaptrack documentation.

Collector smoke-tested with a temporary Git repository, synthetic Release
cache and dummy executable: five successful runs, separate stdout/stderr,
manifest completion, refusal of existing output directory and preservation
of a nonzero exit code. This does not qualify execution against the actual
ANN engine or Instruments/heaptrack. Prior tip 31aab8065675fd4cdc70b6d422e36ad2424ddf35
had 13 successful and five pending available checks, no known failures
and Format absent at inspection. Local profiling results and actual epoch
baseline remain the E0 evidence gates before E1.

### E0 identified local baseline and epoch evidence (2026-12-29)

Maintainer supplied ann-e0-evidence.tar.gz, SHA-256
9387c651bcfd4af2074151c4b1242c0b76023464cd7c8b6ac3b359aff4744551.
Manifest reports campaign_complete=true, five successful processes and
checkout 3fcb15724bef746a7f711555f4258ce89df03588, executable SHA-256
0f3f54eb10b00bc3ea0afe969a21d18adffa2c004203072758aa18977fd72b19.
Apple M2 Ultra, arm64, 24 logical/physical CPUs, 64 GiB RAM,
Darwin 25.6.0; AppleClang 21.0.0 (clang-2100.3.34.2), CMake 4.4.2,
Ninja, single-configuration Release, -O3 -DNDEBUG, GNU C++20, arm64.
Compile commands SHA-256
4e9571832d6d3358e3eaf29ee78dde4307b331c347e92383e79f1488bfee65ee.
CMake cache SHA-256
db41f8b715146ef7d7ffc700c1da6bd26e8022b1393b9251626a2f1694720a03.
Direct dependency pins:
Benchmarking 8dca1e7eb605a378852e574632c9e9b82641f582,
Build 5e6444ffb2db773a2f0a333b83936054a9aaec0f,
PythonCommon f5ce8d588b4f10a705cf09c1540d4bd0faf097cc,
Threading dbaf62b1956de605433bc392017bdf6a73942c65,
Testing 26bef6a9499676fc041b26a0be39bb0b1f482df0.
Manifest records local build identity, not independent proof of executable
provenance. Do not copy machine-local paths from the manifest into the repo.

Use this identified run as the preferred E0 OLD reference. Fixed-work:
81 distinct timing rows, seed 42, seven trials/two warm-ups, one worker.
Median relative MAD 0.493%; maximum 5.607%; all nearest-rank p95 values
equal the respective maximum. Sweep peak RSS 71,122,944 bytes (67.83 MiB).
Median times (ns per complete operation), preserving the full sweep:

| Shape | Batch | Inference | VJP | Training step |
|---|---:|---:|---:|---:|
| pendulum | 1 | 1583 | 4041 | 10416 |
| pendulum | 16 | 22750 | 55458 | 81083 |
| pendulum | 64 | 90167 | 217416 | 306000 |
| pendulum | 256 | 357750 | 867916 | 1238250 |
| cartpole | 1 | 5209 | 14958 | 34042 |
| cartpole | 16 | 81750 | 204209 | 291875 |
| cartpole | 64 | 323625 | 769375 | 1095417 |
| cartpole | 256 | 1274167 | 3058250 | 4352916 |
| manipulator | 1 | 19250 | 46500 | 128792 |
| manipulator | 16 | 320792 | 706125 | 1090041 |
| manipulator | 64 | 1285250 | 2802792 | 4164583 |
| manipulator | 256 | 5152584 | 11233250 | 16732834 |
| quadrotor | 1 | 36667 | 93250 | 245500 |
| quadrotor | 16 | 613417 | 1305250 | 2037209 |
| quadrotor | 64 | 2438666 | 5187500 | 7759459 |
| quadrotor | 256 | 9758417 | 22246458 | 30967250 |
| multidimensional | 1 | 153917 | 371959 | 998875 |
| multidimensional | 16 | 2441375 | 5255208 | 8185916 |
| multidimensional | 64 | 9800250 | 21308000 | 32017916 |
| multidimensional | 256 | 39527792 | 85014375 | 125186542 |
| stress | 1 | 626750 | 1550708 | 4317459 |
| stress | 16 | 10277000 | 22343417 | 34579917 |
| stress | 64 | 40209500 | 88520375 | 129606833 |

| Shape | Single inference (ns) | Input Jacobian (ns) |
|---|---:|---:|
| pendulum | 1458 | 3167 |
| cartpole | 5042 | 9625 |
| manipulator | 19292 | 206291 |
| quadrotor | 36417 | 260459 |
| multidimensional | 154209 | 2083083 |
| stress | 660667 | 17049417 |

Compared with the first uploaded sweep (whose machine/build identity
was not recorded), all 81 keys match. Median new/old timing ratios
by shape: pendulum 0.4084, cartpole 0.8201, manipulator 0.9908,
quadrotor 1.0037, multidimensional 0.9937, stress 0.9936.
Across the four larger shapes the median ratio is 0.9943, range
0.9394--1.0667. The smaller shapes differ materially despite no engine
optimization between the two recorded repository revisions.
The cause is unestablished; possible environmental, warm-up, build
or measurement effects must not be presented as confirmed. Low
within-run MAD does not establish between-run reproducibility.
Do not claim an algorithmic speedup. Use paired OLD/NEW runs with
identical build options and randomized/alternating order, particularly
for the smallest workloads.

Epoch results, seed 42, 1024 training and 256 independently seeded
held-out states, one warm-up and three measured trials, one worker:

| Workload | Batch | Epochs | Steps | Median ns | Initial held-out loss | Final held-out loss | Peak RSS bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| pendulum fixed | 16 | 5 | 320 | 25138500 | 0.10372442697770856 | 1.5970691000840399e-06 | 2719744 |
| cartpole fixed | 64 | 5 | 80 | 91600625 | 0.30674642040123246 | 0.00084024041489846825 | 3162112 |
| quadrotor fixed | 64 | 5 | 80 | 637764583 | 0.62039030213273516 | 0.0049540530846458259 | 8568832 |
| pendulum target | 64 | 3 | 48 | 15673042 | 0.10372442697770856 | 0.00063896866008017852 | 2654208 |

Pendulum reached the exploratory 0.001 threshold after three of the
allowed 20 epochs; target-mode timing includes per-epoch validation.
All four runs passed their built-in exact replay checks as evidenced
by successful completion. This is single-seed synthetic behavioral
cloning, not statistical convergence qualification or control safety.
Fixed epoch cases include final held-out evaluation in elapsed time.
Process RSS includes common setup and verification, not just training.

The actual collector execution is now confirmed by the supplied archive.
No allocation traces or sampled CPU stacks are included. E0 still needs
the targeted profiling evidence agreed before E1. Prior tip had 16
successful and two running available CI checks, both Windows arm;
Format was not returned. No engine or benchmark implementation changes
in this evidence-only update.

### E0 macOS native profiling alternative (no Instruments requirement)

Maintainer requested avoiding a full Xcode installation. Added a
maintainer-only macOS collector using the OS sample and malloc_history
tools (see their local manual pages; malloc_history -allEvents includes
allocation/free history with MallocStackLoggingNoCompact, whereas
-allBySize -highWaterMark reports live allocations at the peak).
Build an optimized symbolized executable separately from Release.
Sample a quadrotor B64 80-epoch workload for five seconds, then collect
three independent allocation profiles (infer_batch, batch_vjp, train_step;
three trials, zero warm-ups). Selected workloads are exploratory, not
a comprehensive profile. The benchmark-only ARIADNE_ANN_PROFILE_WAIT=1
handshake emits a marker and waits on stdin after the selected operation
and RSS report; no wait in normal runs or timed regions. The collector
holds the child alive until the malloc tools complete, with bounded
timeouts and cleanup on failure. No allocator replacement, production
engine change or CI profiling. Event logs include setup, trial resets
and verification; use stack attribution, not total events divided by
trial count. A successful tool exit still requires inspection of
symbolization and report content. No native macOS execution verified
in this increment. Prior tip 31e3d01e4d07101e59dc9281b4109f6fc363aca7
had 16 successful, two running available checks and no reported Format.
E0 remains open until the targeted profiling evidence is received and
interpreted; retain the identified Release baseline for E1 comparisons.

### E0 targeted profiling evidence and exit gate (2026-12-29)

Native archive ann-e0-profile.tar.gz SHA-256
ba33b55f72c15616da9d2573b209873f60b932bb4842137584ded188620f796e.
Manifest checkout 045a532a388f7b8682553da2de2ea24414d859de,
executable SHA-256 dd713a2eb571e695ca5e93e31bd3e6962b5b739aa8b983f397c5250f5403d097,
cache SHA-256 dc1c74c1d834aef5625fbc142819e291c98bb8e3b2a29ead858bb9afbb2d754c.
All four collector processes completed successfully. macOS 26.6.2
(25G83), separate optimized symbolized build. Native sample report
contains 4246 main-thread observations and shows the two separate
forward paths in train_batch. The native allocation event reports
give these process-wide ALLOC counts and sums of requested bytes
(excluding VM_ALLOC and FREE), quadrotor B64, three trials, zero warmups:

| Operation | ALLOC events | Cumulative requested bytes |
|---|---:|---:|
| infer_batch | 1423 | 2538920 |
| batch_vjp | 4882 | 59341832 |
| train_step | 6076 | 65900552 |

Both VJP and training reports contain exactly 192 allocations of
281632 bytes with differentiate_validated on the stack, totaling
54073344 bytes each (64 samples x 3 trials x 35204 parameters x
8 bytes). This is cumulative traffic, not live memory. E3 should
remove the per-sample full parameter gradient while preserving
gradient semantics and accumulation order where feasible.

Independent Instruments Time Profiler export ann-cpu-export.zip
SHA-256 bef6ff85aefb324ff08c8486df511b8e57dfc790b279782e7da691cd6756d6ee.
TOC: Instruments 27.3 (27C47), macOS 26.6.2 (25G83), quadrotor B64,
80 epochs, 1024 training states, concurrency 0, zero warmups, three
trials; target exit status 0, recording duration 31.769270 s.
XML contains 30911 rows, all main thread of benchmark_engine,
Running state and 1 ms sample weight. Resolve XML id/ref links for
both backtraces and frames; count each row once, including inline
frames only as stack context. One row has a sentinel instead of a
backtrace. Mutually exclusive stack categories, denominator all rows:

| Stack category | Samples | Share (%) |
|---|---:|---:|
| Forward under train_batch loss evaluation | 9597 | 31.047 |
| Forward under train_batch VJP | 9493 | 30.711 |
| differentiate_validated outside forward | 6634 | 21.462 |
| differentiate_batch outside per-sample differentiation/forward | 4534 | 14.668 |
| Remaining train_batch loss evaluation | 88 | 0.285 |
| Remaining train_batch work | 435 | 1.407 |
| Held-out loss_batch | 61 | 0.197 |
| Outside these calls (including sentinel) | 69 | 0.223 |

Forward categories require the forward frame and train_batch
ancestor, separated by differentiation ancestry; other categories
are assigned by the deepest applicable operation. These are sample
weights, not exact CPU durations or exclusive instruction costs.
Combined forward share 61.758%; hypothetical removal of first
forward with zero compensating cost gives 1/(1-9597/30911)=1.4503x,
not a measured speedup. Inlining and stack attribution may limit
comparison with native sample. Both tools independently identify
the duplicate forward as a major cost. Preserve finite checks and
numerical semantics; do not infer permission to use fast-math.

Instruments Allocations launch stalled before main: native stuck
process sample shows 871 observations in dyld initialization through
Xcode's liboainject.dylib, 869 in its usleep/nanosleep path.
No ANN computation on those stacks. Precise cause of the Instruments
startup wait remains unknown. Do not modify ANN or disable platform
security to work around it. Native malloc_history evidence satisfies
the initial allocation profiling gate; Instruments Allocations
remains optional for later investigations. No profiled timings used
as Release baseline.

E0 initial evidence gate is now complete: identified Release
fixed-work and epoch baseline, CPU sampling and allocation attribution.
This is not final full-matrix performance qualification; retain
parallel/shape scaling, external comparisons, cleanup and repeated
paired measurements in their scheduled phases. E1 is next: reuse
forward traces without introducing a public generic tape or changing
loss, reduction, freeze masks, snapshot or transactional semantics.
No engine change in this evidence update. At inspection the current
main had all 18 available CI checks successful, including both
Windows Release jobs; Format not reported. New commit qualification
is separate.

### E1 one forward evaluation per training sample (2026-12-29)

Separate the existing native CPU reverse sweep from trace construction.
Training now obtains predictions and private per-sample forward traces in
one batch pass, computes the existing loss/cotangents with the same loop
and scaling, and invokes the shared reverse sweep and batch reduction.
A private, source-only callback interface connects training.cpp to
inference.cpp once per batch; no public tape, new backend or API change.
Keep the existing inference-only path, standalone VJP, Jacobian,
parameter-gradient allocation and input-adjoint computation. E2/E3/E9
remain separate. All inputs and targets are validated before numerical
work, loss is fully evaluated before reverse, cotangents remain checked,
finite arithmetic and parameter/sample accumulation order are unchanged,
and optimizer updates remain transactional. Retain the existing snapshot
copy and optimizer update code for a focused E1 comparison.

Trade-off: holding traces for all samples temporarily increases memory
from one sample's activations/preactivations to batch-size times the
network activation footprint. Do not equate this with batch-size times
parameter count. E2 will address workspace/layout, and E3 will eliminate
per-sample full gradient allocations. Preserve the observed error
semantics rather than interleaving loss and reverse sample-by-sample in
this increment.

Add an independent recomputing inference/VJP C++ regression oracle for
MSE and BCE logits, every activation, multi-output and multi-step SGD;
check returned loss, moments and parameters, malformed last input after
successful steps, and rollback on a nonfinite input adjoint despite
finite loss. Existing optimizer, freeze and checkpoint tests unchanged.
Document the dense backpropagation and two-phase reverse AD methods at
their implementation sites with verified Nature/JMLR references in
doc/references.bib; shared Doxygen generation is coordinated separately.

Parent d63cb6abcdd4f4f2baac7d80cc2a0e7db66a0425 had 14 successful,
four pending checks and no reported Format. No measured improvement
claimed. Qualify new CI and run paired local Release comparisons using
OLD d63cb6a versus this E1 revision, separate worktrees/builds, identical
compiler/settings, seeds, shapes and alternating run order. Prior E0
profiling predicts at most about 1.45x if the redundant forward cost
vanishes without compensating overhead. Compare training loss, numerical
results, inference/VJP unchanged controls and peak RSS; E1 remains open
until these checks are reviewed.

### E1 paired local Release qualification (2026-12-29)

Maintainer archive ann-e1-comparison.tar.gz, SHA-256
dbeab972b55eb96d4092be4df0a89afdf12aafe1ff0bd950d964030a672e9347.
OLD d63cb6abcdd4f4f2baac7d80cc2a0e7db66a0425 executable SHA-256
f42b35e705bb6c0919532c7707e86181cf7c04f19c5b68c7b5ca41eefc2a06e0;
NEW 6ab0d66eba2e987db9defead637d948011d03622 executable SHA-256
a46de82df62e2814127fc505da99e99cb8db290f6e561d03aab20cb6c2f90d9b.
Three trials per variant, all manifests complete and all 30 process
exit codes zero. M2 Ultra arm64, Darwin 25.6.0, AppleClang
21.0.0 (clang-2100.5.3.3), selected full Xcode toolchain, CMake
4.4.2, Release -O3 -DNDEBUG, same recorded CMake configuration,
compiler version and direct submodule status. Normalized ANN compile
commands and run arguments match for the first OLD/NEW pair.
This is the matched comparison, not a direct comparison with the
earlier CLT-toolchain baseline. 486 fixed-work rows, 81 per trial,
seed 42, one worker, two warmups, seven samples per row.

For each matched case, report median of three paired ratios
OLD median_ns / NEW median_ns (not ratio of aggregated times).
The OLD and NEW timing columns below are separate medians across
the three trials, in ms. Across 69 paired train_step observations
(23 shape/batch cases), median speedup 1.4052x. Median per-case
speedup exceeds one in 22/23 cases; all three trials improve in
20/23 cases. Batch 64 results:

| Shape | OLD ms | NEW ms | Median paired speedup | Paired range |
|---|---:|---:|---:|---:|
| pendulum | 0.307083 | 0.224666 | 1.3666 | 1.1939–1.3668 |
| cartpole | 1.112584 | 0.830000 | 1.4052 | 1.3260–1.4486 |
| manipulator | 4.180333 | 2.909250 | 1.4366 | 1.4317–1.4720 |
| quadrotor | 7.693208 | 5.357958 | 1.4358 | 1.4282–1.4661 |
| multidimensional | 31.419667 | 21.478584 | 1.4628 | 1.4587–1.4694 |
| stress | 129.488250 | 88.824500 | 1.4565 | 1.4539–1.4591 |

Quadrotor B64 closely matches the earlier 1.4503x theoretical
estimate. Across all paired control observations median ratios:
infer_batch 1.00074, infer_single 0.99980, input_jacobian 0.99913,
batch_vjp 1.00193. These aggregate results do not prove every case
is unchanged. Notably pendulum B1 train_step ratios
0.7698, 1.0762, 0.5321 (OLD/NEW ns: 29125/37834, 10000/9292,
10709/20125). First-trial pendulum controls also differ strongly
from later trials (e.g. B64 infer_batch 218375/368875 ns vs about
90000 ns in later trials). Cartpole B64 inference median paired
ratio 0.9302. Do not assign causal slowdown to E1 from these
noisy data, or dismiss it as established noise. Recheck isolated
short cases with more warmups/repetitions, controlled conditions
and matched OLD/E1/E2 comparisons. Preserve the small-batch
regression investigation in E2 and final E12 qualification.

Epoch and target runs use one warmup, three samples, seed 42,
1024 training states and one worker. All six variants/trials
report identical validation lines within each scenario, including
initial and final losses, completed epochs, steps and target status
at printed precision. Built-in replay completed without failure.
This is not a cross-revision bitwise checkpoint comparison.

| Scenario | OLD median ms | NEW median ms | Median paired speedup | Final loss |
|---|---:|---:|---:|---:|
| pendulum B16, 5 epochs | 24.627333 | 18.235708 | 1.3498 | 1.5970691000840399e-06 |
| cartpole B64, 5 epochs | 91.781167 | 65.881666 | 1.3947 | 0.00084024041489846825 |
| quadrotor B64, 5 epochs | 631.930625 | 439.717542 | 1.4413 | 0.0049540530846458259 |
| pendulum B64, target .001 | 15.572667 | 11.315125 | 1.3799 | 0.00063896866008017852 |

Target reached at 3 epochs/48 steps in all runs. Fixed-work process
peak RSS median OLD 68812800 bytes (65.625 MiB), NEW 74907648
bytes (71.4375 MiB), approximately +8.86%; ranges 68632576–
76562432 and 74809344–85622784 respectively. Quadrotor epoch
median RSS 9043968 vs 9519104 bytes. Process-wide RSS includes
other operations and allocator retention and is not an isolated
measurement of trace memory. E2 should reduce temporary allocations
and improve layout; E3 retains the full per-sample gradient target.

At review, all 18 returned CI checks at 6ab0d66 passed, including
sanitizers and Windows; no Format check was returned. E1 initial
functional and paired performance gate reviewed, with small-batch
anomalies explicitly retained as follow-up. Proceed to E2; no final
E12 qualification claimed. This commit records evidence only,
without changing the engine or running performance tests in CI.

### E2a contiguous forward trace storage (2026-12-29)

Replace the vector-of-vectors per-sample forward trace from E1 with
a private sample-major contiguous slab. For a network with layer
output widths w_l, each row has 2*sum(w_l) binary64 elements,
holding activation and preactivation slices for each layer. The
original input is borrowed from the validated batch for the reverse
sweep. Construct layer offsets once per operation, with checked
size arithmetic against vector max_size before allocating the slab.
No public layout, parameter order or ownership changes. A shared
dense layer kernel serves both plain inference and traced forward;
traced forward writes intermediates directly into disjoint spans
and does not allocate or copy a vector per layer. Training still
copies the final output to the existing loss callback. Standalone
batch VJP uses one trace row overwritten only after the previous
reverse sweep and reduction; training retains all rows until
loss evaluation and reverse sweeps complete. Single VJP uses one
row; input Jacobian continues its existing per-output algorithm
(E9). Empty Sum does not allocate a trace. No cross-call mutable
cache, no new numerical algorithm or external backend.

The dense affine/activation and reverse operations, finite checks,
sample order, FMA accumulation and mean scaling are unchanged.
Existing reverse-mode literature attribution stays at the shared
layer and reverse sweep. Add a heterogeneous-width, multi-activation
C++ regression comparing Sum and Mean batch VJP with independently
computed single VJPs, and repeated execution on the same frozen
session; retain E1 training and existing independent derivative
oracles. The structural reduction is in heap allocation frequency
and intermediate copies, not a measured reduction of RSS. Training
still stores the full batch of intermediate activations.

E2b next: reuse reverse scratch buffers and consider inference
temporary buffer reuse, keeping parameter-gradient elimination
and selective derivatives in E3 and Jacobian changes in E9.
Qualify E2 with matched E1/E2 and cumulative OLD comparison,
isolated small-batch repeats and local allocation profiles. The
known pendulum B1 anomaly stays open, and no new speedup is
claimed. Parent 9f69e9cd324b5aa252cdd3a843cf37df901db00f had all
18 available CI checks successful; Format not reported. New
implementation CI pending; no local performance measurements
or CI profiling in this increment.

### E2b reuse hidden-layer forward and reverse buffers (2026-12-29)

Use two operation-local buffers, sized once to the maximum hidden
width of each layer-index parity. Adjacent layers always occupy
different buffers. Forward-only inference borrows the original input,
writes hidden values into alternating spans and writes the final
layer directly into the owning result row. The same scratch layout
serves reverse adjoints: borrow the output cotangent, accumulate
intermediate adjoints in alternating spans, and write the final
input gradient directly into its result vector. Explicitly zero the
active destination slice before each reverse accumulation, even
when a buffer was previously used for another sample or layer.
Reuse these buffers across the entire inference/VJP/training batch,
with no persistent mutable cache or lifetime changes to returned
vectors. Single-layer networks allocate no hidden scratch buffers.
Empty batches preserve prior validation and zero-gradient semantics.

This is a storage optimization of the existing attributed forward
and reverse algorithms, not a new numerical method. The parameter
gradient is still materialized per sample and reduced in the
original order; no selective gradient work or direct accumulation
is introduced before E3. Preserve each arithmetic operation, finite
checks, pre-update loss, masks and transactional updates. Input
Jacobian continues to use its original per-output algorithm (E9).
All storage is local to the operation; no new shared state or
public API. Scratch is reused within a call, not between training
steps. A later cross-call workspace decision must be justified
separately by evidence and ownership/concurrency requirements.

Add an exact independent inference oracle with five unequal-width
identity layers, unit weights and zero biases, mixed-sign and zero
samples, plus repeated and empty batches. Strengthen the existing
mixed-activation batch VJP regression with a zero cotangent between
nonzero rows to detect stale reverse scratch. Retain the E1
training/rollback and independent finite-difference tests.

E2a parent dcf3c367466ddfe31e94368d8fffdd7c5bb74f10: all 18 returned
CI checks successful; no Format check returned. E2b new CI and local
measurements pending. E2c must compare E1 against E2b and retain the
pre-E1 OLD cumulative reference, using matching Release builds and
alternating order. For pendulum B1 and the noisy controls isolate
train_step, infer_batch and batch_vjp with increased warmups and
51 samples, repeating across independent process launches; compare
cartpole B64 inference as well. Collect matched macOS allocation
profiles of E1 and E2b using separate symbolized builds, not for
timings. Keep remaining per-sample parameter gradient traffic as the
E3 target. No performance tests run in CI and no measured speedup
or memory reduction claimed yet.

### E2c matched local performance and allocation qualification (2026-12-29)

Maintainer archive ann-e2-evidence.tar.gz SHA-256
7ccd3382d673c60c3295ad6b4423fb494a693a45fd0d3f660f4528d6eac38462.
Read all nine Release campaign manifests and CSVs, the 36 isolated
case CSVs and both native profiling manifests/event histories.
All nine campaigns complete, all 45 recorded process exit codes
zero. Both profiling campaigns complete, eight process exit codes
zero. Three repetitions each at OLD d63cb6a, E1 6ab0d66 and E2
92e560049bb92175a3b18ee6f377ced4ccf082e6. Executable SHA-256:
OLD f42b35e705bb6c0919532c7707e86181cf7c04f19c5b68c7b5ca41eefc2a06e0,
E1 a46de82df62e2814127fc505da99e99cb8db290f6e561d03aab20cb6c2f90d9b,
E2 11bcc3ebbb5937817597a7620634fccd124abbaf35451f046094bbd7573a372b.
Same recorded hardware (M2 Ultra, 24 cores, 64 GiB), OS, compiler
AppleClang 21 clang-2100.5.3.3, full Xcode toolchain, CMake
configuration (Release -O3 -DNDEBUG, Unix Makefiles), direct
submodules, normalized ANN compile commands in all nine manifests.
729 fixed-work rows, 81 per campaign; identical case keys.
Ratios below are median of matched repetition ratios, not ratios
of separately aggregated times. Aggregate across all paired
observations of each operation:

| Operation | OLD/E1 | E1/E2 | OLD/E2 | Cases with E2 improvement over E1 |
|---|---:|---:|---:|---:|
| train_step | 1.3797 | 1.0318 | 1.4332 | 18/23 |
| batch_vjp | 0.9923 | 1.0257 | 1.0124 | 20/23 |
| infer_batch | 0.9907 | 1.0082 | 0.9986 | 12/23 |
| infer_single | 0.9868 | 1.0076 | 0.9996 | 3/6 |
| input_jacobian | 0.9812 | 1.0285 | 1.0090 | 5/6 |

Batch 64 training (median times ms, paired ratios):

| Shape | OLD | E1 | E2 | E1/E2 | OLD/E2 |
|---|---:|---:|---:|---:|---:|
| pendulum | 0.30729 | 0.21704 | 0.20921 | 1.0966 | 1.5176 |
| cartpole | 1.15500 | 0.80321 | 0.82400 | 0.9748 | 1.4252 |
| manipulator | 4.24600 | 3.02517 | 2.90263 | 1.0451 | 1.4628 |
| quadrotor | 7.77025 | 5.57533 | 5.41579 | 1.0333 | 1.4347 |
| multidimensional | 32.18000 | 22.71329 | 21.95542 | 1.0438 | 1.4546 |
| stress | 141.48642 | 98.22862 | 92.08271 | 1.0732 | 1.5365 |

All nine validation lines identical within each epoch/target
scenario, at printed precision; no claim of cross-revision bitwise
checkpoint equality. Median times ms and matched ratios:

| Scenario | OLD | E1 | E2 | E1/E2 | OLD/E2 |
|---|---:|---:|---:|---:|---:|
| pendulum B16, 5 epochs | 26.03487 | 19.45721 | 16.94592 | 1.1537 | 1.5364 |
| cartpole B64, 5 epochs | 97.22446 | 69.56404 | 66.40658 | 1.0307 | 1.4528 |
| quadrotor B64, 5 epochs | 648.34079 | 462.60596 | 453.26846 | 1.0177 | 1.4365 |
| pendulum B64, target .001 | 16.17950 | 11.72421 | 10.73350 | 1.1014 | 1.4993 |

Target reached at 3 epochs/48 steps, final loss
0.00063896866008017852. Process-wide fixed-work peak RSS medians
75.671875, 87.390625 and 79.140625 MiB for OLD/E1/E2 respectively.
E2 -9.44% versus E1, +4.58% versus OLD. Do not equate RSS with
isolated scratch storage; allocator retention and other operations
contribute.

Isolated 20-warmup/51-sample repetitions, process medians ns:

| Case | OLD trials | E1 trials | E2 trials | E1/E2 | OLD/E2 |
|---|---|---|---|---:|---:|
| pendulum B1 train_step | 14875,9625,9125 | 8833,8125,7958 | 7625,8000,7625 | 1.0437 | 1.2031 |
| pendulum B1 infer_batch | 2917,1542,1500 | 1625,1459,1500 | 1459,1459,1459 | 1.0281 | 1.0569 |
| pendulum B1 batch_vjp | 6500,3833,3917 | 4166,3917,3917 | 3500,3542,3542 | 1.1059 | 1.1059 |
| cartpole B64 infer_batch | 397833,327917,320625 | 332625,324042,323834 | 318250,317709,322042 | 1.0199 | 1.0321 |

Prior pendulum B1 slowdown and cartpole B64 inference slowdown
not reproduced in these isolated runs; all three E2 train_step
pairs improve on E1 and OLD. This supports closing the initial
investigation, not a proof of absence of small-case regressions.
Isolated CSVs lack separate per-process manifests, so attribution
uses supplied filenames and the identified campaign builds.
Full sweeps still contain noisy cases: E1/E2 median cartpole
B1 VJP 0.889, B16 training 0.945, B64 inference 0.921; repeat
cartpole B1 VJP and training, B16 training and B64 training/inference
at E3/E12, alongside pendulum B1 controls. Do not dismiss all
differences as noise or claim uniform improvement.

Native malloc_history allocation histories, quadrotor B64,
three trials, zero warmups. Separate symbolized builds; recorded
E1 executable SHA-256
6e6abe62e5041b0169c1c3914827fcac4d5db1b32eb1ddd40c0b875560aa4452,
E2 8589a6197745f4f9dfa55756fbfae75589e475dd4a83ce023dbb3853d934fcb7.
Manifest identifies checkout, direct submodules, executable/cache
hash and OS; does not record full compiler flags for these builds.
Count ALLOC lines and sum requested size (exclude FREE and VM_ALLOC).

| Operation | E1 ALLOC | E2 ALLOC | E1 requested bytes | E2 requested bytes |
|---|---:|---:|---:|---:|
| infer_batch | 1423 | 661 | 2538952 | 1936808 |
| batch_vjp | 4882 | 862 | 59341864 | 56886056 |
| train_step | 5122 | 1291 | 65295496 | 64009928 |

Allocation counts fall 53.55%, 82.34%, 74.80% respectively.
Requested traffic falls 23.72%, 4.14%, 1.97%, not comparable
to peak live bytes. These counts include process setup and
verification. In both revisions and both VJP/training reports,
192 ALLOC lines of 281632 bytes are attributable to reverse_trace
or differentiate_validated stacks: 54073344 bytes per operation
report, unchanged. E2 training still spends approximately 84.5%
of requested allocation bytes on these per-sample parameter
gradients. This strongly supports proceeding to E3 direct
accumulation rather than adding persistent caches without evidence.
Do not use the instrumented timings as Release measurements.

All 18 available CI checks at E2b 92e5600 passed including
sanitizers and Windows; Format not returned. E2 initial gate
complete, E3 next. Preserve per-parameter sample accumulation
order, finite products/checks and transactional failures; qualify
selective gradients with an explicit contract before skipping
checks on otherwise computed derivatives. Final full-matrix
qualification and residual case investigation remain in E12.
Evidence-only commit; no new engine implementation, CI benchmark
execution or external CPU backend.

### E3a direct batch parameter-gradient accumulation (2026-12-29)

Use one canonical parameter-gradient destination for the batch, initialized
once to positive zero. The same attributed reverse sweep writes a
standalone VJP or accumulates into the batch destination through a
compile-time write policy. A sample's weight derivative still uses
finite_product(delta, activation), rounded and checked separately;
batch accumulation still uses finite_fma(1, derivative, accumulator).
Do not replace these with fma(delta, activation, accumulator).
Bias derivatives follow the same write policy. The per-parameter sample
order, input-adjoint arithmetic and sum-then-divide Mean are unchanged.
Each parameter is visited exactly once per sample. Reduction of different
parameters now interleaves with the reverse sweep, so if multiple
arithmetic failures coexist the first reported overflow diagnostic may
differ; all are still overflow_error and no partial result is exported.
The destination is operation-local; optimizer and checkpoint updates
remain transactional. No public API or canonical representation changes.

Remove the full temporary parameter vector and separate full-vector
reduction pass for every batch sample (including training), not the
owning gradient returned by a standalone VJP. Based on the E2 evidence
recorded in this plan, the 192 temporary allocations of 281632 bytes
in the Quadrotor B64 three-trial VJP/training profiles are the specific
target: 54073344 requested bytes attributable to that temporary.
This is a structural prediction, not a measured reduction in total
allocation bytes, peak RSS or elapsed time. The public batch result
still owns input gradients; the private training path still calculates
and stores them and all frozen-layer derivatives. E3b will first
separate requested output storage from derivative checks; any
elision of arithmetic that could formerly throw needs an explicit
contract, not an implicit change in failure semantics. E9 remains
responsible for Jacobian algorithm improvements.

C++ regressions cover separate product rounding versus fused reduction,
per-parameter sample order, signed zero of standalone versus batch
gradients, overflow in individual products even when fusion could
hide it, overflow of the unscaled Sum and Mean, and a successful
subsequent VJP after failure. Add a training rollback check after an
already completed update: finite loss and individually finite weight
derivatives whose batch sum overflows, unchanged snapshot/moments/step
counter and successful subsequent update. Existing independent
derivative oracles and training/checkpoint tests remain applicable.

Parent ed934af2736eafbacf47709218d4d5ef636aa8f0 had all 18 returned
CI checks successful, Format not returned. New E3a CI pending. No
local benchmark or allocation measurement performed here. E3 local
qualification remains planned after the selective-output increment;
compare E2 and cumulative OLD, retaining the isolated Pendulum and
Cartpole cases and matched allocation evidence. No performance tests
in CI, no external CPU runtime.

### E3b selective derivative output without weakening arithmetic (2026-12-29)

Select input-adjoint ownership at compile time in the shared batch reverse
implementation. The private training entry point returns only the mean
canonical parameter-gradient vector, not a public batch VJP result.
The reverse sweep accepts caller-owned spans for both gradient destinations.
Training reuses one operation-local input-adjoint row for every sample
and clears its active destination before accumulation. Public single
and batch VJP still return all requested input gradients, including the
original mean scaling, with independent owning rows. Training skips
mean scaling of the discarded finite input adjoints (division by a
positive batch size cannot overflow). No separate reverse algorithm,
persistent mutable cache, new public function or backend.

The existing strict checked-arithmetic contract is deliberately retained:
all input adjoints, all parameter derivatives including frozen layers,
and all parameter batch sums must be finite. Freezing suppresses optimizer
updates, not these checks. A parameter derivative or reduction overflow
in a frozen layer, or an overflowing input adjoint, still fails the
whole step even when that derivative is not returned or used to update
parameters. Document this in the public training class Doxygen.
Skipping such arithmetic, including early termination at the first
trainable layer or omitting the frozen-layer reduction, would change
which finite-forward/finite-loss workloads succeed. Do not silently
make that change as a performance optimization. A truly selective
arithmetic mode would need an explicitly agreed observable contract;
retain it as a possible future opt-in design, not a second implicit
training path. E9 continues to own the input Jacobian algorithm.
The E3a product rounding, reduction order, finite checks, loss and
transactional optimizer behavior remain unchanged.

For B samples and input width I, training input-adjoint result
storage decreases from B owning vectors of I doubles plus B vector
descriptors to one I-double scratch vector; arithmetic through the
first layer is retained. The public VJP still has B returned rows.
At Quadrotor B64 and three measured trials the direct code-level
target is 3*(64-1)=189 fewer input-adjoint row allocations plus
three fewer outer result-vector allocations, in addition to the E3a
parameter-gradient savings. These are structural counts, not measured
allocator events or a predicted speedup. Avoid claiming elimination
of frozen-layer arithmetic or any change to trainability semantics.

Add regression cases with a frozen first or last layer: finite loss,
finite trainable-layer derivatives, overflowing frozen weight product
or sum of individually finite frozen derivatives, rollback after an
already completed step, and recovery. Retain the E1 input-adjoint
overflow regression, E3a accumulation/rounding checks, and existing
mixed-activation, Sum/Mean, freeze and checkpoint tests.

Parent 8c89778e631df8e62f49e33275ffa34b8058640a had all 18 available
CI checks successful (including sanitizers); Format not reported.
New E3b CI and E3c local qualification pending. Compare E2 with this
revision and retain cumulative OLD; perform the established fixed-work
and epoch runs, isolated short Pendulum and Cartpole cases, and matched
allocation profiles. No benchmarks in CI. No measured improvement
claimed. Further selective arithmetic requires explicit approval of
the changed failure semantics, so does not block strict-mode E3c.

### E3c local qualification: direct accumulation and selective storage (2026-12-29)

Maintainer archive ann-e3-evidence.tar.gz SHA-256
2d24392e26fa329c5981510886176f668c8cfd7f46702758f1bdc3ba9ddec56e.
Read nine Release manifests and their CSV/stderr outputs, 72 isolated
case CSVs and the native profiling manifest, sample and event histories.
All nine Release campaigns complete with 45 recorded process exit
codes zero; the four profiling processes also completed successfully.
Three repetitions each at OLD d63cb6abcdd4f4f2baac7d80cc2a0e7db66a0425,
E2 92e560049bb92175a3b18ee6f377ced4ccf082e6 and
E3 54140748c435c0c85250be990f59247a9e08d11d. Executable SHA-256:
OLD f42b35e705bb6c0919532c7707e86181cf7c04f19c5b68c7b5ca41eefc2a06e0;
E2 11bcc3ebbb5937817597a7620634fccd124abbaf35451f046094bbd7573a372b;
E3 d631321f0eeb64bd4af905bdebe64cddbec9328acfcc96d8ed5043ff25197280.
All nine manifests match hardware (M2 Ultra arm64, 24 cores, 64 GiB),
Darwin 25.6.0, AppleClang 21 clang-2100.5.3.3, full Xcode toolchain,
CMake 4.4.2, Unix Makefiles, Release -O3 -DNDEBUG, recorded CMake
configuration, normalized ANN compile commands and direct submodule
SHAs/paths. The Testing submodule descriptive ref differs (heads/main
vs short SHA) but the actual pin is identical. 729 fixed-work rows,
81 per repetition, identical case keys. Report medians of paired
ratios, not ratios of separately aggregated median timings.

| Operation | OLD/E2 | E2/E3 | OLD/E3 | Cases improving vs E2 |
|---|---:|---:|---:|---:|
| train_step | 1.44266 | 1.16897 | 1.72044 | 23/23 |
| batch_vjp | 1.01447 | 1.17971 | 1.20325 | 23/23 |
| infer_batch | 1.00841 | 1.00167 | 1.00571 | 15/23 |
| infer_single | 0.99940 | 1.00017 | 0.99986 | 3/6 |
| input_jacobian | 1.00549 | 0.99794 | 1.01666 | 3/6 |

The case count uses the median of three paired ratios per case;
it does not assert improvement in every individual repetition.

Batch 64 training (median times ms, paired ratios):

| Shape | OLD | E2 | E3 | E2/E3 | OLD/E3 |
|---|---:|---:|---:|---:|---:|
| pendulum | 0.306458 | 0.190709 | 0.167167 | 1.14083 | 1.90199 |
| cartpole | 1.124625 | 0.792917 | 0.585083 | 1.34468 | 1.88981 |
| manipulator | 4.228042 | 2.887458 | 2.432958 | 1.18486 | 1.73497 |
| quadrotor | 7.834833 | 5.277625 | 4.521208 | 1.16897 | 1.72044 |
| multidimensional | 32.219583 | 21.610416 | 18.217917 | 1.18622 | 1.76857 |
| stress | 129.166333 | 89.353583 | 74.004667 | 1.20740 | 1.75098 |

All nine validation lines within each epoch/target scenario are
identical at printed precision, including initial/final losses and
completed epochs/steps. This is not a bitwise cross-revision checkpoint
comparison. Median times ms and matched ratios:

| Scenario | OLD | E2 | E3 | E2/E3 | OLD/E3 |
|---|---:|---:|---:|---:|---:|
| pendulum B16, 5 epochs | 24.734209 | 16.787333 | 14.282541 | 1.17949 | 1.75303 |
| cartpole B64, 5 epochs | 91.650458 | 64.625875 | 52.202042 | 1.25303 | 1.76318 |
| quadrotor B64, 5 epochs | 631.763083 | 437.161000 | 376.208875 | 1.16202 | 1.68277 |
| pendulum B64, target .001 | 15.400167 | 10.260333 | 8.911750 | 1.15600 | 1.76023 |

Target reached at 3 epochs and 48 steps, final loss
0.00063896866008017852. Process-wide fixed-work peak RSS medians
75.71875, 69.40625 and 69.75 MiB respectively. E3 is about 0.50%
above E2 and 7.88% below OLD; the transient gradient traffic
reduction need not reduce the process high-water mark by the same
amount. Do not equate cumulative requested bytes with live memory.

Isolated 20-warmup/51-sample repetitions, process medians ns:

| Case | OLD trials | E2 trials | E3 trials | E2/E3 | OLD/E3 |
|---|---|---|---|---:|---:|
| pendulum B1 train_step | 14458,9083,9250 | 7584,7916,7667 | 7125,6959,7083 | 1.0825 | 1.3059 |
| pendulum B1 infer_batch | 2834,1459,1541 | 1500,1541,1500 | 1459,1500,1459 | 1.0281 | 1.0562 |
| pendulum B1 batch_vjp | 6583,3917,3917 | 3500,3584,3375 | 3000,3042,3042 | 1.1667 | 1.2876 |
| cartpole B1 batch_vjp | 20125,13833,13833 | 13708,13584,14042 | 10292,10125,10083 | 1.3416 | 1.3719 |
| cartpole B1 train_step | 45125,33708,34250 | 29000,29167,29375 | 25792,25750,25708 | 1.1327 | 1.3323 |
| cartpole B16 train_step | 334500,296250,291375 | 211583,209375,208417 | 160792,159625,159667 | 1.3117 | 1.8559 |
| cartpole B64 train_step | 1111791,1124959,1106875 | 774209,775792,787292 | 585125,583875,584791 | 1.3287 | 1.9001 |
| cartpole B64 infer_batch | 324042,319083,323375 | 316208,319041,317833 | 319208,319208,317375 | 0.9995 | 1.0151 |

Prior training/VJP anomalies did not recur in the isolated E3
comparison. Cartpole B64 inference essentially unchanged. Isolated
files have no individual executable manifests; attribution uses
filenames and identified campaign builds. Keep controls in E12:
in the full sweep the lowest E2/E3 median ratios include pendulum
B1 input Jacobian 0.9155, cartpole B16 inference 0.9237, pendulum B1
single inference 0.9447 and batch inference 0.9476. These do not
establish a causal regression; nor do aggregate ratios prove
absence of every regression. Repeat those controls during later
inference/kernel qualification.

Native allocation profiling, Quadrotor B64, three trials, zero warmups.
E3 symbolized executable SHA-256
e6b0ce20aac2189e994f7147b20018c6a0b31b18c911d42dec1e532660241c70.
The profile manifest identifies the revision, direct pins, executable,
cache and OS but not full compiler flags. Compare the newly parsed
E3 histories with recorded E2 histories (not a simultaneous rerun).
Count ALLOC lines and requested bytes excluding VM_ALLOC and FREE.

| Operation | E2 ALLOC | E3 ALLOC | E2 requested bytes | E3 requested bytes |
|---|---:|---:|---:|---:|
| infer_batch | 661 | 661 | 1936808 | 1936808 |
| batch_vjp | 862 | 670 | 56886056 | 2812712 |
| train_step | 1291 | 907 | 64009928 | 9913832 |

Exactly 192 fewer VJP allocations and 384 fewer training allocations,
matching E3a/b structural predictions; byte traffic decreases by
54073344 and 54096096 bytes respectively (95.06% and 84.51%).
Inference allocation counts and requested bytes unchanged. No
281632-byte ALLOC line in the E3 VJP or training history has
reverse_trace or differentiate_validated on its stack. Other
281632-byte allocations remain (8 in VJP and 29 in training,
including setup and owning parameter-sized storage); do not claim
all large allocations vanished. Process-wide event counts include
setup and verification. Profiled timing is not Release evidence.

CPU sample contains 506 main-thread observations outside the
subsequent dispatch-queue group, largely in startup, and 3647
observations in the main-thread dispatch-queue group. Within the
latter, mutually exclusive branches of train_batch include 1935
under forward_traced and 1583 under the subsequent differentiation
call (reverse/reduction). Together 3518/3647, about 96.46% of
that group, not of all samples or exact runtime. The finite_fma
forward and reverse loops dominate the computational group; this
supports E4 shared scalar matrix/vector primitives, with E5/E6
optimized kernels and dispatch after that. No instruction-level
cost, SIMD gain or external-runtime comparison inferred from
sampling.

All 18 available CI checks at E3b 5414074 passed, including
sanitizers and Windows; no Format returned. E3 initial gate complete
under the existing strict arithmetic contract; no selective arithmetic
that would weaken overflow detection was introduced. E4 next.
Maintain separate arithmetic rounding/checks and deterministic
accumulation, verify primary literature before introducing new
numerical methods and attribute at implementation sites. Final
full-matrix, small-control and scalability qualification remains
in E12. Evidence-only commit, no engine changes or CI benchmarks.

### E4a shared scalar dense kernel boundary (2026-12-29)

Extract the hot arithmetic from inference.cpp into private header
src/dense_kernels.hpp, namespace Ariadne::NeuralCpu::DenseKernel.
Inline scalar reference primitives use non-owning contiguous spans:
affine_row is an ordered, bias-initialized dot product; reverse_row
is a fused contribution to the transposed matrix-vector product
and rank-one parameter-gradient update, with compile-time write or
accumulate policy. Bias derivatives use the same gradient write
policy. The dense layer drivers retain canonical row-major parameter
storage, activation order, trace/scratch ownership, sample order and
optimizer transactions. Both traced and inference-only forward use
affine_row, all VJP and training reverse use reverse_row. No external
BLAS, public tensor API, allocation, SIMD, reassociation, alternative
reduction order or runtime dispatch is introduced in E4a. Row-level
boundaries allow E5 to optimize independent feature lanes in reverse
while retaining sequential dot accumulation unless a separately
approved numerical contract permits otherwise. E6 owns packing and
cache blocking. Do not equate this scalar row abstraction with a
complete general GEMM implementation or claim an immediate speedup.

Keep each checked FMA, separately rounded/checked gradient product,
and the existing interleaving within a reverse row. Shape and
nonaliasing preconditions are private and satisfied by the validated
network and operation-local spans. No additional unchecked public API.
If arithmetic fails partial internal destinations are discarded.
Reference the original BLAS report by Lawson et al. (1977), NASA
NTRS 19780018835/SAND77-0898, and Level 2 BLAS article by Dongarra
et al. (1988), ACM TOMS 14(1), 1-17, DOI 10.1145/42288.42291.
Bibliographic details checked against NASA and ORNL institutional
records; attribution is attached to the primitives in Doxygen.
These are original ANN-specific checked adaptations, not copied
BLAS implementation code or claims of BLAS-compatible semantics.

Direct C++ tests cover the scalar row boundary with odd feature
widths, bias-initialized cancellation, intermediate overflow,
overwrite versus accumulation, nonfinite separate products and
nonfinite input-adjoint accumulation. Existing full-engine tests
remain the end-to-end semantic checks. Parent 4ea845af379f4cf438630580879b1826469d82eb
had all 18 returned CI checks green, no Format reported. New
implementation CI pending; no local compilation or timing claimed.
E4b next: add isolated reproducible row-kernel benchmarks for
forward and reverse, including short, odd and representative ANN
widths, using the existing Benchmarking runner and correctness
checks outside timing. Establish E4 scalar baseline and compare
E3/E4 end-to-end in local Release before introducing E5 SIMD;
avoid interpreting abstraction overhead as an algorithmic gain.
No performance execution in CI.

### E4b isolated native scalar row benchmark (2026-12-29)

Add benchmark_dense_kernels as a separate Benchmarking Runner target,
using the actual private affine_row and reverse_row primitives, not
duplicating their implementation in the measured workload. Sweep 19
widths (1,2,3,4,7,8,12,16,31,32,63,64,127,128,255,256,511,512,1024),
three operations (affine_row, reverse_write, reverse_accumulate), with
an optional single width, configurable 1..1000000 repeated calls
per round, warmups and 3..51 measured samples. Default 4096 calls,
11 samples. Runner normalizes elapsed nanoseconds by row calls.
All operand and destination vectors are allocated before timing;
reverse destinations reset outside timing. Use bounded dyadic operands
and varying coefficients; exact closed-form checks of forward checksum
and last result, and every reverse destination element after each round.
These checks do not replace the strict edge-case and rounding tests.
Use the existing Benchmarking observation barrier; the timed loop
includes its overhead, coefficient variation and forward checksum.
Do not interpret the shortest-width values as pure instruction costs.
Hot-row data are intentionally reused; not a cold-cache or GEMM benchmark.
Compiler-generated code has not been inspected for dead-store elimination
or vectorization; confirm when evaluating E5 variants. One effective worker.

Extend run_engine_baseline.py with opt-in --dense-kernels, recording and
checking both executable hashes, exact command, compiler configuration
and separate CSV/stderr files in the manifest. Existing engine-only
collection remains unchanged when not selected. Register the target
under benchmarks for normal compilation; no CI measurement or new
runtime dependency. Document commands in README. E4a fa2907c81fb840ae52d0fc03ddbde4d8664f2472
had 18/18 returned checks successful, Format not returned. New
benchmark build and CI pending; no local timing claimed. E4c local
gate: compare E3 implementation 54140748 with E4b in separate
matched Release builds, paired trials and alternating order; establish
the E4 scalar microbenchmark baseline with three independent process
runs. E3 implementation is identical to evidence-only parent 4ea845a
for runtime code. Review fixed-work, epoch convergence, control cases
and any scalar abstraction overhead before E5. Keep E4b microbenchmark
unchanged for subsequent scalar/SIMD comparisons where feasible.

### E4c local scalar baseline and abstraction qualification (2026-12-29)

Maintainer archive ann-e4-evidence.tar.gz SHA-256
a93d7268a7cdc6ffce5318a84be07dbade5ee1baa5fe00039ff3d6c9fd91a097.
Read all six manifests and timing/diagnostic CSV records, including
three dense-kernel sweeps. Six campaigns complete, all 33 recorded
process exit codes zero. Three trials per revision:
E3 54140748c435c0c85250be990f59247a9e08d11d, engine SHA-256
d631321f0eeb64bd4af905bdebe64cddbec9328acfcc96d8ed5043ff25197280;
E4 cc1517a18e6abc17479906ee3e7356792b125d70, engine SHA-256
315f47df4ecfcb7d0301fb03519bed3f2ca7beae9c57c57269bb7b505b2843b1,
dense-kernel executable SHA-256
d3cf28900d6a62a0f1b02786cbddc99b6fa2ba3c5613761830ff9f29fe24af11.
Recorded hardware and compiler identical: M2 Ultra arm64, 24 cores,
64 GiB, Darwin 25.6.0, AppleClang 21 clang-2100.5.3.3, full Xcode
toolchain, CMake 4.4.2, Unix Makefiles, Release -O3 -DNDEBUG.
Identical recorded CMake configuration, direct submodule SHA/path
pairs, and normalized common ANN compile commands (exclude the
new kernel benchmark translation unit). 486 fixed-work rows,
81 per process with identical case keys. Report medians of paired
E3/E4 ratios; values above one favor E4.

| Operation | Median paired E3/E4 | Cases with median above 1 |
|---|---:|---:|
| train_step | 0.998444 | 11/23 |
| batch_vjp | 0.995882 | 11/23 |
| infer_batch | 0.999115 | 11/23 |
| infer_single | 0.996335 | 1/6 |
| input_jacobian | 1.002566 | 4/6 |

Batch 64 training (median times ms, paired ratios):

| Shape | E3 | E4 | E3/E4 |
|---|---:|---:|---:|
| pendulum | 0.164875 | 0.165583 | 1.002604 |
| cartpole | 0.624208 | 0.622834 | 1.004348 |
| manipulator | 2.440542 | 2.424084 | 1.005241 |
| quadrotor | 4.524209 | 4.552542 | 1.003258 |
| multidimensional | 18.250417 | 18.290792 | 0.994786 |
| stress | 73.611125 | 74.577458 | 0.987043 |

No evidence of systematic engine abstraction overhead in aggregate.
Do not equate this with proof that every case is unchanged. The
first E4 trial has substantially slower small workloads (Pendulum
B64 train_step paired ratios 0.5001, 1.0403, 1.0026); Cartpole B1
VJP median ratio 0.9033, B16 VJP 0.9178, B16 training 0.9286,
B16 inference 0.9533. Cause not established; retain these controls
with prior short inference/Jacobian cases in E5/E12 and repeat
isolated if needed. No arbitrary threshold or deletion of outliers.

| Scenario | E3 median ms | E4 median ms | E3/E4 |
|---|---:|---:|---:|
| pendulum B16, 5 epochs | 14.233208 | 14.308791 | 0.994718 |
| cartpole B64, 5 epochs | 49.376292 | 49.769125 | 0.992107 |
| quadrotor B64, 5 epochs | 375.769125 | 374.580125 | 1.003174 |
| pendulum B64, target .001 | 8.807875 | 8.848292 | 0.995432 |

All six validation lines per scenario identical at printed precision.
Target reached at 3 epochs/48 steps, final loss
0.00063896866008017852. No cross-revision bitwise checkpoint claim.
Fixed-work peak RSS medians 71.890625 and 75.4375 MiB respectively;
about +4.93%, process-wide measure, not isolated kernel storage.
No new allocation profiling, since E4 does not redesign ownership.

Scalar hot-row baseline: 171 rows, 19 widths x 3 operations x 3
process launches, each with 4096 calls per round, 3 warmups,
11 measured samples and one worker. Median of the three process
medians, in ns per row call (not per element):

| Width | affine_row | reverse_write | reverse_accumulate |
|---:|---:|---:|---:|
| 1 | 3.581 | 3.601 | 3.571 |
| 2 | 3.683 | 4.069 | 4.171 |
| 3 | 3.571 | 4.323 | 4.354 |
| 4 | 3.581 | 4.486 | 4.445 |
| 7 | 3.652 | 5.483 | 6.999 |
| 8 | 4.211 | 5.788 | 7.538 |
| 12 | 5.890 | 8.331 | 11.271 |
| 16 | 8.118 | 10.905 | 14.771 |
| 31 | 18.229 | 20.559 | 27.415 |
| 32 | 18.911 | 21.189 | 28.270 |
| 63 | 44.871 | 41.087 | 54.799 |
| 64 | 45.807 | 46.214 | 64.433 |
| 127 | 116.241 | 90.251 | 117.696 |
| 128 | 113.973 | 89.264 | 116.516 |
| 255 | 261.953 | 171.967 | 227.783 |
| 256 | 263.173 | 173.401 | 229.421 |
| 511 | 559.316 | 337.321 | 443.441 |
| 512 | 556.631 | 337.809 | 444.489 |
| 1024 | 1139.415 | 674.062 | 890.910 |

Within-process relative MAD median 0.2245% (max 10.2762%), but
between-process (max/min-1) median 36.6772%, maximum 359.8889%.
Example width 8 affine medians 14.25, 4.21, 3.98 ns; width 128
reverse_write 89.25, 89.26, 89.26 ns. Short-row first-launch
instability is not captured by within-process MAD. Do not select
the fastest launch as the baseline or attribute it to a particular
core, clock or temperature without further evidence. E5 must run
fresh scalar/optimized paired trials, add targeted isolated short
widths, control warmup/launch order and report between-launch
dispersion. The scalar table is an initial reference, not a
guaranteed performance floor. Inspect generated code in E5 to
check contraction, optimization barriers and vectorization; no
such inspection supplied in E4. Do not claim instruction costs
or general matrix throughput from this hot-row benchmark.

All 18 available CI checks at cc1517a passed, Format not returned.
E4 initial gate complete; proceed to E5, preserving scalar fallback,
strict checked arithmetic, separate rounding of gradient products,
per-parameter sample order and per-adjoint output order. Begin
with independent reverse feature lanes; do not reassociate forward
dot products. Retain the checked scalar oracle and qualify odd
widths, exceptional operands and tail handling. No additional
local measurement required before implementing E5, but matched
remeasurement is required before qualifying E5. Evidence-only
commit; no engine change, no CI performance execution.

### E5a portable reverse microkernel and explicit scalar oracle (2026-12-29)

Operational sequence: E5a portable microkernel and scalar reference;
E5b ARM NEON reverse; E5c x86 reverse SIMD with safe ISA selection;
E5d forward parallelism across independent output/sample accumulators;
E5e dispatch and matched qualification. E6 owns packing and cache blocking.
No external CPU backend, fast-math or reassociation. Do not equate
source-level tiling with a measured speedup or generated SIMD.

Rename the unchanged scalar reverse row internally to reverse_row_scalar
and retain it as the reference and tail. Add a portable four-feature
candidate that groups independent lanes by arithmetic phase: separately
rounded gradient products and their finite checks, optional original
FMA(1, product, accumulator) and finite checks, then adjoint FMAs and
finite checks. Fixed-size local arrays, no heap allocation, no horizontal
reduction, no alignment assumption, no new numerical formula. The same
per-parameter sample order and per-adjoint output order are retained.
The compiler may or may not vectorize the phases. A tile may detect a
different first overflow than the scalar feature-by-feature traversal,
but every nonfinite intermediate still causes overflow_error, and no
partial result escapes the operation. Existing BLAS/backpropagation
references apply at the microkernel implementation site; grouping is
an original ANN adaptation of those independent operations, not copied
library code. Forward affine dot order is unchanged.

Keep reverse_row (the engine entry point) on the scalar reference
for this increment, pending candidate qualification; do not force
a potentially slower portable path onto all architectures. The
new candidate is directly executable in tests and in the hot-row
benchmark. Add --reverse-kernel selected/scalar/portable, with
compile-time selection in the timed loop and the choice recorded
on stderr. Retain the E4 CSV schema, operands, verification,
iteration normalization and forward workload. The default engine
collector continues to measure the selected implementation.
Future E5 candidates should use this same benchmark interface.

Add bitwise scalar/candidate comparison for both write modes,
multiple successive deltas, signed zero, subnormal and widely
varying finite magnitudes, offset spans, empty/short/exact/odd widths
and sentinels. Check gradient product overflow (including when
a fused reduction could hide it), gradient sum overflow, and
adjoint overflow in each lane and the scalar tail. Existing full
engine tests continue to exercise the scalar production path.
Inspect generated instructions in later ISA qualification before
asserting vectorization, and repeat scalar/candidate measurements
with matched compiler settings, alternating launches and isolated
short cases. No timing run in CI and no local performance claim.

Parent 35ca24c850c8588fa7506e560efb1a57bac1bfad had all 18 returned
CI checks successful; Format not returned. New E5a CI pending.
E5b next: explicit ARM64 NEON candidate for independent reverse
lanes, with strict finite checks and scalar remainder, verified
architecture/toolchain support and bitwise/error comparison to
the scalar oracle. Local qualification remains planned after
the ISA candidates and forward work; no change to default engine
selection in E5a.

### E5b explicit AArch64 NEON reverse candidate (2026-12-29)

Implement reverse_row_neon at the existing private DenseKernel boundary
with float64x2_t vectors (128-bit, two independent binary64 features).
Use vmulq_f64 for the separately rounded parameter derivative and
vfmaq_f64 for the optional original gradient reduction and adjoint
FMA. Check each vector phase for finiteness via ordered absolute
comparison against DBL_MAX and minimum of the integer mask. No
floating-point horizontal reduction, reassociation, change of rounding
order within a lane, skipped overflow check, allocation or packing.
Handle an odd final feature with reverse_row_scalar; no extra alignment
precondition. An error in either lane fails the operation; independent
lane ordering may change the first diagnostic, not success/failure.
Production reverse_row still selects the scalar reference.

Check the intrinsic signatures and A64 instruction mappings (FMUL,
FMLA, FACGE, UMINV) against the Arm Neon Intrinsics Reference, revision
ad4d77f, and availability macros against Arm C Language Extensions
(https://arm-software.github.io/acle/main/acle.html). Cite the
vendor reference in the implementation and references.bib in addition
to the existing BLAS and reverse AD literature. Use the ACLE
arm_neon.h path only when __aarch64__ and __ARM_NEON are defined,
excluding _MSC_VER. Microsoft documents a different arm64_neon.h
header (https://learn.microsoft.com/en-us/cpp/intrinsics/arm64-intrinsics);
do not assume its exact intrinsic compatibility. Windows ARM64 keeps
the scalar/portable candidates and native engine, with explicit NEON
support deferred until validated on that toolchain. This is a
candidate availability limitation, not an external backend or loss
of functional platform support. Explicit unavailable NEON calls
and benchmark selections throw invalid_argument, not silent fallback.

Reuse one set of bitwise and overflow checks for portable and NEON
candidates, covering empty/odd widths, offset spans, signed zeros,
subnormals, finite extremes, repeated accumulations and all lanes
including the tail. Add a direct case requiring a separately rounded
gradient product and a fused adjoint with residual -2^-54; checks
also apply to the portable candidate. On unavailable builds exercise
explicit rejection. Benchmark --reverse-kernel neon chooses the
candidate outside the timed loop, retaining the workload, CSV and
stderr identification of the existing benchmark. No performance
execution in CI; generated assembly and measured benefit remain
unverified. E5c x86 candidate next, then E5d forward independent
accumulators and E5e comparative selection and qualification.
E5a has all 18 available CI checks successful at the inspected
parent; Format not returned. E5b implementation CI pending.

### E5c explicit x86-64 AVX+FMA reverse candidate (2026-12-29)

Add reverse_row_avx_fma at the existing private DenseKernel boundary.
Four independent binary64 features per 256-bit vector, using AVX
loads/stores and multiplication plus FMA packed double intrinsics.
AVX2 integer operations are not needed. Check products separately
before optional FMA(1, product, prior gradient), and check reduced
gradient and input-adjoint FMA. Strip the sign bit and use an ordered
comparison against DBL_MAX and movemask to reject infinities/NaNs;
only the mask is reduced, never floating-point lanes. Scalar tail
handles arbitrary widths. Retain all arithmetic checks and lane-local
rounding, per-parameter sample order, per-adjoint output order and
transactional results. No external CPU library or fast-math.

Use GCC/Clang x86-64 function-specific target("avx,fma") attributes
and a non-inlined target-specific implementation, called from a
baseline-ISA wrapper after both __builtin_cpu_supports checks.
Modern GCC and Clang x86 feature detection gate AVX on OS support
for XMM/YMM state (GCC PR85100 fix and LLVM compiler-rt x86 CPU
model). No global -mavx, -mfma or -march=native build requirement.
Do not call the Detail implementation without the availability guard.
Verify actual baseline and target machine code in E5e. MSVC x64
continues to use scalar/portable paths; explicit candidate not yet
available there, rather than assuming a global /arch option is safe.
Plan a separately compiled MSVC ISA variant and ARM64 MSVC intrinsic
support if platform qualification warrants them, before claiming SIMD
parity across toolchains. Functional native support remains unchanged.

Verified the packed FMA and ordered compare specifications in the
Intel Intrinsics Guide (AVX/FMA), plus compiler target and CPU support
documentation (https://gcc.gnu.org/onlinedocs/gcc/x86-Function-Attributes.html,
https://gcc.gnu.org/onlinedocs/gcc/x86-Built-in-Functions.html,
https://clang.llvm.org/docs/AttributeReference.html). Attribute at the
implementation site via IntelIntrinsicsGuide and existing BLAS and
reverse AD references. No new numerical method claimed.

Reuse the shared bitwise equivalence and overflow suite, including
the separately rounded product versus true fused adjoint case,
unaligned/odd/short spans, subnormals, signed zeros and failures
in every lane and scalar remainder. On a build or host lacking
AVX+FMA check explicit rejection rather than pretending the optimized
candidate was executed. Add benchmark --reverse-kernel avx-fma;
the same row workload, exact checks and CSV schema are retained.
The timed call includes the per-row availability guard and
out-of-line target call; account for this overhead, especially
at small widths. E5e should move production selection to an
appropriate algorithmic boundary, not choose inside each feature
loop. The default engine remains scalar pending qualification.

Parent 8fc9d541a8a01f95af0da9be2d1bfefc6410e10f: 16 returned
checks successful, Windows ARM64 Debug and Release in progress,
no failures known or Format reported. New E5c CI not yet verified.
E5d next: independent forward output/sample accumulators, without
reassociation of a single dot product. E5e matched local candidate
comparisons, generated-code inspection, dispatch and end-to-end
qualification remain pending. ARM local measurements cannot
qualify x86 performance; obtain x86 local evidence separately
before enabling that optimized production selection. CI only
functional tests/compilation; no performance execution.

### E5d independent forward output accumulators (2026-12-29)

Introduce private affine_rows_scalar as a multi-output reference using
the unchanged bias-initialized affine_row. Add three candidates:
portable four-output interleaving, AArch64 NEON two independent
binary64 outputs and x86 AVX+FMA four independent outputs, with scalar
remainders. All use the existing canonical row-major weights and
span contracts. For each output accumulator, visit features in
increasing order and perform exactly the scalar sequence of checked
FMAs, including intermediate overflow detection. Group independent
outputs, not partial sums of one dot product; no reassociation,
horizontal FP reduction, fast-math, packing or allocation. The
first failing diagnostic can differ between independent outputs.
Each operation's result is still local until success. The
production forward_layer and reverse_row remain unchanged at this
increment, pending comparative qualification.

The portable variant exposes independent arithmetic to the compiler
without requiring SIMD. Explicit SIMD variants assemble coefficients
from different existing weight rows at each feature using NEON
lane insertion/broadcast or AVX set_pd/broadcast. This lane assembly
may be expensive relative to scalar instruction-level parallelism;
do not infer speedup from lane count. E6 owns packing and cache
blocking. Use the existing NEON compile guard and AVX/FMA runtime
guard, target attribute and baseline wrapper; explicit unavailable
requests fail. Existing MSVC limitations apply. Attribute the
matrix-vector operation and ISA intrinsics at the implementation
sites to the existing Level 2 BLAS, Arm ACLE and Intel references.
The operation is an ANN-specific checked adaptation; no new
numerical formula or copied implementation.

Shared C++ checks compare each available candidate bitwise against
the scalar grouped reference over zero, small, odd and larger
feature/output widths, offset spans and sentinels, signed zero,
subnormal and mixed-magnitude inputs. Independent cases require
bias-first ordered accumulation and true FMA residual -2^-54.
Intermediate overflow must be rejected in each output including
scalar remainders, even if later terms could cancel. Check rejection
on unavailable ISA builds. Full engine tests still use scalar.

Add --forward-group scalar/portable/neon/avx-fma to the existing
hot-row benchmark. With that option measure only affine_group4:
four output rows with varying input coefficient and exact dyadic
checksums/last results for all rows, preparation outside timing.
Normalize by individual output rows (4 * requested group iterations);
CSV iterations reports that same row count; identify mode on stderr.
Compare candidates to grouped scalar under the same workload, not
to E4's single-row cost. No change to existing default/explicit
reverse workloads, no timing execution in CI. The AVX grouped
measurement includes the guarded out-of-line call. No assembly
inspection or measured acceleration yet.

Parent 4c3290a2365f0d8c66a355d7684dd53c1b00bc06: 16 returned checks
successful, Ubuntu x86 Clang Debug and Windows ARM Release in
progress, no known failures or Format reported. New E5d CI pending.
E5e should first measure candidate microkernels with fresh paired
scalar controls on the maintainer's M2 Ultra, including grouped
forward and reverse, short-width variability and generated-code
inspection; then choose production paths based on the evidence
and qualify end-to-end. x86 measurements and MSVC SIMD parity
remain separate open work; no blanket selection on unmeasured
targets. Keep scalar reference and portable functional fallback.

### E5e1 matched local candidate collection (2026-12-29)

Add benchmarks/run_dense_kernel_comparison.py, using Python standard
library and the baseline collector capture/digest helpers. No engine
arithmetic or production dispatch change. Require a clean Release
single-config checkout/build with compile_commands.json and actual
benchmark executable. Explicit --isa neon/avx-fma/none selects the
candidate set. Scalar and portable always included; an unavailable
explicit candidate aborts in preflight, never silently falls back.
Preflight rows are marked and excluded from the measurement campaign.

Six independent rounds, all six launch-order permutations for three
candidates (each occupies each position twice), or three repetitions
of both orders for two candidates. Per round run the original
19-width reverse/single-row sweep and grouped-forward sweep (8192
iterations, five warmups, 11 samples). Also isolate widths
1,3,8,16,31,64 with 20 warmups, 21 samples, 131072 iterations for
widths <=16 and 32768 otherwise. Alternate mode order and rotate
isolated width order. For three candidates there are 252 measured
process launches plus six preflight launches, 1800 measured CSV rows
(19+6 widths times 4 reported operations times 3 candidates times
6 rounds). Grouped forward uses its own scalar control and reports
four times the group iterations in row-normalized CSV. Reverse
sweeps retain affine_row as a control, not a reverse candidate gain.
Preserve separate raw CSV and stderr, validate implementation markers,
case coverage, settings and finite timing statistics. Do not select
the fastest launch or discard slow launches. Compare paired ratios
within host, mode, width, operation and round; report between-process
dispersion as well as within-process MAD.

Record exact checkout, pins, executable/collector/cache/compile
command hashes, compiler version, relevant CMake settings, hardware,
exact commands and timestamps. Disassemble the actual measured
executable with llvm-objdump or objdump -d -C before the full sweep;
record tool, return code and disassembly hash. Inspect candidate
instructions, finite checks, separate product rounding and baseline
ISA guard in E5e2; no claim of inspected assembly yet. Recheck
identity at campaign end. A failed campaign retains partial evidence
and is marked incomplete. No CI performance execution.

Maintainer confirms access to an x86 workstation as well as M2 Ultra.
Collect the same campaign independently on ARM64 macOS (--isa neon)
and an x86-64 Linux/macOS GCC/Clang workstation supporting AVX+FMA
(--isa avx-fma). Same revision, separate archives and host-local
scalar controls; absolute cross-machine timings do not establish ISA
speedup. No global ISA compiler flags. Collector currently supports
macOS/Linux and single-configuration builds; MSVC SIMD candidates
remain unavailable. If workstation is Windows-only, use a supported
Linux environment or explicitly qualify a separate native Windows
collector and MSVC path; do not present WSL timings as native MSVC
qualification. Record host/compiler identity and retain architecture-
specific evidence independently. E5e2 chooses candidate and shape
thresholds from measured evidence, E5e3 integrates and qualifies
engine end-to-end before E6; no automatic enablement yet.

Parent 9140fb3751e41a2f6abf5443f6d3b02c1314ee0c has all 18 returned
CI checks successful at review, Format not returned. New commit
adds collector/docs only. Collector has not been executed on the
target machines. Performance measurements belong to the maintainer.

### E5e2 matched ARM64 and x86-64 candidate evidence (2026-12-29)

Maintainer archives and independently recomputed SHA-256:
ann-e5-arm64.tar.gz
68b99527839559f9ad0aec9845fea62ec2a4f58fc9966487085467f9c054bc94;
ann-e5-x86.tar.gz
ada0f056ec5ddc9bec784dae7607283dce95df35dc46b439a627792d44390690.
Both manifests identify checkout 681c0ef5fd499a5466b773e538ea73444ef27028
and collector 4bce0a564fb57ab78547e1e9042523df5de8f8b7f911496e1ff95ccbe8814b17
(SHA-256). Direct dependency SHA/path pairs match. ARM: Apple M2 Ultra,
24 cores, 64 GiB, Darwin 25.6.0, AppleClang 21 clang-2100.5.3.3,
CMake 4.4.2, Ninja; executable SHA-256
ba95391eb6fd2856103c5d1819dcd214089a976af2cda8e6014b6ba1010cd913.
x86: Intel Xeon W-2155, 10 cores/20 threads, Linux 7.0.0-43-generic,
Ubuntu GCC 13.3.0, CMake 3.28.3, Unix Makefiles, AVX and FMA in
reported CPU flags; executable SHA-256
fb0337ac2e4d70cc489dfc5293723b2c48ab3f6794f684d85ff096a50d4eae24.
Executable identities are manifest claims, not hashes recomputed from
binaries (not supplied). Both campaigns complete, each 258 successful
processes (252 measurements and six preflight); independently checked
CSV case sets, settings, finite timing statistics, one worker, row
counts and stderr candidate markers. 1800 measured rows and 12
preflight rows per host. Exclude preflight; pair within host, mode,
width, operation and round. Use medians of scalar/candidate ratios,
not ratios of separately aggregated medians.

| Host and workload | Portable speedup | ISA speedup | ISA widths with median >1 (all six pairs >1) |
|---|---:|---:|---:|
| ARM grouped forward sweep | 1.312 | 1.654 | 19/19 (19/19) |
| ARM reverse write sweep | 1.319 | 2.003 | 18/19 (18/19) |
| ARM reverse accumulate sweep | 1.081 | 2.013 | 18/19 (18/19) |
| x86 grouped forward sweep | 1.252 | 5.429 | 19/19 (19/19) |
| x86 reverse write sweep | 1.475 | 5.563 | 18/19 (18/19) |
| x86 reverse accumulate sweep | 0.854 | 4.064 | 18/19 (17/19) |

Isolated widths pooled native ISA speedups: ARM forward 1.501,
write 1.763, accumulate 1.812; x86 4.991, 3.809, 3.341.
All six isolated forward widths improve in all pairs on both hosts;
all five isolated reverse widths other than 1 improve in every pair.
Single-row affine control pooled medians approximately 1. No engine
speedup inferred directly from these hot-row microbenchmarks.

Per-width sweep median paired ratios, P=portable, N=native ISA,
relative to scalar on the same host:

| Width | ARM forward P/N | ARM write P/N | ARM accum P/N | x86 forward P/N | x86 write P/N | x86 accum P/N |
|---:|---|---|---|---|---|---|
| 1 | 1.00/1.26 | 1.00/1.00 | 1.00/1.00 | 1.65/1.90 | 0.83/0.81 | 0.99/0.85 |
| 2 | 1.02/1.32 | 1.02/1.09 | 1.00/1.12 | 1.57/2.60 | 0.94/1.03 | 0.91/1.02 |
| 3 | 1.02/1.68 | 1.01/1.12 | 0.99/1.20 | 1.48/2.93 | 1.08/1.22 | 0.91/1.17 |
| 4 | 0.86/1.64 | 1.16/1.09 | 0.99/1.19 | 1.39/3.16 | 1.10/1.92 | 0.86/2.07 |
| 7 | 0.74/1.49 | 1.17/1.49 | 1.00/1.53 | 1.31/3.77 | 1.22/2.07 | 0.82/1.93 |
| 8 | 0.76/1.47 | 1.28/1.63 | 1.03/1.73 | 1.33/3.94 | 1.29/2.87 | 0.87/2.74 |
| 12 | 0.89/1.46 | 1.30/1.70 | 1.03/1.86 | 1.16/4.13 | 1.44/3.80 | 0.96/3.57 |
| 16 | 0.97/1.43 | 1.32/1.93 | 1.06/1.93 | 1.22/4.59 | 1.40/4.29 | 0.94/3.86 |
| 31 | 1.30/1.53 | 1.31/1.92 | 1.12/1.98 | 1.31/5.76 | 1.48/5.07 | 0.85/3.97 |
| 32 | 1.27/1.53 | 1.33/2.03 | 1.08/2.01 | 1.31/5.41 | 1.50/5.55 | 0.85/4.64 |
| 63 | 1.88/1.66 | 1.34/2.04 | 1.09/2.01 | 1.27/6.79 | 1.45/5.85 | 0.85/5.16 |
| 64 | 1.76/1.74 | 1.48/2.28 | 1.16/2.20 | 1.27/7.17 | 1.45/6.54 | 0.85/5.35 |
| 127 | 2.29/1.79 | 1.42/2.21 | 1.13/2.14 | 1.25/7.16 | 1.48/6.74 | 0.86/5.96 |
| 128 | 2.18/1.76 | 1.42/2.25 | 1.13/2.16 | 1.25/7.17 | 1.49/7.10 | 0.85/5.66 |
| 255 | 2.79/1.85 | 1.35/2.04 | 1.09/2.04 | 1.24/7.38 | 1.59/7.69 | 0.85/6.44 |
| 256 | 2.65/1.86 | 1.36/2.05 | 1.09/2.08 | 1.24/7.01 | 1.50/6.78 | 0.85/5.02 |
| 511 | 3.05/1.89 | 1.36/2.11 | 1.10/2.09 | 1.24/7.11 | 1.63/7.96 | 0.86/6.50 |
| 512 | 2.84/1.89 | 1.37/2.13 | 1.10/2.10 | 1.24/7.12 | 1.57/5.93 | 0.83/4.04 |
| 1024 | 2.96/1.90 | 1.35/2.16 | 1.10/2.09 | 1.23/6.75 | 1.57/6.17 | 0.83/4.11 |

Median within-process relative MAD / median between-launch max/min-1:
ARM sweep 0.170%/3.049%, isolated 0.060%/2.847%; x86 sweep
0.031%/1.623%, isolated 0.044%/1.676%. Much lower typical
between-launch spread than E4, not a proof of absence of noise.
Retain all launches including the unusually slow x86 width-512
reverse trial; no causal explanation or outlier deletion.

Independently checked disassembly SHA-256 values:
ARM 11559cf26bd1ff6c6d7eb201f8c96a9ff59e4652792f3809b960d30cccd2c166;
x86 ffdb547d4e5ba53409fe137b3b0078e2a5a8560d139e6d413fc3b689abbfe836.
Representative hot-loop inspection, not exhaustive whole-binary audit:
ARM forward at 0x100006c60–0x100006c84 uses lane assembly,
fmla.2d, facge.2d/uminv.4s and failure branch. Reverse at
0x1000042b0–0x1000042dc uses separate fmul.2d/check and adjoint
fmla.2d/check. x86 forward at 0x13db0–0x13df5 uses lane assembly,
vbroadcastsd, vfmadd231pd, ordered compare/movemask and branch.
x86 accumulated reverse at 0x179a0–0x17a11 has separate vmulpd
and checked mask/branch, then two vfmadd213pd each followed by
finite mask/branch. Baseline caller 0xc057–0xc06c checks feature
bits before target-specific forward call. Important confounder:
x86 reference contains fma@plt calls (e.g. 0x955d), while AVX/FMA
target code can use hardware FMA even for scalar tails. Do not
attribute the 5–7x ratios solely to SIMD width. A separately
guarded scalar hardware-FMA control is needed to distinguish this
effect from vectorization, with no global -mfma requirement.

Provisional E5e3 selection, not universal hardware thresholds:
ACLE ARM reverse NEON for width >=2, scalar width 1; grouped
forward NEON for >=2 outputs, portable four-output groups at
input width >=127 with NEON/scalar remainder (64 crossover too
close to fit a threshold from one machine). x86 GCC/Clang reverse
AVX+FMA for width >=4; grouped forward AVX+FMA for >=4 outputs.
Investigate guarded scalar hardware FMA for short/tail/single
outputs before extending selection. Portable reverse accumulation
loses on every x86 sweep width; keep it nondefault. Scalar fallback
for unavailable ISA and MSVC. Actual output counts and activation/
trace/scratch costs require end-to-end testing on both machines.
Select at an operation/layer boundary where feasible, not each
feature. Keep strict rounding, finite checks, deterministic
accumulation and rollback. Preserve explicit scalar control and
inspect actual engine assembly. E6 gated by E5e3; MSVC ISA parity
open. No full candidate sweep repeat needed before integration.

All 18 returned CI checks at 681c0ef passed; Format not returned.
This evidence-only commit recovers the interrupted prior publication.
No engine change or CI performance measurement; E5 is not qualified
until matched end-to-end evidence is reviewed.

### E5e3a x86 scalar hardware-FMA control (2026-12-29)

Based on the E5e2 disassembly evidence, add explicit scalar-fma
forward and reverse candidates at the private DenseKernel boundary.
Use scalar _mm_fmadd_sd (low binary64 lane) in the checked
finite_fma_hardware helper, within GCC/Clang x86-64 target("avx,fma")
functions. The existing AVX/FMA CPU/OS availability guard protects
both candidates; target functions are out of line, with the scalar
FMA helper inlined only within the target code. No global ISA flags,
no external CPU backend, no fast-math. All other builds retain
the existing scalar reference, and explicit unavailable requests
are rejected. MSVC parity remains open.

The new functions implement the same ordered affine and reverse
row formulas as the scalar reference, with identical per-feature
checks, separate rounded gradient product, optional original
FMA(1, derivative, accumulator), and checked adjoint FMA. No new
numerical method, horizontal sum or reassociation. Document the
scalar intrinsic at its implementation site with existing Intel,
BLAS and reverse AD references. Source requests scalar arithmetic;
actual machine code and possible compiler transformations must
still be inspected. Production kernels unchanged in this commit.

Reuse the shared bitwise equivalence and failure suites, including
signed zero, subnormals, separate product rounding, genuine fused
residual, intermediate overflow, arbitrary widths and unavailable
ISA rejection. Extend the existing benchmark modes with scalar-fma
and add optional --forward-outputs 1..4, default 4, for output
tails and single-output layers. Keep per-output normalization and
the existing default affine_group4 and reverse CSV schema. Compare
equal workloads: baseline scalar vs scalar-fma vs avx-fma. Reverse
mode keeps its independent affine_row scalar control. The guarded
target calls include dispatch/call overhead; source code alone
does not establish the performance attribution.

E5e3b: integrate provisional ARM and x86 paths at operation/layer
boundaries with an explicit scalar reference control, keep all
arithmetic semantics and qualify the actual selected paths.
E5e3c: targeted scalar-FMA control comparison on x86 (including
1..4 output counts and short/odd feature widths), generated-code
inspection, and matched end-to-end comparisons on both hosts.
Do not enable additional scalar-FMA shape thresholds on the basis
of source code alone. No need to rerun the previous full candidate
sweeps. No measurements in CI. Parent 7c3a00e had 14 successful
and four pending Windows checks at inspection, no known failures,
Format not returned. New CI pending; no local performance or
compiled instruction claim.

### E5e3b provisional native forward/reverse dispatch (2026-12-29)

Integrate only the candidates supported by the matched E5e2 host
evidence. In forward_layer, form the layer's contiguous canonical
row-major weight span and bias span once; call affine_rows_native
once per layer, then apply activation in output order. For traced
forward, affine values are written into the dedicated preactivation
slice; inference-only forward writes into next and activates in
place. The common path therefore retains trace, activation and
scratch ownership and does not create a second forward algorithm.

ARM64 ACLE: for at least two outputs use NEON; when input width >=127
and output count >=4, use portable four-output groups, then NEON
for a two-output remainder and scalar for a one-output remainder.
The width threshold is provisional to the measured M2 Ultra; do not
fit a more granular crossover from one ARM host. Other ARM shapes
use NEON pairs and scalar tails. x86-64 GCC/Clang: for at least four
outputs use the guarded AVX+FMA target implementation; smaller
output counts retain scalar until scalar-FMA controls are measured.
Other x86 shapes and unsupported compilers/toolchains remain scalar.
No production selection of the scalar-FMA control in this increment.

For reverse, select a function pointer once before each layer's
output loop: ARM64 NEON for input width >=2; GCC/Clang x86-64
AVX+FMA for width >=4 after CPU+OS feature detection; scalar
otherwise. The x86 selector returns the target-specific implementation
only after the guard, so feature detection is not repeated per output.
No dispatch within a feature loop. No persistent CPU-state cache.
The explicit benchmark candidates and scalar oracle remain available.

Preserve each output's increasing-feature FMA order, each parameter's
sample reduction order, separately rounded/checked gradient products,
all intermediate finite checks, activation ordering and transactional
training behavior. No fast-math, reassociation, external BLAS or
CPU runtime. On non-ACLE ARM/MSVC and non-GCC/Clang x86, retain scalar
functional fallback. The selection is provisional to M2 Ultra and
Xeon W-2155 evidence, not universal architecture thresholds.

Add a full-dispatch test that compares affine_rows_native and the
selected reverse function pointer bitwise with scalar over odd,
short and wide rows, output counts including tails, offset spans,
signed zero, subnormal and repeated accumulation. Existing engine
derivative, training, checkpoint, failure and convergence tests run
through the actual selected paths on supported CI architectures.
The selector is per layer and the forward selector per layer; no
selection on every neuron or feature. The scalar-FMA control remains
benchmark/test-only until E5e3c.

Parent d37c7b2174744b080cc55981fa6cf991ceb305a6 had 17 successful
checks and one macOS ARM Release check in progress at review, no
failures known, Format not returned. New dispatch CI pending. E5e3c
must compare old E3 scalar engine with this revision on both local
hosts using matched Release builds, fixed-work and epoch workloads,
short/single-output and Jacobian controls; separately measure x86
scalar-fma vs scalar vs AVX+FMA for output counts 1..4 and odd
widths, inspect engine machine code and adjust only evidence-backed
thresholds. No benchmarks in CI and no speedup claimed yet.

### E5e3c targeted scalar-FMA and end-to-end qualification harness (2026-12-29)

All 18 checks at d822fbad7d485e58490265d002bd9428d606201c are
green, including Windows 2025 x86 MSVC Debug/Release and Windows 11
ARM MSVC Debug/Release. The C4100 width warning was fixed with an
explicit void cast in the scalar fallback selector. No Format check
was returned. This restores the full functional platform baseline;
the previous four Windows failures had the same unused-parameter
cause, not an ISA or numerical failure.

Add run_x86_fma_control.py as a local-only, standard-library
collector. Require clean Release x86-64 Linux/macOS GCC/Clang,
AVX+FMA runtime support, compile_commands and actual benchmark
executable. Compare scalar, scalar-fma and avx-fma in six balanced
permutations. Seven widths (1,3,8,16,31,64,127), four forward output
counts (1..4), and reverse write/accumulate; 11 samples and five
warmups by default, 8192 iterations at widths <=16 and 4096 otherwise.
The campaign has 6*(7*4*3 + 7*3)=630 measured processes, plus nine
preflight processes (each candidate reverse and forward at output
counts one/four). All exact commands, settings, per-process return
codes, stdout/stderr, CSV coverage, finite timing statistics, checkout,
dependency pins, compiler, CMake config, hardware, executable and
collector hashes are retained. The disassembly is generated from the
exact measured executable before timing and hashed. Do not remove slow
launches; compare paired scalar/FMA/AVX ratios per operation, width,
output count and round. Preflight timings are excluded. This isolates
the contribution of hardware scalar FMA and exposes the AVX tail cost
for single/two/three-output layers. It does not by itself qualify the
engine dispatch or a different compiler/CPU.

E5e3c engine comparison uses E3 code 54140748c435c0c85250be990f59247a9e08d11d
as the pre-dispatch scalar reference and E5 revision
a436be4ec2d6d69f0f28387d3ed666a32cc36884 (same engine code as parent
d822fbad7d485e58490265d002bd9428d606201c, plus the collector). Build separate clean
Release worktrees with matching CMake configuration, compiler and
host; run existing run_engine_baseline.py fixed-work plus epoch/
time-to-target scenarios in three alternating paired trials. Both
M2 Ultra and x86 workstation are required; do not compare absolute
times across machines. Include short/single-output networks,
batch VJP, input Jacobian, training and convergence, and inspect
the actual engine executable disassembly. On x86, scalar-fma remains
an experimental benchmark control; do not enable it in production
until its paired small-layer results justify a shape policy.
If the scalar-FMA control changes the choice, revise dispatch in a
separate implementation increment before final qualification.
The earlier E5e2 microkernel sweeps are sufficient and need not be
repeated. Keep E6 gated on successful E5 end-to-end qualification.
No performance execution in CI.

The current main fix d822fba has all 18 available CI checks green.
This commit adds only the local collector and documentation; no
engine code changes and no performance claims. Format remains
unreported.

### E5e3c x86 scalar-FMA control results (2026-12-30)

Maintainer archive ann-e5-x86-fma-control.tar.gz SHA-256
008f8db420416abde7d106e8e50b9e3a5f4e150445c2b44d0e836680fa095ad9.
Manifest checkout fee9193dc85834bffc29d76e160cd543df508999;
CMake compiler ID GNU, compiler /usr/bin/c++, Ubuntu GCC 13.3.0-6ubuntu2~24.04.2,
CMake 3.28.3, Release -O3 -DNDEBUG, Unix Makefiles, no global CXX or
linker ISA flags. Host Intel Xeon W-2155, 10 cores/20 threads, Linux
7.0.0-43-generic; CPU flags include AVX and FMA. The executable,
collector, CMake cache, compile_commands and disassembly hashes are
recorded in manifest. Disassembly tool GNU objdump 2.42. Manifest
campaign_complete=true; all 630 measured and nine preflight processes
completed with return code zero. 630 measured processes: six balanced
permutations x seven feature widths (1,3,8,16,31,64,127) x three
reverse variants (scalar, scalar-fma, avx-fma) and four forward output
counts (1..4) x three variants. Each reverse process reports affine
control, reverse write and reverse accumulate. 11 samples, five
warmups, 8192 iterations at widths <=16 and 4096 otherwise. Preflight
excluded. Six launch-order permutations balance each variant's
position. Campaign elapsed approximately 22.6 seconds; short runtime
is expected for this small, bounded microkernel workload, not evidence
that the script skipped execution. Independently inspect all run
records: 639 completed, 639 zero exit codes, 630 measured, nine
preflight, all six CSV rows/operations per configured case complete,
all candidate stderr markers present and all timing fields finite.

Use median of six paired per-trial ratios, scalar time / candidate
time, within each width/operation/output-count; values above one
favor candidate. Pooled median across widths and paired trials:

| Workload | Scalar FMA / scalar speedup | AVX+FMA / scalar speedup | AVX+FMA / scalar-FMA speedup |
|---|---:|---:|---:|
| Reverse write | 2.596x | 4.559x | 1.703x |
| Reverse accumulate | 3.063x | 5.539x | 1.796x |
| Forward, 1 output | 1.381x | 1.714x | 1.242x |
| Forward, 2 outputs | 1.483x | 1.911x | 1.288x |
| Forward, 3 outputs | 1.317x | 1.923x | 1.460x |
| Forward, 4 outputs | 1.367x | 4.614x | 3.376x |

Reverse per-width medians, again scalar/candidate:
| Width | Reverse write scalar-FMA | Reverse write AVX+FMA | Reverse accumulate scalar-FMA | Reverse accumulate AVX+FMA |
|---:|---:|---:|---:|---:|
| 1 | 1.30x | 0.85x | 1.43x | 1.04x |
| 3 | 1.82x | 1.30x | 1.94x | 1.60x |
| 8 | 2.34x | 2.97x | 2.44x | 3.63x |
| 16 | 2.60x | 4.56x | 3.06x | 5.54x |
| 31 | 3.09x | 5.51x | 3.16x | 5.99x |
| 64 | 3.21x | 7.50x | 3.34x | 8.41x |
| 127 | 3.11x | 8.41x | 3.27x | 8.43x |

Scalar-FMA beats the scalar baseline in all 42 paired cases for each
reverse operation. AVX+FMA beats scalar-FMA at widths 8,16,31,64,127
for both operations, but loses to scalar-FMA at widths 1 and 3. Widths
2 and 4..7 are not in this targeted FMA-control campaign; do not
pretend an exact crossover has been measured there. Conservative
candidate policy for subsequent end-to-end validation: scalar hardware
FMA below width 8, AVX+FMA from width 8. Keep scalar for unavailable
ISA/compiler. This is a provisional Xeon W-2155/GCC result, not a
universal x86 microarchitecture threshold.

Forward scalar-FMA beats baseline in 36/42 paired cases at each
output count. Pooled medians are 1.317..1.483x; it is consistently
helpful at measured widths through 64 but approximately neutral or
slightly slower at width 127 (medians: 0.957, 0.983, 0.976, 0.986
for output counts 1..4). Forward AVX target candidate beats baseline
38/42 pairs for one output and 42/42 for two, three and four outputs.
At output count four, packed AVX is the actual four-lane vector path
and its speedup grows from 1.74x at width 1 to 5.99x at width 127.
For output counts one through three, however, the disassembly shows
the AVX target function branches around the packed loop and executes
its scalar remainder, compiled in the AVX+FMA target context. These
1.7..1.9x aggregate improvements are scalar hardware-FMA/codegen
effects, not four-lane SIMD. Do not attribute them to vector width.
Scalar-FMA vs scalar is the clean comparison for the explicit
scalar control; the optimized AVX-target scalar tail is a separate
code-generation observation worth factoring into a dedicated
scalar-target implementation before production selection.

Disassembly directly confirms the mechanism. Baseline
reverse_row_scalar<false> at 0x17270 and reverse_row_scalar<true>
at 0x173a0 call fma@plt inside the feature loop (e.g. 0x172df).
The scalar-FMA target implementation emits scalar vfmadd132sd
(e.g. 0x8ff8, 0x91db) and no fma@plt in the hot arithmetic loop.
Packed reverse AVX+FMA has separate vmulpd, finite check, then
packed vfmadd instructions and subsequent finite checks. The
forward AVX target implementation checks output count at 0x183ae;
counts <=3 branch to the scalar tail, while groups of four execute
vinsertf128, vfmadd231pd and vector finite-mask checks. This
distinguishes scalar FMA from packed SIMD in the measured executable.

Within-process relative MAD median across rows is 0.089%; median
between-launch max/min range across paired cases is 3.459%, with
maximum 57.50% (forward AVX target, width 16, one output, one slow
launch). Retain every launch; six permutations and paired ratios
reduce order bias but do not eliminate host noise. Do not delete the
slow launch or infer its cause.

E5e3c scalar-FMA measurement is complete. It validates that the
previous speedups were partly due to replacing libm fma@plt calls,
not solely SIMD. For the next dispatch increment, integrate
reverse scalar-FMA for small x86 rows and keep packed AVX+FMA for
larger rows, with a conservative width-8 provisional crossover.
For forward, retain packed AVX for >=4 outputs; for 1..3 outputs,
factor the optimized scalar tail of the target function into a
clearly named checked scalar hardware-FMA implementation and compare
it with the current scalar-FMA control before enabling production
selection. Keep all arithmetic checks and rounding, no global ISA
flags, runtime AVX/FMA/OS guard and per-layer dispatch. Then rerun
matched engine-level E3/E5 on x86; ARM engine results remain positive
but still require shared-library identity/disassembly (the previous
driver executable disassembly did not inspect libariadne-ann.dylib).
No new full microkernel sweep needed; use targeted small-shape checks
only if the implementation changes the scalar FMA codegen. E6 remains
gated on complete E5 end-to-end qualification. No performance jobs
in CI.

Parent fee9193dc85834bffc29d76e160cd543df508999 had all 18 returned
CI checks successful, Format not returned. This commit is documentation
of maintainer-local evidence only; no engine code change and no claim
that E5 is fully qualified.

### E5e3d parallel ARM64 and x86-64 continuation (2026-12-30)

The two architecture tracks remain concurrent; x86 FMA work does not
suspend ARM. ARM64's current dispatch remains the measured E5 policy:
NEON for ordinary forward groups of at least two outputs and reverse
rows of at least two features; portable four-output forward groups
for input width >=127, with NEON/scalar remainder. The M2 Ultra
end-to-end timing campaign is positive (all fixed-work cases improve;
training/inference/VJP/Jacobian gains recorded above). Its remaining
E5 gate is evidence provenance: prior disassembly captured the
benchmark driver rather than libariadne-ann.dylib. Add
benchmarks/inspect_engine_libraries.py to run a one-sample inference
solely to trigger the dynamic loader, record the actual loaded
libariadne-ann path and SHA-256, capture loader/linker diagnostics,
disassemble that exact library, and check expected NEON instructions.
Run it independently for E3 and E5 on the M2 Ultra; no timing campaign
repeat. Apply the same inspection on x86 after the dispatch update.
This is ARM E5 qualification work in parallel with x86 dispatch work.

For x86 GCC/Clang, use the completed E5e3c scalar-FMA evidence:
reverse scalar hardware FMA for feature widths 1..7 and packed AVX+FMA
from width 8, guarded once at the layer boundary. Width 2 and widths
4..7 were not in the original targeted scalar-FMA campaign; keep the
crossover provisional and add --widths to the collector so these five
widths can be measured in a balanced targeted campaign, without
repeating widths already measured. Forward output counts 1..3 use
the already measured scalar tail of the AVX+FMA target implementation
(the packed four-row loop is skipped); four or more outputs use the
packed AVX+FMA loop. Expose the scalar-tail path under an explicit
name and test it bitwise against the scalar oracle. The benchmark
AVX+FMA output-count 1..3 mode exercises this same implementation.
Do not mistake target-context scalar FMA for packed SIMD.

Update select_reverse_row to choose scalar_fma below width 8 and AVX
from width 8, only after AVX+FMA/OS availability. Update affine_rows_native
to use the target-context scalar FMA path for 1..3 outputs and packed
AVX for >=4 outputs. ARM source dispatch is intentionally unchanged
in this increment. Both branches retain scalar fallback on unsupported
toolchains, all finite checks and original arithmetic order. No
global ISA flags or external CPU backend.

Add bitwise equivalence coverage for the newly named scalar-target
forward path and reuse existing native-dispatch reverse tests over
widths 1,2,3,4,5,7,8 and wider. Add a standalone shared-library
inspector for macOS/Linux to record the loaded library and its actual
disassembly, not just benchmark_engine. The inspector performs one
non-performance inference probe and optionally requires architecture
SIMD instruction evidence. Keep it separate from benchmark manifests;
future baseline archives should include library SHA where possible.

After CI, the next local evidence is deliberately parallel:
(1) M2 Ultra: inspect E3/E5 shared libraries; no repeated ARM timing
campaign unless library provenance reveals a build mismatch.
(2) x86 workstation: targeted widths 2,4,5,6,7; then matched E3/E5
end-to-end engine campaign after the new x86 dispatch, including
single-output/short networks, batch VJP, Jacobian and training.
(3) inspect loaded ANN libraries and engine disassembly on both hosts.
Do not start E6 until both architecture E5 end-to-end gates close.
No benchmark execution in CI. The scalar-FMA dispatch and crossover
remain provisional until the targeted and end-to-end evidence is reviewed.


### E5e3d2 enforce scalar-target forward contract (2026-12-30)

The named affine_rows_scalar_target_fma wrapper delegates to the
AVX-target affine implementation, whose packed loop runs for every
complete group of four outputs. The wrapper is specifically the
scalar-tail candidate and must enforce output.size() <=3, rather than
silently benchmarking packed SIMD when called with four or more rows.
Add the runtime precondition and replace the generic candidate test
(which includes 4+ rows) with explicit bitwise comparisons against the
scalar oracle for zero through three outputs, widths 0,1,2,3,7,16,31,
offset spans, signed zeros and subnormals. Verify that four outputs
are rejected and unsupported ISA still throws. No production dispatch
change and no ARM source change. This corrects the candidate's stated
contract before any production selection is made.

At parent 611aea8128c6264cb2bcd6d1ffa8b81d4b8fb9c0 all 18 returned
CI checks were successful; Format was not returned. New test/build
qualification pending. The next local tasks remain parallel: M2 Ultra
E3/E5 loaded shared-library inspection, and x86 targeted width campaign
2,4,5,6,7. No full benchmark repetition and no E6 before both
architecture end-to-end gates close.


### E5e3d3 CI baseline restored and parallel local gates (2026-12-30)

All 18 checks for parent ad676a57e09d0a2467246407e29f4ffe8870985f
completed successfully, including Ubuntu ARM/x86 GCC and Clang,
macOS ARM AppleClang, Windows x86/ARM MSVC, sanitizers and coverage.
Format was not returned as a check. This restores the functional
baseline after the scalar-target forward contract test.

Clarify the actual source state at this parent. The x86 reverse
selector uses scalar hardware FMA for widths 1..7 and packed AVX+FMA
from width 8. The forward path enters the guarded AVX+FMA target
implementation for every non-empty output: its packed loop handles
complete groups of four and its scalar tail handles one to three
outputs. The scalar-target wrapper exposes and tests that tail; the
dedicated scalar-FMA benchmark variant remains a separate control.

The targeted x86 width campaign (2,4,5,6,7) is now complete. Its
results support moving the reverse crossover to width 4, in a separate
implementation commit. The matched E3/E5 engine comparison must then
be repeated on the Xeon. The ARM64 loaded-library inspection is also
complete, but its manifest lacks source Git HEAD and submodule pins;
extend the inspector and repeat only the provenance probe, not the
already-positive ARM timing campaign. E6 remains blocked until both
architecture end-to-end gates close. No benchmark execution in CI.

The ARM loaded-library inspection has since succeeded for E3 and E5:
the E5 library contains the expected NEON instructions. Its manifest
does not yet record source Git HEAD or submodule pins. Extend the
inspector to record those identities and repeat only the provenance
probe; do not repeat the already-positive ARM timing campaign.

Use the current main checkout as E5 and create only the E3 reference
worktree at 54140748c435c0c85250be990f59247a9e08d11d. Do not create
or require an ann-e5 worktree. Both local gates proceed independently.
Do not introduce a thread-count-dependent SIMD threshold: thread
parallelism and per-row SIMD dispatch remain separate axes. E6 stays
blocked until both ARM64 and x86-64 E5 end-to-end gates close.
No benchmark execution in CI.


### E5e3e targeted x86 crossover and ARM64 library evidence (2026-12-30)

Archives: x86 `ann-e5-x86-fma-widths-2-7.tar.gz`, SHA-256
`6fcd77fe093cfde8509566bc4fdaabcb0c1d69010c9a2a6845974208e67698e3`;
ARM `ann-e5-library-arm64.tar.gz`, SHA-256
`34fbb882ae814e69ba69b9398b915365f722d6e2cef2999245eee4aefe8bfb8a`.

The x86 campaign used checkout `6c7f497edede7edd9ee34214c8b96c3ad696871c`,
Release `-O3 -DNDEBUG`, GCC 13.3.0, CMake 3.28.3 and an Intel Xeon
W-2155. Executable SHA-256:
`69fcb00689b330905c7057ef14b076ee7ccd6130fbf10ecb864d4316ae874bba`.
Collector SHA-256:
`0fffa0c786a0cf9de5e0f18cea064d2cb19139b3abc96572aaa18b6a0046d05f`.
Disassembly SHA-256:
`4ef96b9c130d5ad3c2cc2fc08194494cd865c0483bad2a839855918db65f7d03`.
All 459 processes completed (nine preflights, 450 measurements), six
balanced rounds, widths 2,4,5,6,7, forward outputs 1..4, three
variants; 11 samples, five warmups, one worker.

At width 2 scalar-FMA beats AVX-FMA: median paired scalar-FMA/AVX-FMA
ratios 0.945 (reverse write) and 0.933 (accumulate). At widths 4..7,
AVX-FMA/scalar-FMA median speedups are:

| Width | Reverse write | Reverse accumulate |
|---:|---:|---:|
| 4 | 1.30x | 1.73x |
| 5 | 1.16x | 1.50x |
| 6 | 1.31x | 1.41x |
| 7 | 1.22x | 1.32x |

Together with E5e3c (scalar-FMA wins at widths 1,3; AVX-FMA wins
from width 8), this supports a width-4 crossover on this Xeon/GCC
build. This increment selects scalar hardware FMA for widths 1..3
and packed AVX+FMA from width 4, after AVX/FMA/OS detection. Scalar
fallback remains for unsupported CPUs/toolchains. Tests assert both
write and accumulate selector pointers around widths 0..8.

Forward evidence does not justify another dispatch threshold.
Dedicated scalar-FMA versus the AVX-target candidate (scalar tail for
1..3 outputs, packed for 4) has median ratios/wins over 30 paired
width/round cases: output 1, 0.811 and 28/30; output 2, 0.979 and
17/30; output 3, 1.034 and 11/30; output 4, 1.609 and 0/30.
Lower ratios favor scalar-FMA. Keep the current forward path unchanged.

ARM E3 loaded library SHA-256
`c42dc406d0eb5452f89a8cd6226b13669233e6855cd80848d41638d967a0d507`,
disassembly SHA-256
`3f15c5b37fafed1c404250c09a02f16c948d0a42a2456103f375e25b1ed50f0b`;
expected NEON instructions absent. E5 loaded library SHA-256
`9590e9af2768e3aa7bd49081ccea65d32621a3333ef0e206eff4159ad62906d4`,
disassembly SHA-256
`c2f7fcc3662332e5409fb45fe74e85b4e1761ddbfd2bc1183a1752fb6ed48cbd`;
`fmla.2d`, `fmul.2d` and `facge` present. Both probes succeeded and
loaded libraries from the selected build trees. Source HEAD/submodule
pins were not captured; repeat only inspector after extending it.

Parent `6c7f497edede7edd9ee34214c8b96c3ad696871c` has 18 returned CI
checks successful; Format was not returned. Remaining E5 gates: CI for
this increment, source-pinned ARM library inspection, and matched
x86 E3/E5 engine campaign plus loaded-library inspection. Do not start
E6 before both architecture end-to-end gates close. No benchmarks in CI.


### E5e3f verify maintainer archives and CI (2026-12-30)

The two user-supplied archives were inspected directly. Their SHA-256
values match the recorded evidence:
- `ann-e5-x86-fma-widths-2-7.tar.gz`:
  `6fcd77fe093cfde8509566bc4fdaabcb0c1d69010c9a2a6845974208e67698e3`.
- `ann-e5-library-arm64.tar.gz`:
  `34fbb882ae814e69ba69b9398b915365f722d6e2cef2999245eee4aefe8bfb8a`.

The x86 manifest confirms checkout
`6c7f497edede7edd9ee34214c8b96c3ad696871c`, clean tracked source
(as enforced by the collector), submodule gitlinks/checkouts
Benchmarking `8dca1e7eb605a378852e574632c9e9b82641f582`,
Build `5e6444ffb2db773a2f0a333b83936054a9aaec0f`,
PythonCommon `f5ce8d588b4f10a705cf09c1540d4bd0faf097cc`,
Threading `dbaf62b1956de605433bc392017bdf6a73942c65`, and
Testing `26bef6a9499676fc041b26a0be39bb0b1f482df0`.
It used Release `-O3 -DNDEBUG`, GNU GCC 13.3.0,
CMake 3.28.3, Unix Makefiles, no global CXX or linker ISA flags,
Linux x86-64, Intel Xeon W-2155 (10 cores/20 threads).
The benchmark executable SHA-256 is
`69fcb00689b330905c7057ef14b076ee7ccd6130fbf10ecb864d4316ae874bba`;
the exact disassembly SHA-256 is
`4ef96b9c130d5ad3c2cc2fc08194494cd865c0483bad2a839855918db65f7d03`.

Archive integrity checks: all 459 manifest runs completed with return
code zero (nine preflights and 450 measured processes). All 450
measured CSVs exist and have the expected rows: 360 forward records
and 270 reverse operation records, 630 timing rows total. All stderr
variant markers are present. All median/minimum/maximum/MAD/p95
values are finite; MAD is allowed to be zero for identical samples.
Every measured row has 11 samples, five warmups and one worker.
The six balanced launch-order rounds cover widths 2,4,5,6,7,
forward output counts 1..4 and scalar/scalar-FMA/AVX-FMA variants.
The raw CSV reproduces the crossover and forward ratios recorded in
E5e3e; the results are not merely inferred from the previous summary.

The ARM archive contains successful E3 and E5 loader probes. E3's
loaded `libariadne-ann.dylib` SHA-256 is
`c42dc406d0eb5452f89a8cd6226b13669233e6855cd80848d41638d967a0d507`;
the expected NEON instructions are absent. E5's loaded library SHA-256
is `9590e9af2768e3aa7bd49081ccea65d32621a3333ef0e206eff4159ad62906d4`;
its disassembly contains `fmla.2d`, `fmul.2d` and `facge`.
Both probes returned zero and loaded the library from the selected
build directory. These older manifests do not contain source Git HEAD
or submodule provenance, so they cannot yet establish exact source
identity for the two loaded libraries.

Commit `0003609f1ed063032c801fa3f84bd21daccece02` fixes the inspector
to record source Git HEAD, tracked-worktree status and submodule
status, while allowing an uninitialized submodule only when its
superproject gitlink is present (leading `-`) and rejecting changed
or conflicted initialized submodules (leading `+` or `U`).
All 18 available CI checks for this commit completed successfully,
including Windows ARM Debug/Release, Windows x86 Debug/Release,
macOS ARM Debug/Release/Coverage, Ubuntu ARM/x86 GCC/Clang,
ThreadSanitizer, AddressSanitizer/UBSan and coverage. Codecov project
and patch statuses are successful. Format was not returned as a check.

The E3 comparison revision
`54140748c435c0c85250be990f59247a9e08d11d` exists in the repository
history and is an ancestor of current main. At this journal entry the
E5 source is `0003609f1ed063032c801fa3f84bd21daccece02`; the subsequent
documentation-only commit is `b0ed84fd061f66c6918645ed0101da16067dd428`.
The b0ed commit has all 18 CI checks successful, including Windows
ARM Debug/Release, Windows x86 Debug/Release, macOS ARM Debug/Release/
Coverage, Ubuntu ARM/x86 GCC/Clang, ThreadSanitizer, AddressSanitizer/
UBSan and coverage. Codecov project and patch statuses are successful;
Format was not returned.

The archive contains 459 CSVs and 459 stderr files: nine preflight
runs and 450 measured runs. The 450 measured CSVs contain 630 timing
rows (360 forward and 270 reverse rows, the latter including the
affine-row control plus reverse-write and reverse-accumulate). The
nine preflight CSVs contribute 15 additional diagnostic rows (six
forward and nine reverse); they are not part of the measured campaign.
All 459 runs returned zero. The measured CSVs have the expected
11 samples, five warmups and one worker. Independent recomputation
from the paired raw CSV medians reproduces the recorded ratios:
at width 2 scalar-FMA/AVX-FMA is 0.945 for reverse-write and 0.933
for reverse-accumulate; AVX-FMA/scalar-FMA speedups at widths 4..7
are respectively 1.299x/1.731x, 1.159x/1.498x, 1.308x/1.405x and
1.218x/1.319x. Forward ratios and win counts also reproduce the
E5e3e values.

The previous M2 Ultra E3/E5 end-to-end timing campaign remains valid
because this increment changes only x86 reverse dispatch. Do not
repeat ARM timing. On M2 Ultra, run only the updated inspector for
E3/E5 to record source Git HEAD, tracked-worktree status and
submodule identity alongside the already-verified loaded-library
hashes and NEON disassembly. On the Xeon, run the updated inspector
for both E3/E5 and three alternating paired
`run_engine_baseline.py --fixed-work` campaigns. The fixed-work
sweep covers six benchmark shapes at batch sizes 1,16,64,256 (stress
through 64), including inference, single inference and input Jacobian
at batch 1, batch VJP and train step; the collector also runs three
epoch workloads and pendulum time-to-target. Compare paired ratios
only within the Xeon and retain all runs. No benchmark execution in CI.

E5 remains unqualified until ARM source identity is confirmed and the
new x86 E3/E5 end-to-end comparison is reviewed. E6 remains blocked
until both architecture evidence gates close.


### E5e3g ARM64 source-pinned library provenance (2026-12-30)

The maintainer archive `ann-e5-arm64-provenance.tar.gz` has SHA-256
`1734f6b07102d09c2d0f507c448e94cbb6924d634723102479bba3ffb784f245`.
Both manifests identify architecture `arm64`, Apple LLVM 21.0.0,
successful inference probes (return code zero), clean tracked source
worktrees, and loaded libraries inside the corresponding selected
build directories. The updated inspector's raw submodule-status checks
passed for both source trees: all five initialized submodules match
their superproject gitlinks (Benchmarking, Build, PythonCommon,
Threading and Testing).

E3 source HEAD is exactly
`54140748c435c0c85250be990f59247a9e08d11d`; its loaded library is
`ann-e3/build-release/libariadne-ann.dylib`, SHA-256
`c42dc406d0eb5452f89a8cd6226b13669233e6855cd80848d41638d967a0d507`.
Its disassembly SHA-256 is
`3f15c5b37fafed1c404250c09a02f16c948d0a42a2456103f375e25b1ed50f0b`;
there are no `fmla.2d`, `fmul.2d` or `facge` instructions.

E5 source HEAD is exactly
`96f4437325d9847d84c4ae5b13b4105a52fe4383`; its loaded library is
`build-release/libariadne-ann.dylib`, SHA-256
`9590e9af2768e3aa7bd49081ccea65d32621a3333ef0e206eff4159ad62906d4`.
Its disassembly SHA-256 is
`c2f7fcc3662332e5409fb45fe74e85b4e1761ddbfd2bc1183a1752fb6ed48cbd`;
the disassembly contains four `fmla.2d`, two `fmul.2d` and seven
`facge` instructions. Loader diagnostics independently resolve the
E3 and E5 libraries to their respective build directories, not merely
to the executable's linked `@rpath`.

This closes the ARM64 source-identity and loaded-library instruction
gate. The previous ARM64 end-to-end performance measurements remain
valid because the E5 change under qualification only alters x86 reverse
dispatch; do not repeat ARM timing. The 18/18 CI result on E5 source
`96f4437325d9847d84c4ae5b13b4105a52fe4383` remains green.

Only the Xeon gate remains: build and inspect E3 at
`54140748c435c0c85250be990f59247a9e08d11d` and E5 at current main,
then run three alternating paired `run_engine_baseline.py --fixed-work`
campaigns on that host. Keep all six outputs and compare paired ratios
within the Xeon. No performance execution in CI. E5 remains unqualified
until this end-to-end comparison is reviewed; E6 remains blocked.


### E5e3h Xeon E3/E5 end-to-end results and inspector probe correction (2026-12-30)

The maintainer archive `ann-e5-xeon-final.tar.gz` has SHA-256
`67242695b90e1f39b26529dd991bdfd1a896f7dbd5a9fce4069118e2baba00bd`.
It contains six complete engine campaigns and both E3/E5 loader
inspection output directories. The six campaign manifests identify
E3 checkout `54140748c435c0c85250be990f59247a9e08d11d` and E5 checkout
`96f4437325d9847d84c4ae5b13b4105a52fe4383`, all on x86-64 Linux,
Intel Xeon W-2155, GCC 13.3.0, CMake 3.28.3, Release
`-O3 -DNDEBUG`, Unix Makefiles, no global CXX or linker ISA flags.
All six manifests report `campaign_complete=true`; each of the five
runs (fixed-work, pendulum epochs, cartpole epochs, quadrotor epochs,
pendulum time-to-target) completed with return code zero. E3 and E5
use matching CMake configuration, compiler, host and submodule pins.
The E3 benchmark executable SHA-256 is
`03758d82cae63b0de8019ba95b702b00d8f480187068ef61154cb7813fa0e1cd`;
E5 is
`4e7cde6c9b688841de9a925f0d5e082b0ab46484c8088abc16dec0998c160ec0`.

Each fixed-work CSV contains 81 rows, covering six network shapes,
batch sizes 1,16,64,256 (stress through 64), inference, single
inference and input Jacobian at batch 1, batch VJP and train step.
Pairing the three E3/E5 trials by shape, parameters, batch, seed and
operation yields 243 matched observations. E5 is faster in all 243.
The median paired E5/E3 time ratios by operation (equivalently,
the inverse is the median speedup) are:

| Operation | Paired observations | E5/E3 median | Median speedup |
|---|---:|---:|---:|
| infer_batch | 69 | 0.2884 | 3.47x |
| infer_single | 18 | 0.2529 | 3.95x |
| input_jacobian | 18 | 0.3375 | 2.96x |
| batch_vjp | 69 | 0.2772 | 3.61x |
| train_step | 69 | 0.3363 | 2.97x |
| All fixed-work rows | 243 | 0.3025 | 3.31x |

Per-trial aggregate median ratios are 0.2982, 0.2960 and 0.3161
(E5/E3), corresponding to 3.35x, 3.38x and 3.16x. The most
conservative fixed-work cases are still faster in E5: the worst
per-case median across the three paired trials is a 1.04x speedup
(manipulator train_step, batch 1); the corresponding three paired
ratios are 0.9630, 0.9690 and 0.9567. Larger batches and vector-heavy
workloads show materially greater gains.

The three epoch workloads and target-loss workload also favor E5
in every paired trial. Median E5/E3 ratios are 0.5007 for pendulum
epochs (2.00x), 0.3256 for cartpole epochs (3.07x), 0.2315 for
quadrotor epochs (4.32x), and 0.3884 for pendulum time-to-target
(2.57x). All six validation stderr records report identical final
loss/step/epoch counts for corresponding E3/E5 workloads; target-loss
runs reached the requested target. These measurements compare the
complete E3-to-E5 implementation, not the isolated contribution of
the width-4 dispatch threshold. Do not attribute the full speedup to
that single dispatch change.

The two x86 loader-inspection directories are incomplete. Their
`linked-libraries.txt` and `loader-diagnostics.txt` show that E3 and
E5 resolve and initialize `libariadne-ann.so` from their respective
`build-release` directories, but both inference probes stopped with
`Invalid 'samples' argument value`: the inspector passed one sample
while `benchmark_engine` requires at least three. Consequently neither
directory contains a successful probe stdout, manifest or ANN library
disassembly. The inspector was corrected in commit
`48ff45c15ec887269386ac1a8210ee74df0472dc` to use the minimum valid
three samples. That correction is undergoing CI; once green, rerun
only the two inspector commands on the Xeon against the existing E3
and E5 Release builds. No rebuild or timing campaign is needed if
the source/build identities and executable hashes remain unchanged.
The source-pinned ARM64 library gate is already complete and its
timings must not be repeated.

E5's matched engine performance evidence is strongly positive, but
final E5 qualification remains pending the successful x86 loaded
library manifest/disassembly and green CI for the inspector correction.
No benchmark execution in CI. E6 remains blocked until that final
x86 provenance check is reviewed.


### E5e3i distinguish glibc-hwcaps candidates from the loaded DSO (2026-12-30)

The maintainer archive `ann-e5-x86-provenance-final.tar.gz` has SHA-256
`b1c4f6ac11419e85147f1517a7a6f6a52fed1858fc51ef74519882bf9c1f31d3`.
Both E3 and E5 inference probes completed successfully with three
samples. Their loader diagnostics list several glibc-hwcaps
`trying file=` candidates (x86-64-v4, v3 and v2) before the ordinary
build-root path. Those are search candidates, not four loaded copies.

The decisive glibc events are the `calling init:` lines:
- E3 actually initialized
  `../ann-e3/build-release/libariadne-ann.so`.
- E5 actually initialized
  `./build-release/libariadne-ann.so`.

Both resolve inside their respective selected build directories.
The previous parser incorrectly treated every `trying file=` candidate
as loaded and therefore rejected the valid single-library case. The
inspector now uses only glibc's `calling init:` events on Linux; the
macOS path continues to use `DYLD_PRINT_LIBRARIES`. The manifest
records which loader event supplied the loaded-library identity.
This preserves the exactly-one-library and build-directory checks
without mistaking glibc-hwcaps search paths for mapped DSOs.

The uploaded archive contains loader diagnostics and linked-library
output but no successful manifest or disassembly, because the old
parser stopped before those steps. The updated inspector must therefore
be rerun for E3 and E5 on the Xeon. Do not repeat any performance
campaign or rebuild if the existing Release executables and libraries
remain unchanged. After the new probe, require one actual initialized
ANN library per checkout, source HEADs E3
`54140748c435c0c85250be990f59247a9e08d11d` and E5 current main,
clean tracked worktrees and matching initialized submodule pins.
E5's disassembly must contain `vfmadd`, `vmulpd` and `vmovmskpd`.
The previous 243/243 fixed-work comparisons and ARM64 qualification
remain valid. E5 remains unqualified until these two x86 manifests and
disassemblies pass review; no benchmark execution in CI.


### E5e3j final x86 loaded-library provenance and E5 qualification (2026-12-30)

The final maintainer archives and independently recomputed SHA-256 values are:
- ARM64 provenance: `ann-e5-arm64-provenance.tar.gz`,
  `1734f6b07102d09c2d0f507c448e94cbb6924d634723102479bba3ffb784f245`.
- Xeon end-to-end: `ann-e5-xeon-final.tar.gz`,
  `67242695b90e1f39b26529dd991bdfd1a896f7dbd5a9fce4069118e2baba00bd`.
- x86-64 provenance: `ann-e5-x86-provenance-final4.tar.gz`,
  `7c212ae0d2d85bdb250505c78d7a6362760f923eecf93ac1d5596d8ce9bd7ee8`.

The x86 E3 manifest identifies source HEAD
`54140748c435c0c85250be990f59247a9e08d11d`, a clean tracked
worktree, matching initialized submodule pins, x86-64 Linux, Xeon
W-2155, GCC 13.3.0, CMake 3.28.3 and Release. Its actual initialized
library is `ann-e3/build-release/libariadne-ann.so`, SHA-256
`e7c005f90c37fff4c839c65bdeff92673a761bee7761b55ce99aac752e98cf99`.
Disassembly SHA-256:
`5927c71703819341997a3fcf758e930b4138b65595d36218437aac650ee6e3c3`.
The E3 library contains none of the checked AVX/FMA instructions.

The x86 E5 manifest identifies source HEAD
`01c92f34f18e6ba355d7a246ad7137a4b47afe06`, a clean tracked
worktree, matching initialized submodule pins and the same host,
compiler, CMake and Release configuration. Its actual initialized
library is `build-release/libariadne-ann.so`, SHA-256
`e93015943fb9803b028bd8f735cc281dcc829795521f4c2c8e735dd535d7b0eb`.
Disassembly SHA-256:
`6416ea2f5c47988ed8e083ecfdfaf6192106f18506e054f36b88a2e92b80399f`.
The library contains 17 `vfmadd`, 2 `vmulpd` and 6 `vmovmskpd`
instructions. The inspector records a single glibc `calling init:`
event for each selected build-root library; glibc-hwcaps `trying file:`
candidates are not misidentified as loaded DSOs. Both inference probes
returned zero with the minimum valid three samples.

The E5 end-to-end executable SHA-256 in all three Xeon E5 campaign
manifests is `4e7cde6c9b688841de9a925f0d5e082b0ab46484c8088abc16dec0998c160ec0`,
identical to the executable recorded by the x86 E5 provenance manifest.
The E3 executable SHA-256 is
`03758d82cae63b0de8019ba95b702b00d8f480187068ef61154cb7813fa0e1cd`.
The E5 campaign source HEAD was `96f4437325d9847d84c4ae5b13b4105a52fe4383`;
the only changes between that revision and inspector source
`01c92f34f18e6ba355d7a246ad7137a4b47afe06` are README, design
documentation and the inspector itself. No C++ runtime source changed.
The identical E5 executable hash independently confirms that the
measured engine binary is the same one whose loaded library was
disassembled.

The three paired fixed-work campaigns contain 243 matched observations;
E5 wins all 243. Median E5/E3 ratios and reciprocal speedups are:
- `infer_batch`: 0.288377, 3.47x (69 pairs).
- `infer_single`: 0.252946, 3.95x (18 pairs).
- `input_jacobian`: 0.337512, 2.96x (18 pairs).
- `batch_vjp`: 0.277216, 3.61x (69 pairs).
- `train_step`: 0.336294, 2.97x (69 pairs).
- All fixed-work rows: 0.302459, 3.31x (243 pairs).

Per-trial aggregate median ratios are 0.298189, 0.295999 and 0.316057.
The epoch/time-to-target comparisons also favor E5 in all three paired
trials: pendulum epochs 2.00x, cartpole epochs 3.07x, quadrotor epochs
4.32x and pendulum time-to-target 2.57x. Corresponding validation
records have identical loss, steps and epoch counts; all target-loss
runs reached the requested target. These are end-to-end E3-to-E5 gains,
not isolated attribution to the width-4 reverse dispatch.

ARM64 provenance remains as recorded in E5e3g: E3 source
`54140748c435c0c85250be990f59247a9e08d11d`, E5 source
`96f4437325d9847d84c4ae5b13b4105a52fe4383`, clean worktrees and
matching submodule gitlinks. E3 loaded library SHA-256
`c42dc406d0eb5452f89a8cd6226b13669233e6855cd80848d41638d967a0d507`
has no expected NEON instructions. E5 loaded library SHA-256
`9590e9af2768e3aa7bd49081ccea65d32621a3333ef0e206eff4159ad62906d4`
contains `fmla.2d`, `fmul.2d` and `facge`. The 96f443-to-01c92
difference contains no C++ runtime source changes, so the ARM
measurements and provenance qualify the same E5 implementation.

All 18/18 CI checks for `01c92f34f18e6ba355d7a246ad7137a4b47afe06`
completed successfully, including Ubuntu x86/ARM GCC and Clang,
Windows x86/ARM MSVC, macOS ARM AppleClang, sanitizers and coverage.
Codecov project and patch statuses are successful. Format was not
returned as a check.

This closes E5 functional CI, ARM64 and x86-64 loaded-library
provenance/disassembly, targeted microkernel evidence and matched
end-to-end performance qualification. E5 is qualified. Do not repeat
these performance campaigns. Proceed to E6; no benchmark execution in CI.


### E6 architecture and numerical contract (2026-12-30)

E6 follows the qualified E5 native kernels. Its purpose is to improve
reuse and cache locality for dense layers through bounded packing,
cache blocking and measured shape dispatch; it is not a request to
replace the ANN engine with general BLAS, an external CPU backend or
runtime code generation. The CPU implementation remains native,
portable C++20 with guarded NEON/AVX kernels. No global ISA flags,
fast-math, reassociation, horizontal floating-point reduction or
thread-count-dependent dispatch. Thread parallelism and deterministic
parallel reductions remain E8 work.

The current forward path stores canonical weights row-major as
`W[outputs][inputs]` and processes one sample through each layer.
`infer_batch` and the training prediction/trace path then repeat the
same layer weights across samples. E6 should exploit this reuse while
preserving each output's existing bias-first, increasing-feature
sequence of checked FMAs. The first candidate is a packed affine
output panel: pack a bounded block of independent output rows into
`[input feature][output lane]` order, then update one accumulator
per output lane while traversing input features strictly in increasing
order. A packed microtile may use four output lanes on x86 AVX+FMA,
two on AArch64 NEON, or a portable scalar fallback. The output-row
panel size and cache budget are measured parameters, not assumed
constants. Pack a panel once and reuse it across a batch tile where
that amortizes packing; include packing cost in total timings.

This layout changes only the order in which independent output rows
are visited. It must not split a single dot product across K blocks
and combine partial sums. Every output retains the exact scalar
feature order, bias initialization, FMA rounding and per-feature
finite check. Tails, odd dimensions, signed zero, subnormals and
overflow remain covered. A different first failing diagnostic across
independent output lanes is acceptable only if every nonfinite
intermediate still throws and no partial operation result escapes.
Parameter-gradient sample order and reverse output-row order remain
unchanged; no reduction across sample lanes is allowed. The first
production candidate is forward-only. Reverse packing/cache blocking
is conditional on separate evidence and must preserve its existing
per-parameter sample order and per-adjoint output order.

E6a establishes a reproducible packed-panel microbenchmark and
checked candidate without changing production dispatch:
1. Compare E5 selected affine rows with pack-plus-compute and
   already-packed compute, separately reporting packing, kernel and
   total costs.
2. Sweep representative ANN `(outputs, inputs, batch)` shapes,
   including single-sample, short-control, odd/fringe and stress
   cases. Sweep batch reuse counts; include both cache-resident and
   larger panels. Retain all process launches and host-local pairing.
3. Record packed scratch high-water size and ensure the temporary
   panel is bounded by the chosen cache panel, not an unbounded
   duplicate of all network weights.
4. Add bitwise comparisons with the E5 scalar/selected oracle and
   exceptional-value/overflow tests. Verify generated instructions
   and finite-check code before claiming SIMD or packing benefit.

E6b integrates layer/batch reuse into inference and the training
forward/trace producer while retaining public APIs and the existing
trace ownership model. E6c selects direct E5 GEMV versus packed-panel
execution using measured shape and batch characteristics, with a
direct fallback when packing cannot amortize. Thresholds must be
derived from paired measurements on ARM64 and x86-64, not guessed
or transferred between hosts. E6d performs matched local E3/E5/E6
end-to-end qualification and memory/scratch analysis. Any reverse
optimization is separately benchmarked and qualified before dispatch.

The algorithmic references are Goto and van de Geijn's multilevel
cache-blocked matrix multiplication (`@cite Goto2008AnatomyGEMM`),
the BLIS microkernel decomposition and portability framework
(`@cite VanZee2015BLIS`), and the fused-in packing study GEMMFIP
(`@cite Xu2023GEMMFIP`). LIBXSMM is useful as a published reference
for small-matrix kernel specialization (`@cite Heinecke2016LIBXSMM`),
but no LIBXSMM dependency, JIT or external backend is adopted.
Many-threaded BLIS decomposition (`@cite Smith2014ManyThreadedGEMM`)
is relevant to later E8, not a reason to introduce threading in E6.
These methods are references for ANN-specific adaptations, not
claims of BLAS semantic equivalence or copied implementation code.
Citations must also appear in Doxygen at each actual implementation
site when the corresponding method is implemented.


### E6a1 checked packed affine candidates (2026-12-30)

Parent `495bbf81ee0c25124f35adeaec8abed69d9ce8ce`: all 18 returned CI checks successful.
Private `src/packed_affine.hpp` implements a caller-owned feature-major
panel, checked size and range validation, a portable four-accumulator
oracle, two-lane NEON and guarded four-lane AVX+FMA microtiles.
The packed kernels reuse the original E5 finite-mask helpers and
preserve bias-first increasing-feature checked FMA, including fringe
rows. The scalar tail retains the original panel stride. No runtime
production dispatch, API, training or dependency change is made.
The existing E5 bitwise/overflow oracle exercises both packed entry
points, plus panel-offset, repeated-sample and invalid-span tests.
Packing is a pure permutation; no allocation inside the kernels.
The implementation references Goto and BLIS as related work;
it does not claim to implement GEMMFIP fused packing.

E6a2 must provide the isolated Release benchmark and collector before
any maintainer timing. Compare full-layer E5 direct execution, not
artificially panel-truncated E5 calls, against packed execution with
bounded scratch, including packing cost. Separate already-packed
microkernel and packing-only diagnostic measurements. Include odd
dimensions and disassembly, exact binary identity and local-only
paired trials. No benchmark execution in CI.

Temporary ARM64 host (maintainer-reported System Information):
MacBook Air Mac15,13, model number Z1JC000ENT/A, Apple M3,
8 CPU cores (4 performance + 4 efficiency), 24 GB unified memory,
10 integrated Apple M3 GPU cores, Metal 4. Fanless host.
The collector must automatically capture actual model, CPU, GPU,
memory, Metal support, compiler, AC/battery and Low Power Mode,
and thermal/energy observations before and after the campaign;
avoid collecting serial numbers and hardware UUIDs. Keep M3 and
M2 Ultra performance baselines separate. No GPU backend or
threading changes in E6a1. CI and performance evidence pending.


### E6a2 full-layer packed affine benchmark and local campaign (2026-12-30)

Parent `7a295d5d1ac28aaf1dfd535ebea975fa749dd91a` has all 18 returned CI checks green.
Added `benchmark_packed_affine` using the pinned Ariadne Benchmarking
Runner. Direct mode calls E5's selected full-layer affine routine
once per sample. Packed mode visits bounded output panels, packs
each once, computes all samples, and includes the packing cost.
Both produce identical full-layer sample-major outputs; the scalar
E5 reference and bitwise result verification are outside timing.
Scratch for packed mode is exactly inputs * min(outputs,panel_rows)
doubles, independent of batch. The separate pack-only and compute-only
modes are first-panel diagnostic timings, not full-layer timings;
they must not be added or compared directly to full-layer latency.
All modes report normalized nanoseconds per work repetition, actual
panel width, samples, warmups, workers and scratch bytes.

The collector `benchmarks/run_packed_affine.py` requires a clean
single-configuration Release checkout, compile commands and
disassembly tooling. It runs a four-mode short preflight before
the main sweep, verifies CSV shape/settings/timings and candidate
identity, records executable and source identity, compile command,
raw stdout/stderr and disassembly, and rechecks identities on
completion. The default four rounds rotate mode order and reverse
case traversal on alternate rounds. Shapes cover short, odd,
128/256/512 hidden layers; batch sizes 1,16,64; panel rows 4,16,64
clipped and deduplicated at actual output width. The two-round
option is exploratory, not the default qualification campaign.
No production dispatch is changed and no benchmark runs in CI.

The hardware manifest automatically records host CPU/GPU/memory,
model information and energy conditions before/after. On macOS,
system_profiler JSON is filtered to hardware fields, omitting
serials, hardware UUIDs and display identifiers. Missing OS-reported
fields remain missing, not inferred. The temporary MacBook Air M3
Mac15,13, 24 GB, 8 CPU cores (4P+4E), 10 GPU cores and Metal 4
remains a separate reference from M2 Ultra. Run the default local
campaign on each target host after functional CI is qualified,
with stable power settings. Do not compare absolute timings across
hosts. No measured improvement or dispatch threshold is claimed.


### E6a3a matched local M3 and Xeon results (2026-12-30)

Both local archives were independently read and validated:

- M3: `ann-e6a2-packed-m3.tar.gz`, SHA-256
  `c03869e9eddf234ce0e032d39fb3be46c345e3fb8704883a4c5619ab8aec20d8`.
- Xeon: `ann-e6a2-packed-x86.tar(1).gz`, SHA-256
  `9c3ddcea473b758eaccf703649c05779e5b346580d9a0faf2784c7c3d7c7990d`.
  Its internal directory is named ann-e6a2-packed-m3, but the
  manifest, Linux executable path, CPU identity, compiler and AVX
  disassembly establish that this is the x86 campaign, not an M3 duplicate.

Both manifests identify checkout `3d467a3d536f7ee86f3365db53c2e6207254a52f`
(18/18 successful CI checks), the same five initialized matching
submodule pins, -O3 -DNDEBUG, and no global x86 ISA options.
M3 is AppleClang 21.0.0, arm64, NEON; Xeon W-2155 is Ubuntu GCC
13.3.0, CMake 3.28.3, x86_64, AVX+FMA. The executable SHA-256
recorded in each manifest is respectively
`bf5e9b31914a5cc64059b856bac2f59a5bc8e1cbfac51571784ddbf74e8fefec`
and `955bb1995e0b73103fe67506189460a5aaaa1b40748512e9d95a29caadc65fca`.
These executable identities are manifest records; the executable
binaries are not included. Both disassembly hashes were independently
recomputed and matched:
M3 `40be55b15c10fe83754ee78d594092fe12fb8e7e40e3da4d86a053a46f0fd582`,
Xeon `f291e5cd5183e11b749c651454f203633f4fc02a78e908063e960a629197c546`.

Each archive contains 868 completed launches (4 preflight, 864
measured), 54 shape/batch/panel combinations, four rounds, four modes.
All return codes are zero. Every CSV was checked against its command,
scope, timing distribution, samples, warmups, workers and scratch
size; every stderr against its candidate marker. The measured case
sets are complete without duplicates. There are 216 matched
full-layer direct/packed comparisons per host, excluding preflight
and first-panel diagnostic timings. Each launch provides seven-sample
summary statistics, not individual sample times.

Ratios below are medians of matched direct_time / packed_time within
the same host, case and round. Greater than one favors packing.
No absolute cross-host timing comparison is made.

| Batch | M3 median ratio | M3 packed wins | Xeon median ratio | Xeon packed wins |
|---|---:|---:|---:|---:|
| 1 | 0.4146 | 0/72 | 0.3397 | 0/72 |
| 16 | 0.6895 | 5/72 | 0.9189 | 17/72 |
| 64 | 0.7070 | 8/72 | 0.9971 | 34/72 |
| All | 0.6477 | 13/216 | 0.8875 | 51/216 |

M3: four of 54 case medians favor packed, but only two win all four
rounds (2 input / 1 output, batches 16 and 64: 1.225x and 1.232x).
The other two are within 0.6% of parity and have mixed results.
All four wide shapes (127x129, 128x128, 256x256, 512x512)
lose for every tested batch, panel and round. Their best batch-64
median ratios across tested panels are 0.695, 0.719, 0.666, 0.626.
M3 round medians are 0.6552, 0.6480, 0.6495, 0.6381.

Xeon: 13 of 54 case medians favor packed; ten cases win all four
rounds. The strongest wide-layer result is 512x512, where packing
wins consistently at batch 16 with panel widths 4 and 16 and
batch 64 with panel widths 4, 16 and 64.

| Inputs x outputs | Batch | Panel | Xeon median ratio | Wins |
|---|---:|---:|---:|---:|
| 4x64 | 64 | 64 | 1.1317 | 4/4 |
| 7x9 | 16 | 9 | 1.0327 | 4/4 |
| 7x9 | 64 | 9 | 1.1525 | 4/4 |
| 127x129 | 64 | 16 | 1.0129 | 4/4 |
| 128x128 | 64 | 16 | 1.0760 | 4/4 |
| 512x512 | 16 | 4 | 1.2853 | 4/4 |
| 512x512 | 16 | 16 | 1.2833 | 4/4 |
| 512x512 | 64 | 4 | 1.3788 | 4/4 |
| 512x512 | 64 | 16 | 1.2002 | 4/4 |
| 512x512 | 64 | 64 | 1.1425 | 4/4 |

At 512x512 batch 64 panel 4, separate timing medians are 7.234 ms
direct and 5.509 ms packed; paired ratios 1.2530, 1.4291, 1.3735,
1.3841. The 1.3788x median paired ratio is not the ratio of separate
medians. All 256x256 case medians are below parity. No batch-1 win.
Xeon round medians 0.8887, 0.8723, 0.8914, 0.8811.

Maximum packed scratch is 262144 bytes on each host. At batch 64,
panel 16, first-panel pack-only / compute-only median ratios at
128x128, 256x256, 512x512 are 1.18%, 1.14%, 0.98% (M3) and
4.67%, 4.47%, 4.20% (Xeon). These are diagnostic ratios, not a
full-layer decomposition; packing alone is not demonstrated to
explain the compute regression.

M3 disassembly identifies the packed NEON feature loop with fmla,
facge and finite-mask reduction/exception branch. Xeon actual packed
AVX symbol at 0x8180 has feature loop at 0x81e0: vbroadcastsd,
memory-operand vfmadd231pd (YMM), vandnpd, vcmple_oqpd,
vmovmskpd, compare with 0xf and exception branch before the
feature-loop back edge. Its scalar fringe also checks finiteness.
SIMD and intermediate checks are present in the measured executable
disassemblies; this does not prove a specific microarchitectural cause.

M3 hardware identity confirms Mac15,13, Z1JC000ENT/A, 24 GB, 4P+4E,
10 integrated GPU cores. AC power, 100% battery, lowpowermode 0 at
both endpoints; pmset reports no recorded thermal/performance warning,
not constant temperature or clock frequency. Metal 4 is maintainer
reported; the filtered profile omitted it. Xeon governor schedutil
before and after; power-supply field empty, no thermal series or
fixed-frequency evidence. The GPU identified by lspci is Quadro P1000
but GPU compute is not used in this campaign. Do not repeat either
baseline merely to obtain missing metadata.

Decision: keep E5 production dispatch on both hosts for now. Reject
the first packed NEON candidate for wide ARM64 layers. The first
AVX+FMA candidate is promising at large/batched shapes (especially
512x512), not a universal improvement. Do not extrapolate a threshold
from seven shapes or transfer thresholds across hosts. E6a3b will
investigate a register-blocked microtile with multiple independent
accumulators (output vectors and/or sample vectors), retaining the
bias-first increasing-feature FMA order and finite check at every
feature. One shared packed layout and arithmetic contract, bounded
scratch, no horizontal floating-point reduction or deferred checking.
Include an un-packed batch-blocked control if needed to separate
packing locality from independent-accumulator throughput. Compare
the new variant with both existing candidates in paired runs,
including original E5 full-layer work, tails and actual disassembly.
E6b remains gated on a justified candidate; E6c derives shape
selection only after evidence. No GPU backend or threading change.
No repeat of the unchanged E6a2 campaigns is required.


### E6a3b1 two-sample register-blocked packed microtile (2026-12-30)

Experimental private entry point `affine_panel_packed_pair` reuses the
existing feature-major panel, without extra packing or allocation.
NEON operates on two samples and four outputs, AVX/FMA on two samples
and eight outputs, using four independent vector accumulators.
A one-vector tile and scalar fringe handle remaining output rows;
portable builds use the existing scalar packed oracle for both samples.
The output spans are disjoint, with equal input widths. Each output
retains bias initialization and increasing-feature FMA order.
At each feature the finite masks of all active accumulators are ANDed
before the reduction and exception branch. This is a bitwise mask
operation, not a floating-point reduction or deferred validation.
Register blocking follows the Goto/BLIS microkernel decomposition,
with ANN-specific checked arithmetic. Existing candidates are retained
for comparison, and production dispatch is unchanged.

Tests cover bitwise comparison to scalar E5 for both samples, zero
dimensions, signed zeros, subnormals, mixed magnitudes, full and partial
tiles, output sentinels, dimension mismatch and intermediate overflow
in every output position of either sample. No timing or code-generation
claim is made before qualification. The next increment adapts the
benchmark and collector to compare direct, original packed and
register-blocked packed modes, including odd batch sizes and actual
disassembly, and repairs Metal metadata capture. Existing E6a2
archives are retained; no standalone repetition is required.


### E6a3b2 matched register-blocked benchmark (2026-12-30)

Parent `88ef9a51584ceb2216c7a101ab223406aa4cb1e8`: all 18 returned CI checks successful.
The existing benchmark now also exposes `packed-pair` and
`compute-pair`. Both packed variants share the same bounded panel,
packing routine, input data, sample-major output and scalar E5
bitwise verification outside timing. The paired mode computes two
samples per microtile and delegates an odd last sample to the
original packed candidate. Full-layer direct, packed and packed-pair
include all applicable computation and packing costs; the three
first-panel diagnostics remain separate. No dispatch change.

The collector retains the seven original shapes and three nominal
panel widths, adds batch 3 to batches 1, 16, 64, and defaults to six
rounds covering all six permutations of the full-layer triplet and
of the diagnostic triplet. Case traversal and triplet order alternate
between rounds. Clipping and deduplication yield 72 cases, 1296
full-layer and 1296 diagnostic launches plus six preflights per host.
All three full-layer variants have equal work repetitions for each
case; both compute diagnostics likewise share repetitions. The
two-round option remains exploratory. The preflight uses a 7x9
layer, batch 3, panel 9, so both a full microtile and fringe are
exercised on ARM64 and x86-64. The collector retains actual
disassembly and executable provenance and checks the six modes'
CSV settings and candidate identity. The macOS Metal metadata
allowlist is expanded and a text fallback retains only Metal support
lines, not raw system profiler output. Actual field capture remains
to be verified on the target machine.

Run only after E6a3b2 compile CI is green, locally on the M3 and
Xeon hosts, using fresh output directories. This is a new matched
campaign, not a standalone repeat of the original E6a2 baseline.
No timing in CI. Compare within each host and case/round;
the previous archives remain separate historical evidence.
No speedup or shape threshold is claimed until measured.


### E6a3c matched M3 and Xeon register-blocking evidence (2026-12-30)

Both local archives were read directly and validated programmatically.
Archive SHA-256 independently computed:
- M3 `ann-e6a3b2-m3.tar.gz`:
  `3d29f25759ca02f5e9e72d07c4c97fcf6d64d105c4bfb9b28787fa6be188aa97`.
- Xeon `ann-e6a3b2-x86.tar.gz`:
  `3f984cac24b16f1eb47bf65d647bdecabdc7bb2f80e3f1b7303e187c1c8f58a5`.

Both manifests record checkout `9195ccb26756069492b0b3ca129039adde91478e`, whose 18 returned CI
checks all succeeded, identical five dependency pins and collector
SHA-256 `636dd2fe40d148498e4fbee07f5e959c58da980212843f328b9ae657a4e661db`.
Release -O3 -DNDEBUG, one worker; M3 AppleClang 21.0.0, CMake 4.4.2,
arm64; Xeon W-2155 GCC 13.3.0, CMake 3.28.3, x86_64, no global ISA
flags. Manifest executable SHA-256 respectively
`a9e48b681c01c9c3c9ede14d8d14ee719368f7eaed774688435a04e3b91fbda9`
and `8216f3392f0d004ea467e164f5c0b807f8574b37c7f6a6af73d52db89666e83e`.
The actual binaries are not included; these are recorded identities,
not independently rehashed binaries. Disassembly SHA-256 values
were independently recomputed and match the manifests:
M3 `01cecb26613de14289da83c76ad4fea50106ae2d67f0b9743f97c620950636b6`,
Xeon `d52fb4631bae233c469df42be593a634776ce32beb317f0131043f24c46d95ff`.

Each archive contains 2598 completed launches, six preflights and
2592 measured, all return codes zero. Each CSV was checked against
its command, scope, repetition count, worker count, sample/warmup
count, scratch size and finite timing distribution; each stderr
against its architecture marker. Exactly 72 cases, six rounds and
six modes; no missing or duplicate measured cases. Seven-sample
summary timings, not raw individual sample durations, are available.
432 matched full-layer triplets per host. Ratios are computed within
the same host, case and round, then summarized by median; >1 favors
the denominator. No cross-host absolute time comparison.

| Host | Batch | Direct / old packed | Direct / packed-pair | Old packed / packed-pair | Compute-only / compute-pair | Pair wins vs direct |
|---|---:|---:|---:|---:|---:|---:|
| M3 | 1 | 0.4187 | 0.4189 | 1.0007 | 0.9993 | 0/108 |
| M3 | 3 | 0.5743 | 0.8792 | 1.5465 | 1.7551 | 14/108 |
| M3 | 16 | 0.6852 | 1.8150 | 2.6808 | 2.9652 | 103/108 |
| M3 | 64 | 0.7083 | 1.9628 | 2.8547 | 2.9754 | 108/108 |
| M3 | All | 0.6223 | 1.0191 | 1.5311 | 1.6682 | 225/432 |
| Xeon | 1 | 0.3215 | 0.3218 | 0.9984 | 0.9979 | 0/108 |
| Xeon | 3 | 0.5795 | 0.6885 | 1.1819 | 1.4040 | 3/108 |
| Xeon | 16 | 0.8764 | 1.3325 | 1.5639 | 1.7173 | 95/108 |
| Xeon | 64 | 0.9700 | 1.5380 | 1.6575 | 1.7061 | 96/108 |
| Xeon | All | 0.6683 | 0.7723 | 1.2421 | 1.4077 | 194/432 |

All 216 comparisons at batches 16 and 64 favor the register-blocked
candidate over the original packed candidate on each host.
All 144 wide-layer comparisons (four shapes, batches 16 and 64,
three panel widths, six rounds) favor the pair candidate over E5
on each host. Worst individual wide/batched ratio M3 1.24186,
Xeon 1.10145; medians 1.94844 and 1.54926, respectively.
36/72 M3 and 31/72 Xeon case medians win all six individual rounds.

| Inputs x outputs | M3 b16 | M3 b64 | Xeon b16 | Xeon b64 |
|---|---:|---:|---:|---:|
| 127x129 | 1.8006 | 1.9400 | 1.3309 | 1.5392 |
| 128x128 | 1.9288 | 2.0820 | 1.3389 | 1.5760 |
| 256x256 | 1.8795 | 2.0419 | 1.3622 | 1.5334 |
| 512x512 | 1.8621 | 2.0375 | 1.7337 | 1.8636 |

Shape medians include every panel width and round. Best individual
case medians: M3 128x128 b64 p4 2.1020x; Xeon 512x512 b64 p4
2.0275x. Maximum packed scratch remains 262144 bytes.
Batch 1 never beats E5; batch 3 generally loses despite improved
compute. Do not select by aggregate medians across batch sizes.
Neither the crossover between 3 and 16 nor arbitrary shapes are
qualified by these samples.

Actual disassembly M3 packed_pair_neon_impl at 0x10000766c,
feature loop 0x1000076c0: paired contiguous coefficient load,
two sample broadcasts, four fmla.2d, four facge.2d, three and.16b,
one uminv.4s, fmov and cbz to exception path before loop back edge.
Xeon packed_pair_avx_impl at 0x7920, loop 0x79a8--0x7a13:
two vbroadcastsd, four memory-operand vfmadd231pd (YMM), four
vandnpd and vcmple_oqpd, three vandpd, one vmovmskpd, comparison
with 0xf and branch to exception path. The compiler emits repeated
memory operands for coefficients on Xeon rather than necessarily
keeping a shared explicit weight register. Both loops preserve
per-feature finite-mask validation, with independent accumulators
and no floating-point horizontal reduction. These observations
do not isolate the microarchitectural contribution to speedup.

M3 profile confirms Mac15,13, Z1JC000ENT/A, 24 GB, 4P+4E,
10 integrated GPU cores. Metal Support: Metal 4 captured by the
new fallback. AC power, 100% battery, lowpowermode 0 at endpoints;
no recorded thermal/performance warning. Xeon governor schedutil
before and after, power_supply empty; Quadro P1000 recorded by
lspci, not used. Neither archive proves constant clocks/temperature.

Decision: E6a3 evidence supports E6b integration of the same
register-blocked packed candidate on both architectures for tested
wide batched workloads. No repeat of either E6a3b2 campaign needed.
E6b should use a shared layer/batch forward producer for inference
and training trace, retaining sample-major output, checked activation,
trace ownership and parameter-gradient/reverse sample order. Start
with explicit experimental selection rather than automatic production
dispatch. Reuse bounded caller-owned panel scratch across layers;
no permanent duplicate weights or separate production implementations.
E6c must derive shape dispatch from evidence (targeted crossover
measurements if needed), preserve E5 for single-sample/unqualified
shapes, and avoid arbitrary host-independent thresholds. E6d still
requires end-to-end fixed-work and training qualification, scratch
analysis and matched local performance. No GPU backend or threading
change; no claim of end-to-end speedup yet.


### E6b1 shared layer-batch forward infrastructure (2026-12-30)

Parent `cd02a0451aeb265d62f343025c907c4a91bca61c`: all 18 returned CI checks successful.
Private `src/batch_forward.hpp` provides the common layer-batch
producer and operation-local reusable panel workspace. The producer
takes sample-row accessors for inputs, affine destinations and
activated destinations, allowing untraced in-place activation or
separate trace slices without copying data into an additional batch
matrix. Existing activation arithmetic is supplied by the engine.
Explicit Direct and PackedPair experimental paths preserve ordered
checked FMA; the latter packs one bounded output panel at a time,
reuses it across two-sample microtiles and handles an odd last sample
with the original packed kernel. The workspace retains the largest
requested logical panel size across layers, independent of sample
count; actual vector capacity can exceed that logical size. It does
not cache parameters between operations. The caller owns all result
rows and discards them on failure. Dimension checks precede arithmetic.

Tests exercise direct and packed-pair against scalar E5 bitwise,
separate preactivation slices and in-place activation, zero/one/odd/even
batch sizes, unequal layer widths and incomplete panels, reuse of
one scratch workspace, invalid dimensions, zero panel limit and
overflow in an odd last sample. No new public API or production
dispatch change, and no benchmark execution in CI.

E6b2 will wire the experimental producer into inference with
operation-local hidden-layer batch storage. E6b3 will reuse it for
training traces while retaining the sample-major gradient accumulation
and reverse order. E5 remains the public default pending E6c/E6d.
No claim of engine speedup is made from the isolated affine evidence.


### E6b2 experimental layer-batch inference (2026-12-30)

Parent `7a80c609896af8d292d846915a00a1ab89108799`: all 18 returned CI checks successful.
Private `Detail::infer_batch_with_path` exposes the explicit Direct
(layer-major E5 arithmetic) and PackedPair experimental paths,
using the shared E6b1 producer. The public infer_batch remains
sample-major E5, providing an unchanged end-to-end control.
Inputs are validated before forward execution. Two alternating
contiguous hidden activation buffers are sized to batch times the
largest hidden width of each parity, with checked size multiplication.
Each active layer uses compact sample-major rows within its parity
buffer. The original inputs and returned output rows are endpoints;
no additional input copies or final output copy are needed. A
single-layer network needs neither hidden buffer. One panel workspace
is reused for every layer, and no parameters are retained between
operations. Existing activation evaluation is shared with E5.
Exceptions discard the operation-local buffers and result.

The logical scratch element count for a nonempty batch B is
B*(H0+H1) plus max_l(inputs_l*min(panel_rows,outputs_l)) for
PackedPair only, excluding vector capacity/allocator overhead,
caller inputs and returned results. Here H0 and H1 are the maximum
hidden output widths of alternating layer indices. This is a
deliberate increase over E5's single-row hidden scratch; E6c/E6d
must account for memory and performance, not merely affine speedup.
Empty batches return no rows without allocating hidden scratch.

Network-level tests compare both experimental paths bitwise against
public E5 inference for a single-layer model and a five-layer
variable-width model using all five activation kinds, with empty,
single, odd and batched inputs and several panel widths. Tests also
exercise late-layer overflow in an odd sample, invalid input width,
nonfinite input and zero packed panel limit. These are implemented
tests, pending CI qualification. No public API or default selection
has changed. E6b3 reuses the same layer producer for the existing
training trace ownership and unchanged reverse reduction order.
No local benchmark is requested at this point.


### E6b3 experimental training forward integration (2026-12-30)

Parent `c1a3929e6531e925f40027a4d3572ed3486ae558`: all 18 returned CI checks successful.
The existing sample-major ForwardTraceBatch is filled layer by layer
using the same forward_batch_layer producer as E6b2. The input,
preactivation and activation accessors refer directly to the caller
inputs and existing trace slices. No additional hidden batch buffers
are allocated. PackedPair uses a single reusable panel workspace,
released before the loss callback and reverse sweep. The baseline
sample-major path remains available, and both paths use the same
loss callback, checked reverse sweep, sample-order reduction and
optimizer update. The private TrainingAccess experiment entry
uses an operation-local path selector; no new public method,
persistent selector, session state or checkpoint field is introduced.
The public training call still selects E5.

Tests compare predictions and mean gradients bitwise with the
independent public inference/VJP control; end-to-end comparisons
cover MSE and BCE logits, SGD momentum and AdamW, weight decay,
nonuniform layer freezing, batch sizes 1/3/16 and three consecutive
steps. Loss, parameters and both moment buffers are compared
bitwise. Invalid inputs, empty batches and overflow in the odd
sample's input adjoint must leave checkpoint state unchanged.
Tests are implemented, not yet CI-qualified. E6c/E6d must use
the same integrated paths for matched local comparisons, including
the costs of trace layout, packing and optimizer updates.

### Architecture decisions for precision and optional accelerators (2026-12-30)

The maintainer requires the autonomous native CPU backend to remain
available on every supported platform regardless of optional Metal,
CUDA or NPU acceleration. Metal is conditionally built with the
Apple SDK/toolchain; Objective-C++ is confined to the implementation
and Metal Shading Language to kernels, keeping Apple types out of
public C++ headers. The preference for Objective-C++ over Metal-cpp
is to avoid an extra wrapper dependency, not a claimed performance
advantage. Detect runtime devices and capabilities, allow explicit
CPU selection even on accelerated hosts, reject unavailable explicit
accelerator requests, and permit automatic CPU selection only under
an automatic policy with compatible numerical semantics.

After the qualified FP64 CPU E6 baseline, introduce FP32 as a
first-class native CPU capability before Metal FP32. Keep the existing
E7-E12 CPU optimization/qualification obligations; coordinate the
precision milestone with them rather than abandoning any. Generalize
common algorithms, packed layout, forward and reverse, traces and
optimizers parametrically; specialize only legitimate hardware
primitives and tuned microtile/panel shapes. Keep public precision
selection separate from backend, storage and arithmetic/accumulation
formats. No implicit FP64-to-FP32 downgrade or double intermediate
masquerading as FP32 arithmetic. Establish precision-specific
finiteness/rounding contracts, conversions and tests. Preserve
canonical parameter semantics and explicit conversion boundaries,
especially for validated analysis of trained networks. No claim
that training in lower precision is recovered by later evaluation
in higher precision. The precise public API and checkpoint
representation require a later design gate.

FP32 can double SIMD lanes and halve numeric storage relative to
FP64; NEON 128-bit and AVX 256-bit candidates can use wider output
tiles at equal register count. This is potential, not a measured
speedup; cache/blocking and dispatch thresholds require independent
FP32 qualification. Benchmark CPU FP64 versus CPU FP32 separately
from CPU FP32 versus Metal FP32, with matched workloads and explicit
accuracy checks. Only then consider Metal FP16/BF16 and mixed
precision with explicit accumulation and optimizer/master-weight
formats. Do not assume support for any precision/device combination.
No FP64 Metal emulation is planned as a default solution.

Plan optional Apple Neural Engine inference via Core ML after the
Metal backend; treat device placement and numerical capabilities as
runtime-dependent, and do not claim ANE execution merely because
Core ML was selected. Initially qualify complete independent
inference workloads, including latency, throughput, accuracy and
energy, rather than splitting a single inference across GPU/NPU.
Later consider concurrent CPU/GPU/NPU workloads. The NPU is
complementary, not a replacement for the native CPU or programmable
GPU training. No performance estimates from nominal TOPS alone.
Local maintainer benchmarking only; CI remains functional qualification.
These are roadmap decisions, not implementation claims, and do not
interrupt the current E6 work.

#### Runtime-optional binary distribution contract (approved 2026-12-31)

Distribute one standard accelerator-capable binary package per qualified
OS/host architecture/ABI target, rather than requiring users to choose
separate CPU-only and GPU-enabled distributions. A package may contain
multiple shared libraries, private modules and compiled device-code
resources; a single monolithic executable is not required. The native
CPU engine is autonomous, always included, and usable without an
accelerator, its driver, or its development toolkit. CPU-only source
builds must still configure, compile and test without accelerator SDKs.
Build-time accelerator enablement and runtime accelerator availability
are separate concerns. Availability of a package for a particular OS
version, architecture or GPU family is contingent on actual qualification;
do not imply universal macOS Intel or Ubuntu ARM64 GPU support.

**macOS / Metal.** Use the Apple SDK on release build hosts, keep
Objective-C++ and Metal types private, and package precompiled Metal
libraries (metallib) or equivalent embedded compiled resources. No Xcode,
Metal compiler or additional SDK installation is required on the end-user
host. Use the system Metal framework and runtime device discovery; check
OS/API availability, device features, requested precision and successful
pipeline creation. Choose a deployment target and guard newer symbols
or isolate them in a lazily loaded module as needed so that optional
Metal support cannot prevent CPU startup on the supported OS baseline.
Do not assume the presence of a usable GPU or a specific Metal family.
Resource lookup must work in the installed package, independently of
the source/build tree and current working directory.

**Ubuntu / CUDA.** Prefer private lazy loading of the NVIDIA Driver API
(libcuda.so.1 via dlopen/dlsym or an equivalent isolated implementation).
Neither the CPU core, the public consumer link interface, nor the Python
extension may carry a mandatory CUDA/NVIDIA dynamic dependency that
prevents CPU-only startup. An optional accelerator module may depend on
GPU libraries provided its absence or load failure is contained and does
not break the CPU package. CUDA development tools are needed only on
the accelerator build host, not on the end-user host. Package compiled
device code (cubin/fatbin and, where useful, compatible PTX) for a
documented GPU/driver compatibility matrix; do not assume PTX JIT works
with every older driver. The NVIDIA driver remains a requirement for
actual CUDA execution and is supplied/installed separately, not bundled
as an Ariadne driver. Any optional user-space CUDA library must have its
redistribution terms, version and dependency closure checked; do not
impose a separate toolkit installation on CPU users or silently substitute
a different numerical backend. Prefer the Driver API alone where
practical; the exact private module/linkage design remains an
implementation gate, not a public API commitment.

**Selection and interoperability.** Discover capability at runtime,
distinguishing backend not built, module/driver absent, no supported
device, incompatible version, unsupported operation/precision and
initialization failure. Native CPU requests always remain independent of
accelerator initialization. Explicit Metal/CUDA requests fail clearly
when unavailable or incompatible; only an automatic selection policy
may select a compatible CPU alternative, without hidden precision
downgrade or masking a failed in-progress computation. Backend,
device, precision and operation capabilities are distinct. Automatic
selection need not prefer a GPU for small workloads. Preserve the same
availability/selection contract for C++ and Python and for downstream
Ariadne consumers; public headers and normal CPU link interfaces must
not expose vendor SDK types or require vendor SDK headers. Keep the
native CPU engine free of external CPU tensor runtimes. External GPU/NPU
support remains optional; any future Core ML/ANE packaging follows the
same CPU independence requirement.

**Release acceptance gate.** Test the same installed GPU-capable
package, not a separately compiled CPU-only substitute, in clean
supported environments: (1) no NVIDIA driver or toolkit on Ubuntu;
(2) driver present but no usable/compatible device; (3) supported GPU
and compatible driver, with no development toolkit; (4) macOS without
developer tools, including unsupported or unavailable GPU capability;
(5) forced CPU, explicit unavailable accelerator and compatible
automatic selection, including unsupported precision and operation.
Verify CPU inference/training and C++ consumer link plus Python import
and execution where bindings are distributed; verify actual GPU
execution and numerical qualification on capable hosts. Inspect
installed dependency closures (ELF DT_NEEDED/readelf or equivalent,
Mach-O load commands/otool and Python extension dependencies), verify
relocatable resource lookup and clean-machine execution, and test
graceful failures using injectable discovery where real hardware cases
are not available, without treating mocks as GPU qualification.
Document supported deployment targets, host ABI, GPU families,
minimum driver versions, required versus optional dependencies, and
package signing/redistribution requirements as applicable. Preserve
ordinary mandatory CPU CI on all platforms; optional GPU functional
qualification is separate and maintainer performance measurement
remains local.

Implementation follows the already approved FP64/FP32 and optional
accelerator roadmap; this acceptance contract does not interrupt E6d,
skip E7-E12, or advance Metal/CUDA development ahead of its gates.
No accelerator implementation or binary package is claimed by this
documentation decision.

Platform references for future implementation:
- Apple, MTLDevice: https://developer.apple.com/documentation/metal/mtldevice
- Apple, Metal libraries: https://developer.apple.com/documentation/metal/metal-libraries
- NVIDIA, CUDA platform (Driver API): https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html
- NVIDIA, CUDA compatibility: https://docs.nvidia.com/deploy/cuda-compatibility/latest/why-cuda-compatibility.html


### E6c1 integrated engine crossover benchmark (2026-12-30)

Parent `962878df97d302212f4d36534f18f943efd5598a`: all 18 returned CI checks successful.
Before selecting production dispatch thresholds, measure the E5
sample-major engine, E6 layer-major Direct and E6 PackedPair in the
actual inference and training paths. The original benchmark_engine
CLI and CSV format remain compatible; explicit --forward-path
e5/direct/packed-pair and --panel-rows select an experimental path
for infer_batch or train_step only. Each explicit experiment computes
an independent E5 oracle outside timing and verifies predictions
or loss, parameters and both moment buffers bitwise after each
trial. Timing includes operation-local scratch and packing; training
includes reverse and optimizer costs. The process peak RSS includes
oracle/verification allocations and is not an isolated scratch
measurement. Production dispatch remains E5.

The local run_engine_crossover.py collector compares four modes:
E5, layer-major Direct, PackedPair panel 16 and PackedPair panel 64.
It uses the six existing controller/stress shapes, batches
1/3/4/8/12/16/32/64/128/256 (stress capped at 64),
inference and train_step: 116 cases, four balanced process orders,
seven trials and two warmups per run, 1856 measured processes and
eight preflight processes per host. Four additional rounds can be
requested for noise investigation. Comparisons are paired within
host, case and round. Record the Release build, SHA, dependency pins,
executable and compilation hashes, actual GPU/CPU hardware and
energy conditions using the existing collector utilities, all raw
CSV/stderr and run status. No measurements in CI. The two panel
sizes are selected from E6a3 evidence; this is a targeted integrated
screen, not exhaustive shape or panel qualification. Do not infer
a per-layer universal threshold directly from whole-network timings.
Where necessary use focused boundary/mixed-layer measurements before
enabling production dispatch. No repeat of E6a2/E6a3 campaigns.

Local invocation after this increment is published and built:

    cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build build-release --target benchmark_engine --parallel
    python3 benchmarks/run_engine_crossover.py --build-dir build-release --output e6c-crossover

Use a fresh output directory and clean checkout on each host.
Keep M3 and Xeon results separate; no cross-host speedup comparisons.
The collector captures stdout and stderr separately. No production
policy is chosen until the integrated measurements are reviewed.


### E6c2 integrated crossover evidence (2026-12-30)

Parent `437eb606525b2a5b0735e882223b94fdc62ea91d`: all 18 returned CI checks successful.
Both maintainer archives are complete, each with 1864 unique
successful runs (8 preflight, 1856 measured), 116 cases and 464
matched four-mode process blocks. All raw CSV rows were checked
against the manifest, case dimensions, parameter counts, seed 42,
sample/warmup counts, one worker, finite positive timings and
stderr path/panel/RSS markers. No failed run or missing pair.
Both report the same source SHA above and five matching dependency
pins, Release -O3 -DNDEBUG, and collector SHA-256
`e452f06a8851a28c33dc6f98b8c4924cc0cf7b5067874070a01e480d82fc4d31`.
Archive SHA-256:
- M3: `55802fac1c68c1074ce684e217f0f52f765f5417e2d4c173f98a80e37eaf283a`.
- Xeon: `98d448049fb9f97579a04f85e95af0673c513436e862ac21b29e9b43bf01144a`.

Executable hashes reported by the collectors:
M3 `9950859b246a601821cc55e74a5f02ffd7c6a63ffa6b0ecfe14bfd11d801d59b`;
Xeon `d21f99b809c324d5356eed238e2667645ec00cf4043fdcfb3f52a99408eab2aa`.
The actual executable bytes and per-trial raw timings are not in
the archives; hashes are manifest-reported, not independently
recomputed, and only the recorded summary distributions are
available. Successful benchmark execution includes the implemented
out-of-timing E5 bitwise oracle checks. M3 Mac15,13, 24 GB,
4P+4E, integrated GPU 10 cores, Metal 4; Apple clang 21,
AC, 100% battery, Low Power Mode off at both endpoints, no
reported thermal/performance warning. Xeon W-2155, GCC 13.3,
schedutil at both endpoints, Quadro P1000 recorded but unused.
These are independent single-worker CPU campaigns, not a
cross-machine speed comparison. Constant clock or thermal
conditions are not demonstrated.

Speedup below is E5 median time divided by candidate median time
within the same host/case/round; entries summarize those ratios,
not ratios of separately pooled medians. A win is strictly >1.
All 232 paired observations per host and operation:

| Host | Operation | Direct median / wins | Packed16 median / wins | Packed64 median / wins |
|---|---|---:|---:|---:|
| M3 | Inference | 1.00562 / 145 | 1.56949 / 184 | 1.50733 / 179 |
| M3 | Train step | 1.00302 / 137 | 1.13838 / 187 | 1.13699 / 176 |
| Xeon | Inference | 1.01153 / 152 | 1.26135 / 185 | 1.17244 / 164 |
| Xeon | Train step | 1.00631 / 169 | 1.05025 / 178 | 1.03412 / 157 |

Packed16 by batch region (median ratio, strict wins):

| Host | Operation | B=1 (24) | B=3 (24) | B=4 (24) | Tested B>=8 (160) |
|---|---|---:|---:|---:|---:|
| M3 | Inference | 0.46002, 0 | 0.88184, 4 | 1.27866, 20 | 1.70672, 160 |
| M3 | Train step | 0.89513, 0 | 0.96880, 5 | 1.04387, 22 | 1.17189, 160 |
| Xeon | Inference | 0.53489, 0 | 0.94630, 1 | 1.11490, 24 | 1.36270, 160 |
| Xeon | Train step | 0.97248, 0 | 0.98840, 5 | 1.00422, 14 | 1.07890, 159 |

At tested B>=8, Packed16 wins 639/640 across the two hosts and
operations. Minimum paired ratios: M3 infer 1.08824, train
1.02273; Xeon infer 1.03419, train 0.91632. The sole loss is
Xeon multidimensional B64 train round 3: E5 12338204 ns,
Direct 12197380, Packed16 13464971, Packed64 13602062.
Other Packed16 rounds at that case give approximately
1.4083, 1.0922, 1.1233; retain the losing round, do not assume
a cause or discard it. Packed64 also loses that round. Best
case-level four-round medians for Packed16 or Packed64:
M3 inference 1.95392 (stress B64 P16), train 1.26935
(quadrotor B256 P64); Xeon inference 1.81118 (stress B64 P16),
train 1.17477 (multidimensional B256 P16).

At B>=8 the median Packed64/Packed16 time ratio is 1.00476
(M3 inference), 1.00167 (M3 train), 1.08160 (Xeon inference),
1.01851 (Xeon train). Packed16 wins respectively 92, 89,
133, 130 of 160 observations. Choose panel 16 as the conservative
candidate: close to panel 64 on M3, more robust on Xeon, with
fourfold smaller maximum panel scratch at equal width >=64
(e.g. 64 KiB vs 256 KiB for 512 inputs). Process RSS includes
oracle/verification allocations, allocator/page effects; it is
not proof of scratch allocation cost. Logical inference scratch
and trace ownership remain as documented in E6b2/E6b3.

Decision: E5 remains the preferred small-batch path. Layer-major
Direct alone gives little overall benefit (around 0.3–1.2% median),
so do not adopt it as an unconditional production replacement.
The shared PackedPair P16 engine is justified for the tested
B>=8 region and is the candidate for E6c3, with separate
inference and training evidence. B4 is promising for many
shapes, but not robust across both operations/hosts; no premature
activation at B4. B2/5/6/7 and odd batches above 3 were not
measured here; whole-network uniform-hidden-width controller
results do not justify extrapolation to all rectangular, shallow,
mixed-width or much larger networks, other CPUs or FP32.

E6c3 should implement a common explicit shape/capability policy
with conservative E5 fallback and testable path selection,
not name-based controller dispatch or duplicated inference/training
kernels. Use targeted boundary/rectangular/mixed-layer evidence
where necessary to qualify a generalizable policy and bounded
scratch; investigate the Xeon training outlier as part of the
focused validation rather than discarding it. Keep a fixed E5
benchmark control even after enabling automatic dispatch.
E6d must still qualify production dispatch against E5/E3 with
matched fixed work, training epochs/time-to-target and memory.
No repeat of the complete E6c2 or prior E6a campaigns is required.
Production selection has not changed in this evidence-only increment.


### E6c3a shared experimental dispatch policy (2026-12-30)

Parent `7260ebb2ff2564d6965bb85b89b1257ff940a3a2`: all 18 returned CI checks successful.
One private candidate_packed_panel_rows policy selects either E5
sample-major or E6 PackedPair P16 for inference and training.
The candidate is intentionally not the public production default.
Require actual NEON or AVX/FMA availability, even batch 8..256,
three or four total dense layers, network input 2..64, each hidden
width 32..512, output 1..16, and batch <=64 if any hidden width
exceeds 256. The logical hidden scratch limit is 131072 binary64
elements (1 MiB); panel scratch is at most 8192 elements (64 KiB).
The hidden scratch bound is redundant under the current geometric
limits but explicit for future policy changes. These are conservative
engineering bounds inspired by E6c2, not proof of speedup at every
intermediate dimension, activation, batch size or CPU with the same
ISA. Odd batches and configurations outside the envelope fall back
to E5. No name-based selection or per-operation duplicate kernel.
The policy uses the same workspace bound for inference and training.

Fixed private sample-major inference/training controls remain
available independently of the public default. The existing engine
benchmark adds --forward-path candidate and reports
candidate_panel_rows (0 for E5). Explicit e5 and all benchmark
oracles now use the fixed sample-major controls; the old default
benchmark CLI still uses public execution. Candidate selection and
scratch allocation are included in timed execution.
Tests exercise SIMD-disabled selection, small/odd/large batches,
input/output and hidden-width boundaries, shallow/deep networks
and mixed-width layers. Compare candidate inference bitwise with
fixed E5 and alternate eligible/ineligible training batches on an
evolving snapshot, checking loss, parameters and optimizer moments
bitwise. Tests are implemented, CI pending.
Before enabling production selection, obtain focused local evidence
for representative mixed/rectangular geometries, boundary batches,
and the Xeon B64 training outlier; do not repeat the full E6c2
campaign. The public default remains E5 until that evidence is
reviewed. E6d still requires matched end-to-end fixed work, epochs,
time-to-target and memory qualification.


### E6c3b focused dispatch validation campaign (2026-12-31)

E6c3a development commit `b43b1fc42fd3907919a5cdc9de88a92049d62e19`
is published. At preparation of this increment, the effective main
had 17 successful CI checks, one in progress and no known failures.
Qualification remains pending until all checks succeed.

Extend benchmark_engine with explicitly selected geometries only:
mixed-odd (7 -> 33 -> 65 -> 9), mixed-rect (12 -> 129 -> 63 ->
255 -> 8), mixed-wide (64 -> 512 -> 32 -> 257 -> 16),
narrow-boundary (7 -> 31 -> 65 -> 9), shallow (64 -> 128 -> 16).
The original six default workload shapes and their topology remain
unchanged. Hidden activations are tanh and output is identity.
No production dispatch or numerical algorithm changes.

The existing run_engine_crossover.py --focused option selects
24 shape/batch combinations, both infer_batch and train_step:
48 cases, four modes (E5, layer-major Direct, PackedPair P16,
and candidate), four balanced process orders, seven timed samples
and two warmups per run. Total 768 measured processes plus eight
preflight per host (776). The original full campaign remains the
default, but need not be repeated. Compare candidate against E5
and explicit PackedPair in the same case/round; validate the
candidate panel decision and actual SIMD availability in stderr,
as well as the existing bitwise E5 oracle, timing distribution,
identity and peak RSS checks. The measured candidate path includes
the selection cost. Candidate fallback cases also have explicit
packed timings for investigating potential future extensions.
The focused campaign requires a NEON or AVX/FMA host; it is not
a portable CPU performance qualification.

Case/batch matrix (candidate selects zero on ineligible cases):
- mixed-odd: 7, 8, 9, 10, 16, 256;
- mixed-rect: 8, 10, 64, 256;
- mixed-wide: 8, 64, 66;
- narrow-boundary: 8, 64;
- shallow: 8, 64;
- pendulum: 5, 6, 7, 9, 10, 14;
- multidimensional: 64 (revisit earlier isolated Xeon regression).

The campaign is a targeted validation, not exhaustive coverage of
all geometries, activations or processors in the candidate envelope.
Do not declare production speedup before examining paired local
results, including fallback overhead and adverse rounds. If evidence
does not support the candidate region, narrow or revise the shared
policy before activation. E6d remains required.

Maintainer-only Release commands (from clean repo root):

    cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build build-release --target benchmark_engine --parallel
    python3 benchmarks/run_engine_crossover.py --focused --build-dir build-release --output e6c3b-focused

Use fresh output directories and separate M3/Xeon archives.
The collector records source and build identity, hardware and
energy conditions. CI is functional qualification only.


### E6c3c focused dispatch evidence (2026-12-31)

Measured parent `b68bcfbbd6beef04edef607f0bf0461b468d9c7a`: all 18 returned CI checks successful.
Both maintainer archives are complete (776 distinct successful processes
each, eight preflight and 768 measured, 48 cases and 192 matched
four-mode blocks per host). Independently checked CSV/manifest agreement,
parameter counts, seed 42, one worker, sample/warmup counts, finite
timing summaries, balanced process orders, RSS, path/panel markers,
and SIMD availability and expected panel on every candidate run.
Successful benchmark exits include the implemented bitwise E5 oracles
(inference, loss, parameters and optimizer moments). No excluded rounds.
Both report the measured parent, matching five dependency SHAs,
Release -O3 -DNDEBUG, and collector SHA-256
`2fc51a78f3885190d4897e43d87da4616735428803ce642d284ca5dc3ba1e790`.
Archive SHA-256:
- M3: `fa90688a9ddd954d88a74fb538cf5377cba59f661b6e20cbbeeb85200acde4ed`.
- Xeon: `0b298fddcff388696e7178532f63693cfa727b0947719c489e648ffda7d0272f`.

Manifest-reported executable SHA-256:
- M3: `1f4d7c2166a7aa7f2bb05c87f2dd146194ccd025391f2fc3145c62ddb642d463`.
- Xeon: `298cf282abbab5423b20f5fa7831c9d99dd10fa19e3f65f5d4d5287902920885`.

M3 Mac15,13, 24 GB, 4P+4E, integrated 10-core GPU, Metal 4,
Apple clang 21, AC, battery 100%, Low Power Mode off, no reported
thermal/performance warning at both endpoints. Xeon W-2155,
GCC 13.3, schedutil at both endpoints. CPU-only single-worker
comparisons within each host. Neither fixed clocks nor constant
thermal conditions are established; executable bytes and individual
trial timings are absent, so hashes and timing distributions are
manifest-reported, not independently reconstructed.

Speedups are paired E5/candidate median-time ratios, summarized across
rounds, not ratios of pooled times. Strict wins count ratios >1.

| Host | Operation | Eligible median [min,max], wins | Fallback median [min,max], wins | Eligible explicit P16 median |
|---|---|---|---|---|
| M3 | Inference | 1.5605 [1.1440,1.9157], 52/52 | 1.0000 [0.9024,1.0717], 22/44 | 1.5446 |
| M3 | Train step | 1.1528 [1.0046,1.2805], 52/52 | 1.0032 [0.9296,1.0780], 24/44 | 1.1516 |
| Xeon | Inference | 1.2539 [1.0922,1.6400], 52/52 | 0.9991 [0.9634,1.0790], 20/44 | 1.2534 |
| Xeon | Train step | 1.0635 [1.0033,1.1580], 52/52 | 1.0005 [0.9243,1.0595], 23/44 | 1.0649 |

All 208 eligible candidate observations win. The eligible paired
explicit-P16/candidate median ratios are 0.9957, 1.0008, 1.0010,
1.0014 respectively: no material median dispatch penalty observed.
Fallback is near parity in aggregate, not a proof of zero per-case
overhead; retain all adverse rounds. Eligible median candidate-minus-E5
process RSS is +80 KiB/+32 KiB on M3 (inference/training) and 0/0
on Xeon; maximum observed increases 688/144 KiB and 160/172 KiB
respectively. Process RSS is not a direct measurement of scratch
or allocation count; E6d memory qualification remains required.

The earlier isolated Xeon multidimensional B64 training regression
did not recur. Four matched candidate ratios range 1.0693..1.1450
(median 1.1148), explicit P16 1.0949..1.1337 (median 1.1173).
E5 times vary from 11.94 to 15.26 ms in these four rounds.
This supports the candidate; it neither explains nor invalidates
the earlier losing round.

Conservative fallback leaves additional opportunity. Below are
case-level four-round medians for explicitly forced P16 versus E5
(inference / training), not automatic dispatch:

| Excluded geometry | B | M3 | Xeon |
|---|---:|---|---|
| shallow | 8 | 1.6052 / 1.1286 | 1.2913 / 1.0651 |
| shallow | 64 | 1.8954 / 1.2689 | 1.4794 / 1.1473 |
| narrow-boundary | 64 | 1.4925 / 1.1961 | 1.2159 / 1.0679 |
| mixed-wide | 66 | 1.8158 / 1.2483 | 1.4103 / 1.1241 |
| pendulum | 6 | 1.1881 / 1.0168 | 1.0415 / 1.0238 |
| mixed-odd | 9 | 1.2424 / 1.0649 | 1.0817 / 1.0286 |

Shallow B64 Xeon training has one losing forced-P16 round
(0.8961); odd and small batches also exhibit some adverse rounds.
Do not generalize from these points to all shallow networks,
arbitrary narrow widths, odd batches or larger workspace. In
particular the B66 result does not by itself establish the safety
or profitability of removing the width/batch guard throughout its
range. Record the extension opportunity separately from validation
of the existing conservative candidate.

Decision: E6c3b local evidence supports the current unchanged shared
dispatch envelope on these two hosts; no narrowing is indicated.
Proceed to production-dispatch integration with fixed E5 controls
and E6d matched fixed-work, training epochs/time-to-target and
memory qualification; do not claim E6d or a universal speedup yet.
Consider a focused extension of the envelope (especially two-layer
networks) separately, without duplicating kernels or making the
current qualification depend on that extension. This evidence-only
increment does not change public execution or numerical algorithms.


### E6c3d shared production dispatch integration (2026-12-31)

Parent `169a22ed812c2495cb6c1b44912d924855f3f665`: at preparation, 17 of 18 returned CI checks
were successful and the remaining AddressSanitizer/UBSan check was
in progress; no known failure. This is a functional integration
increment, not a performance measurement.

The public native CPU `infer_batch` entry point now uses the shared
E6c candidate policy. `NeuralExecutionSession::infer_batch` therefore
inherits the same automatic selection. Public
`NeuralTrainingSession::train_batch` selects the identical policy
and feeds the existing traced layer-batch producer; `loss_batch`
uses dispatched batch inference. The current policy selects PackedPair
P16 only with NEON or runtime AVX+FMA, even batch 8..256, three or four
total dense layers, input dimension 2..64, each hidden width 32..512,
output dimension at most 16, batch at most 64 when a hidden width
exceeds 256, and the existing 1 MiB logical hidden-workspace bound.
All other cases retain sample-major E5. There is no public selector,
per-operation duplicate kernel, new numerical algorithm, or change
to single-sample inference and derivative operations.

Fixed E5 controls remain independent of the public default:
`Detail::infer_batch_sample_major` and
`TrainingAccess::train_batch_sample_major`. The benchmark's explicit
candidate mode now calls the public inference/training APIs, while
the E5 mode remains forced sample-major. Functional tests compare the
public path bitwise with E5 on alternating eligible/ineligible
batches, including training parameters and optimizer moments.

The E6c3b M3/Xeon evidence supports enabling this conservative
envelope, but no new performance claim is made by this integration.
The E6d gate remains mandatory: matched E5/automatic fixed-work
inference and training, fixed epochs, time-to-target and memory.
Extend the fixed E5 benchmark controls to epoch/time-to-target
workloads before that campaign; ensure validation-loss evaluation
uses the matching path in both arms. All performance measurements
remain maintainer-local, never CI.


### E6d1 matched E3/E5/automatic-dispatch qualification harness (2026-12-31)

Parent 49b01a37a486accb426aabf57eae0718de873dd8: all 18 returned CI checks successful. E6c3d
production batch dispatch is functionally qualified; this increment
prepares, but does not execute, the maintainer-local performance gate.

Add a fixed sample-major validation-loss entry point beside the
existing fixed E5 training control. The engine benchmark accepts
--forward-path e5 or candidate for train_epochs and time_to_target;
E5 forces sample-major for every training batch and held-out validation
evaluation, while candidate uses the public automatic dispatch for
both. The CLI rejects experimental Direct and explicit PackedPair
paths for epoch workloads. Candidate validation panel selection is
recorded independently because the held-out batch size differs from
the training batch. Add a five-epoch functional test over an evolving
AdamW session, including eligible full batches and an odd E5 fallback
tail, checking loss, validation loss, parameters and both optimizer
moments bitwise after every epoch.

Add benchmarks/run_engine_dispatch.py, a maintainer-only matched
three-arm collector: E3 reference at
54140748c435c0c85250be990f59247a9e08d11d, forced E5 and public
candidate from the same current checkout. Fixed-work inference and
one-step training cover eligible and fallback cases. Fixed-epoch
training covers four representative topologies; time-to-target uses
the established pendulum held-out workload. The epoch datasets are
multiples of batch size. The collector records both build identities,
submodule pins, compiler/configuration, executable and collector
hashes, host/energy conditions, every CSV/stderr, paired timings and
process peak RSS. Three cyclic process orders balance launch position.
E5 and candidate must have identical initial/final held-out losses,
completed epochs, steps and target status; target censoring is retained
and cannot be presented as a successful time-to-target result. E3
remains a performance reference, not a bitwise oracle for the new path.

The local campaign is deliberately separate from CI. It does not
introduce performance thresholds or claim speedup before M3 and Xeon
archives are inspected. Compare only within each host. RSS is a
process high-water mark, not isolated scratch/allocation accounting.
The next gate is to run and analyze the campaign on the M3 and Xeon,
retain every adverse observation, then decide whether E6d qualifies
the production dispatch or requires further work.


### E6d2 matched engine evidence: M3 and Xeon (2026-12-31)

The E6d1 collector completed on both maintainer hosts: 19 cases,
three modes and three rounds, 171 successful processes and 57
matched E3/E5/candidate blocks per host. Independently inspected every
CSV and stderr file against the manifest, case/seed/batch identity,
mode and candidate panel markers. No missing or failed process,
case mismatch or path/panel mismatch was found. All 15 epoch/target
blocks per host have exact E5/candidate equality for completed
epochs, optimizer steps, initial/final validation-loss strings and
target status. All three target rounds on each host reached the
0.001 held-out loss target in three epochs (48 updates).

Archives and provenance:
- M3 MacBook Air Mac15,13, Apple M3, 4P+4E, 24 GB, Metal 4,
  macOS 27.2.1, Apple clang 21, CMake 4.4.2, AC power, battery
  100%, Low Power Mode off; no reported thermal/performance warning.
  Archive SHA-256:
  `8936b70332f2e769a607c097e3bbaf240b9564a939dfbf81b9c2eed87c2ee8d7`.
- Xeon W-2155, 10 cores / 20 logical CPUs, AVX2/FMA, Quadro P1000
  present but not used, Ubuntu 24.04, GCC 13.3, CMake 3.28.3,
  schedutil governor. Archive SHA-256:
  `e5ef870af76a1c6e637035636f1a0ceaa4738789fe868b02c80ecb4aa8c6f564`.
- Both use E3 `54140748c435c0c85250be990f59247a9e08d11d` and
  E5/candidate `7ce44c2d06c7ea4d544ca9cb3d46d514c8e89a13`.
  E5 and candidate executable hashes match within each host.
  Collector SHA-256:
  `54d4431f4d38bc2f9f0e72b4f2ecd746689a1aea131cbdde2bb26397972bc1d9`.
  M3 and Xeon results are not compared by absolute time.

Paired E5/candidate ratios are medians of the per-process median
measurements; >1 favors the automatic candidate:

| Host | Workload | Median E5/candidate | Wins |
|---|---|---:|---:|
| M3 | Fixed batch inference | 1.7317x | 19/21 |
| M3 | One-step training | 1.2307x | 20/21 |
| M3 | Fixed-work combined | 1.2406x | 39/42 |
| M3 | Five-epoch training | 1.2391x | 12/12 |
| M3 | Time-to-target | 1.1421x | 3/3 |
| Xeon | Fixed batch inference | 1.2379x | 18/21 |
| Xeon | One-step training | 1.1026x | 16/21 |
| Xeon | Fixed-work combined | 1.1116x | 34/42 |
| Xeon | Five-epoch training | 1.1122x | 11/12 |
| Xeon | Time-to-target | 1.0461x | 3/3 |

E3/E5 fixed-work median ratios are 2.1576x (M3) and 3.6041x
(Xeon), with 42/42 wins on each host. Five-epoch medians are
1.9555x and 3.7727x respectively; time-to-target medians are
1.6358x and 2.5782x. These compare the historical E3 reference
with E5, not the incremental E6 dispatch.

M3 evidence is consistently favorable: every epoch and target
comparison wins, and the weakest fixed-work observations are the
small/fallback batches near parity. The Xeon result is positive in
aggregate, but has material adverse observations that must not be
hidden by aggregation. In particular multidimensional B64 one-step
training has E5/candidate ratios 1.1313, 0.9519 and 0.8697 across
the three rounds (median 0.9519); the third candidate process has
a broad timing distribution (10.93--13.98 ms) against E5
11.38--12.20 ms. Pendulum B7 fallback is near parity/slightly
negative, and cartpole B64 epochs has one 0.9254 round followed
by two wins. The Xeon fixed-work result is therefore not a clean
universal win, even though its multi-epoch and target workloads
favor E6 in aggregate.

Process peak RSS candidate-minus-E5 median is +32 KiB combined
fixed-work on M3 and 0 KiB on Xeon; epoch medians are +90 KiB
and 0 KiB respectively. Observed ranges are materially wider
(M3 epochs -1.42 to +4.24 MiB; Xeon epochs -40 KiB to 0).
These are separate-process process high-water marks, not direct
scratch/allocation measurements; do not infer zero allocation
overhead from a zero median.

Decision: E6d demonstrates meaningful end-to-end gains on M3 and
positive but less uniform gains on Xeon. Do not yet close E6d or
claim a host-independent performance qualification. Keep the
current conservative dispatch enabled while running a focused
six-round Xeon retest of multidimensional B64 train_step and
cartpole B64 train_epochs, with all three modes and balanced
orders, retaining raw per-process distributions. If the Xeon
multidimensional regression recurs, diagnose the training path
and its workspace/cache effects before considering any policy
change; do not narrow the shared policy based on one noisy round.
The current collector's full campaign is complete; this focused
follow-up needs an explicitly scoped collector mode or a documented
manual invocation and equivalent identity/manifest checks.

The E6d1 commit initially exposed a Clang/AppleClang
-Wsign-conversion error in the new multi-epoch test's iterator
arithmetic. Fix commit `3c630f40e546ba2fbd150fffdff6073094374cd4`
converts the size_t offsets explicitly to vector::difference_type.
That corrective commit is intentionally not a design-journal entry.
At the time this evidence entry was prepared, its 18 CI checks were
still running; qualification is pending their completion.


### E6d3 Xeon focused regression retest harness (2026-12-31)

Parent `6a8f9ed741b9b08de1d68277016b818ca02c55ae`: E6d2 archive hashes and raw files were independently
rechecked. Each archive contains 171 successful processes, 57 paired
blocks and 19 cases; manifest build identities and executable hashes
match the E6d1 report. The Xeon multidimensional B64 train-step ratios
remain 1.1313, 0.9519 and 0.8697, while cartpole B64 five-epoch
training ratios are 0.9254, 1.1034 and 1.1090. The evidence supports
a targeted retest rather than a policy change.

Extend `run_engine_dispatch.py` with `--focused-xeon`, restricted
to Linux x86-64 and an identified Intel Xeon W-2155. It runs only
multidimensional B64 `train_step` and cartpole B64 `train_epochs`
(five epochs, 1024 training samples), across E3, fixed E5 and public
automatic candidate. Six rounds execute all six permutations of the
three process launch positions, balancing each mode in every position.
The resulting 36 processes provide six observations per mode per case
and preserve individual timing distributions, process RSS, host/energy
conditions, executable/build identity and all stderr/CSV evidence.
The collector asserts the order balance and checks the E5/candidate
training trajectory bitwise. No new kernel, production policy change,
or CI performance job is introduced.

Correct the collector's paired summary semantics at the same time:
fixed-epoch E3/E5 and E5/candidate elapsed ratios are valid fixed-work
comparisons; only a time-to-target comparison is censored when either
arm fails to reach the target. Preserve raw elapsed ratios regardless.
The full E6d collector remains three rounds by default; the focused
Xeon mode defaults to six and rejects a different count.

Next: execute the focused campaign locally on the W-2155, inspect all
six observations per mode and both timing distributions, then decide
whether to add phase-level training instrumentation. Until then retain
the current shared production dispatch. No performance campaign runs
in CI.


### E6d3b focused Xeon regression retest evidence (2026-12-31)

Archive `ann-e6d-xeon-focused.tar.gz`, SHA-256
`397d5a5930044ab17a7e81cbc803a55c8fb89dad0644626e22a7bf9e0510a2dc`.
Collector SHA-256:
`d5d1a19d202ccc1bfa64b40f67038b43532d3cf481a5d48007f5a5d2305f5d36`.
Manifest declares `campaign_complete=true`, six rounds, 36/36
successful processes, 12 complete E3/E5/candidate paired blocks, and
no excluded or failed run. Independently checked every CSV/stderr,
all 36 mode/case/round identities, all candidate panel/SIMD markers,
and all six process-order permutations for both cases. E5 and candidate
use the same measured Release executable SHA-256
`2ff5032ca6f2f9c54cc9e5800899dc5e84a06b215fd705728e382a4e967cbb22`;
E3 is pinned to `54140748c435c0c85250be990f59247a9e08d11d` with
executable SHA-256
`03758d82cae63b0de8019ba95b702b00d8f480187068ef61154cb7813fa0e1cd`.
All use GCC 13.3, CMake 3.28.3 and Release. The current E5/candidate
checkout is `b732255beaea8048d8eeedcfc91071810354a6bf`, whose 18 CI
checks passed.

Host: Intel Xeon W-2155, 10 cores / 20 logical CPUs, AVX2/FMA,
13.8 MiB L3, Ubuntu 24.04, schedutil governor. Quadro P1000 is
present but unused; these are CPU-only runs. The collector did not
identify a power source (`power_supply` empty), and no frequency
or thermal trace was captured. Do not infer fixed clock or power
conditions.

Paired E5/candidate median-time ratios, >1 favoring candidate:

| Workload | Six ratios by round | Median | Wins |
|---|---|---:|---:|
| Multidimensional B64 train_step | 1.3467, 1.1034, 1.1301, 0.9443, 1.1169, 0.9552 | 1.1101x | 4/6 |
| Cartpole B64 five epochs | 1.1303, 0.9529, 1.1593, 1.1344, 1.1396, 1.1517 | 1.1370x | 5/6 |

For multidimensional training, candidate per-process medians in
rounds 4 and 6 are 12.4947 ms and 12.4246 ms versus E5 11.7982 ms
and 11.8685 ms; the corresponding candidate ranges are 10.8922–13.4230
ms and 10.7667–13.3430 ms, wider than the other four candidate rounds
(10.7729–10.8727 ms medians). The earlier full E6d campaign's
0.8697x worst round did not recur; the two focused losses are milder
(0.9443x and 0.9552x), but the intermittent regression remains.
Cartpole has one conspicuous candidate outlier in round 2: median
41.3353 ms, range 35.1611–42.3449 ms, while E5 median is 39.3884 ms
with range 39.2147–39.8941 ms. The other five candidate epoch medians
are 34.5744–35.0149 ms against E5 39.5206–40.1577 ms.

E3/E5 median ratios are 3.9772x for multidimensional training and
3.3124x for cartpole epochs. E5/candidate epoch validation records
match exactly in all six rounds: initial/final validation loss,
five completed epochs, 80 updates and fixed-work status. The E3
validation records also match. Median candidate-minus-E5 process
peak RSS is +6 KiB for multidimensional training (range -152 KiB
to +124 KiB) and 0 for cartpole epochs. RSS remains a process
high-water mark, not direct scratch/allocation accounting.

The archive contains per-process summary statistics (median, min,
max, MAD, p95), not the individual timed samples. Therefore it
cannot establish whether each broad process range is one isolated
sample or a sustained within-process shift. Six balanced process
orders reduce simple launch-position bias but do not establish stable
CPU frequency, thermal state or eliminate OS interference.

Decision: the retest confirms a positive median candidate benefit
for both workloads and substantially reduces the severity of the
earlier multidimensional loss, but does not eliminate intermittent
regressions (4/6 and 5/6 wins). Keep the shared production dispatch
unchanged for now; neither disable it nor narrow its shape policy
from these data. The next diagnostic must preserve individual
per-sample timings and instrument training phases separately:
traced forward/packing, loss/cotangent evaluation, reverse sweep,
and optimizer update/commit. Compare E5 and candidate under the
same six-round balanced order on Xeon. Do not infer a root cause
from the current aggregate timings and do not add per-host duplicate
kernels. E6d remains open pending this diagnosis and subsequent
qualification.


### E6d4a internal training phase timing primitives (2026-12-31)

Parent `c0733ea267b477a0780638859813d64fea468d31`: at preparation E6d3 CI had 14 successful checks,
four pending and no failures.

Add optional internal-only phase timing for the training gradient
pipeline: traced forward/packing (including trace allocation and
input validation), loss/cotangent callback, reverse sweep (including
reverse scratch), and optimizer update/commit. Timers are activated
only by a private diagnostic entry point; public APIs and ordinary
production execution do not read clocks. The diagnostic entry point
supports both fixed sample-major E5 and the current automatic candidate.
A functional test compares loss, parameters and optimizer moments
bitwise between the two diagnostic paths and verifies all phase
timers are populated.

This commit adds only private timing primitives and their functional
test. The maintainer benchmark CLI, raw per-sample records and
Xeon-focused collector follow in the next increment. No performance
claim or production policy change is made. E6d remains open.


### E6d4b per-trial phase diagnostics and Xeon collector (2026-12-31)

Parent `809e0a65f91e9944411183b2a0b5fbe1370b84fb`: 18/18 CI checks successful at
preparation; no reported failure. Complete the private E6d4a timing
infrastructure with the benchmark-only flag `--phase-diagnostics`
for explicit E5/candidate train_step and train_epochs. Preserve
Runner timing boundaries and record per-trial phase counters outside
the timed region. The measured samples, excluding warmups, are
emitted individually in stderr as phase_sample rows: operation,
zero-based index, total wall ns, traced forward/packing ns, loss/
cotangent ns, reverse sweep ns, optimizer update/commit ns, final
held-out validation ns and training call count. No separate timing
of packing within forward is claimed. Residual time includes
unmeasured work, destruction, validation before phase entry and
measurement overhead. The ordinary production path does not read
diagnostic clocks.

The dedicated run_engine_phase_diagnostics.py collector reuses
existing Release/build, path, RSS and workload verification. On
Linux x86-64 Xeon W-2155 it runs multidimensional B64 train_step and
cartpole B64 five epochs (1024 training samples), E5 and candidate
from a single executable, six balanced rounds, seven measured
samples and two warmups. No historical E3 arm is needed to localize
the incremental dispatch variation. Preserve 24 process records,
12 paired blocks, 168 individual timed trials, all CSV/stderr,
hardware/energy metadata, build and collector identities. Validate
sample ordinal/count, training calls (1 or 80), finite totals,
nonnegative phase values, phase sum versus elapsed time, and
reconstruct min/max/median/MAD/nearest-rank p95 from the raw trials.
Check exact equality of reported validation records between epoch
arms. The one-step benchmark retains its bitwise E5 checkpoint
oracle; epoch records alone do not prove cross-process bitwise
equality of every parameter or optimizer moment.

E6d4 remains a diagnostic campaign, not final performance evidence.
No kernel or dispatch envelope changes and no performance jobs in
CI. The next step is to qualify the new benchmark build, collect
the Xeon phase archive locally and examine phase and residual
variation without discarding adverse trials. If phase evidence
cannot discriminate external scheduling/frequency effects, a
separate focused system-level diagnostic may be necessary.


### E6d4c Xeon phase evidence (2026-12-31)

Measured checkout `0b98eb90da1bd334b58b98dd5968a17038b8f662`: 18/18 CI checks successful.
Archive ann-e6d-xeon-phases.tar.gz SHA-256:
`d1b14a155d67e76ab0347fec2a2708df908bef1640f98b01cc2d0ee2d4d485fc`.
Manifest-reported executable SHA-256:
`fee006193e250db23a276f57effd7159de6d860d80e6cea9bcf30f1343fededd`;
collector SHA-256:
`0574d0adef92c37a3507daa912e22f2c5a1f647de57bc059d92ab8a17e50ad1b`.
All five dependency pins match the measured checkout. GCC 13.3,
CMake 3.28.3, Release -O3 -DNDEBUG, Xeon W-2155, one worker.
The schedutil governor is reported at both endpoints; the archive
has no per-trial CPU frequency, affinity, scheduling or temperature
trace. The executable itself is not included in the archive.

Independently checked the archive inventory, 24/24 successful
processes, 12 paired blocks, all 168 measured trials against the raw
stderr, CSV settings, panel and SIMD markers, RSS, phase sums,
training call counts, sample ordinal, and reconstructed all five
timing statistics (min/max/median/MAD/p95). Each case/mode occupies
both launch positions three times. No observation excluded.
The one-step processes passed the implemented bitwise E5 checkpoint
oracle. All six epoch pairs report identical validation losses,
five epochs, 80 updates and fixed-work status. The epoch validation
records are not a cross-mode checkpoint oracle for every parameter
or optimizer moment. RSS is equal within each matched block.

Per-round instrumented E5/candidate median-time ratios:
- Multidimensional B64 train_step: 1.13329, 1.09528, 1.10314,
  1.10745, 1.08782, 1.10589; median 1.10451, six wins.
- Cartpole B64 five epochs: 1.10496, 1.09456, 1.11397,
  1.09982, 1.10938, 1.09911; median 1.10239, six wins.

Pooled individual-trial medians in ms (42 observations per cell;
these component medians are not additive):

| Phase | Multi E5 | Multi candidate | Cartpole E5 | Cartpole candidate |
|---|---:|---:|---:|---:|
| Total | 12.107197 | 11.013387 | 40.020446 | 36.318894 |
| Traced forward/packing | 3.338248 | 2.308447 | 17.293880 | 13.779639 |
| Loss/cotangents | 0.003536 | 0.003920 | 0.165853 | 0.164573 |
| Reverse | 6.404170 | 6.437003 | 17.519675 | 17.525865 |
| Optimizer | 2.437641 | 2.436660 | 3.102244 | 3.103471 |
| Timed validation | 0 | 0 | 0.814883 | 0.724989 |
| Residual | 0.078931 | 0.079299 | 1.030504 | 1.033250 |

Every matched process median favors candidate in traced forward:
multidimensional savings range 0.9504..1.6941 ms, cartpole
3.3681..4.1064 ms. Reverse and optimizer pooled medians are
essentially unchanged. This supports the intended forward-only
optimization and provides no evidence of a persistent shared
reverse/optimizer or residual penalty.

The multidimensional round 1 is slow throughout both arms:
15.5326/13.7057 ms total, versus about 12.1/11.0 ms in subsequent
rounds. Both arms show increased forward, reverse and optimizer
times, despite opposite affine producers. The candidate still wins.
A repeated within-process alternation of optimizer and reverse
durations is visible in both modes; it is not unique to candidate.
No CPU mechanism is established by these observations.

Cartpole candidate round 2 contains the clearest adverse individual
trial: index 0 totals 42.835252 ms, then 39.54 ms, then settles to
approximately 36 ms. Its slowest trial has forward 15.905764 ms,
reverse 21.106858 ms, optimizer 3.758673 ms. Even the slowest
candidate forward remains below the minimum E5 forward over all
42 observations (17.113715 ms). Reverse and optimizer also slow
together, and the process median still wins. Round 3 candidate
also starts with a slower trial (about 39.30 ms) before stabilizing.
All these observations remain in the archive. They are consistent
with a transient affecting multiple phases, not an isolated
packing regression; frequency, migration, competing work, cache
state and instrumentation effects have not been distinguished.

Decision: retain the existing shared dispatch; no kernel or shape
policy change is justified by this diagnostic. The instrumented
campaign has 12/12 paired median wins, but it does not erase the
adverse uninstrumented rounds or prove the external cause. Before
closing E6d, perform a small final uninstrumented Xeon comparison
of these same two cases, retaining raw trial timings and process
order; add a controlled CPU-affinity stratum with a recorded
allowed logical CPU and SMT sibling topology, keeping both arms
under identical settings. Preserve a normal unpinned stratum
rather than replacing the real-use condition. Record available
process CPU time, context switches, migration/frequency evidence
where supported, without requiring privileged changes to governor
or clocks; distinguish unavailable counters from zero. Separate
diagnostics from performance timings and do not claim causation
from affinity alone. This is a focused final gate, not a new
kernel optimization campaign. E6d stays open pending that evidence.
No benchmark execution in CI.

### Approved accelerator distribution requirement (2026-12-31)

Parent `dbf6574aa62a5428cd924f495bc7c2661e958b4f`: 18/18 CI checks successful at verification. The maintainer approved runtime-optional Metal/CUDA binary distribution. The architecture decision and M9 acceptance criteria above now require a single standard accelerator-capable package per qualified platform/architecture/ABI target that remains usable on CPU-only hosts. Documentation only; the E6d final uninstrumented Xeon qualification remains the next implementation task.


### E6d5a final uninstrumented Xeon affinity campaign (2026-12-31)

Parent `4214cd3e06de1efc4541cc8165d0a0666ad23d40`: 17/18 CI checks successful at
preparation; no reported failure. Implement the final targeted
comparison specified by E6d4c, keeping the production dispatch and
numeric kernels unchanged. Add --raw-samples to benchmark_engine:
emit Runner's individual measured timings after the timed operation
and verification, mutually exclusive with --phase-diagnostics.
Record Linux effective affinity and main-thread scheduler migration
counter at process benchmark boundaries outside the timed regions.
The ordinary benchmark and production APIs are unchanged.

Add run_engine_final_dispatch.py: the same multidimensional B64
train_step and cartpole B64 five-epoch cases, E5 and candidate on the
same current Release executable, in two strata (normal inherited
affinity and pinned to one allowed logical CPU). Six rounds per
stratum, seven measured samples and two warmups; balanced launch,
case and stratum positions. Keep all 48 process records, 24 paired
blocks and 336 measured trials. Reuse E6d workload, path, RSS and
build validation, reconstruct each process summary from its raw
trials and check matched epoch validation records. The one-step
bitwise checkpoint oracle remains enabled. No historical E3 arm is
needed for this incremental comparison.

The default pinned CPU is the lowest allowed logical CPU with
readable physical package, core and SMT sibling topology; allow
an explicit alternative. Verify effective CPU mask at both process
boundaries. Pin only the child before exec, leaving the collector,
SMT sibling, other workloads, governor and system clocks unchanged.
Record child CPU time, voluntary/involuntary context switches and
page faults for the entire child (including setup/warmups/checks).
Main-thread migration count is optional, not process-wide; frequency
snapshots are sysfs endpoints outside execution, not trial-level
frequency traces. Missing values are null, never fabricated zeros.
No privileged perf collection is required. Interpret affinity effects
as evidence of sensitivity, not proof of cause or isolated-core
performance. No changes to the previously approved accelerator
roadmap, no CI performance jobs and no new kernel optimization.

Next: qualify the build and collect the final archive on the Xeon.
Analyze both strata separately, keep all adverse observations,
and decide whether the evidence is sufficient to close E6d or
whether a specific unresolved regression warrants investigation.
Do not claim universal speedup or a proven OS/hardware root cause.

### E6d5b final Xeon evidence and E6 FP64 gate closure (2026-12-31)

Measured checkout `3c3ae3e2fc00c4da2a54b7eca63ac7051052fbd9`: all 18 CI checks successful.
Archive ann-e6d-xeon-final.tar.gz SHA-256:
`6610d0560728114cebe39162d89968467635db22b38cbf50386fbc5fd4bb89ea`.
Manifest-reported executable SHA-256:
`14a0862035539684c053c98fb94fd92c44e34e659d3d2df996dbaf8e7a4e404e`;
collector SHA-256:
`73c6f8cc6e38c419571c89b68d1194835ffb080818d7dc374e29c8aaf0b3411f`.
All five dependency pins match the measured checkout. Release
-O3 -DNDEBUG, GCC 13.3, CMake 3.28.3; one worker, Xeon W-2155.
The archive contains manifest, 48 process CSVs and 48 stderr logs,
not the executable. Hashes of the build artifacts are manifest
reported.

Independently checked 48/48 successful processes, 24 matched
blocks, all 336 raw trials and reconstructed each min/max/median/
MAD/nearest-rank p95. Checked case identities, seed, batch,
parameter counts, sample/warmup counts, E5/candidate modes, candidate
P16 and SIMD markers, RSS, effective affinity and migration
markers at both endpoints, and each balanced mode/case/stratum
launch position. No phase instrumentation records, failed or
excluded trial. All 12 fixed-epoch pairs report exactly equal
validation losses (0.3067464204012324 initially and
0.00084024041489846771 finally), five epochs and 80 updates.
The single-step runs passed the implemented bitwise E5 loss,
parameters and optimizer moment oracle. The epoch validation
records do not independently certify cross-mode bitwise equality
of every checkpoint field.

Paired E5/candidate process-median ratios (six rounds per cell):

| Stratum | Workload | Median | Range | Wins |
|---|---|---:|---|---:|
| Unpinned | Multidimensional B64 step | 1.10762x | 1.07117..1.43301 | 6/6 |
| Unpinned | Cartpole B64 five epochs | 1.10310x | 1.09353..1.12110 | 6/6 |
| Pinned | Multidimensional B64 step | 1.11135x | 1.09961..1.12472 | 6/6 |
| Pinned | Cartpole B64 five epochs | 1.10444x | 1.09431..1.11806 | 6/6 |

Pooled individual-trial medians in ms (42 observations per cell;
not used to calculate the paired ratios above):

| Stratum | Multi E5 | Multi candidate | Cartpole E5 | Cartpole candidate |
|---|---:|---:|---:|---:|
| Unpinned | 12.584424 | 11.3228995 | 39.559500 | 35.9722335 |
| Pinned | 12.511712 | 11.3149465 | 39.6386575 | 36.026445 |

All 24 matched process medians favor candidate; in 23 of those
blocks every candidate timed trial is faster than every E5 timed
trial. The exception is unpinned multidimensional round 5: E5
11.834862..12.814361 ms, candidate 10.748360..14.011594 ms.
Retain that adverse individual observation. Unpinned multi
rounds 1/2 also show unusually slow E5 process medians
16.368683/approximately 14.8021 ms versus candidate approximately
11.4226/11.2241 ms. The more stable pinned comparison is consistent
with roughly 1.11x incremental step speedup and avoids interpreting
the 1.43x round as a representative kernel gain.

The unpinned stratum inherited CPUs 0..19; pinned used logical
CPU 0, SMT sibling CPU 10, without exclusive sibling/core
reservation. Main-thread migration delta was zero in every
process in both strata over the reported benchmark interval.
Thus this campaign does not support a migration-based explanation
of prior variability. Whole-child involuntary context switches
total 37 unpinned and 121 pinned, voluntary 120 and 73,
respectively; no major page faults. These include startup,
warmups, verification and teardown and are not trial-level
measurements. Governor schedutil at both endpoints. Available
scaling_cur_freq endpoints range approximately 1.20..4.50 GHz
in each stratum, not evidence of actual trial frequency or
frequency stability. No per-trial frequency/temperature trace or
causal mechanism is established. Pinning is an experimental
control, not a production requirement.

Candidate-minus-E5 process RSS ranges -160..+168 KiB overall;
median differences by the four table rows are -22,+32,-6,0 KiB.
Logical workspace review of the measured source: inference uses
B*(H0+H1) hidden doubles plus a retained packed panel of at most
max_l(inputs_l*min(16,outputs_l)) doubles. The current policy caps
these logical quantities at 1 MiB and 64 KiB, respectively, versus
E5 single-row hidden workspace. For multidimensional B64 and
cartpole B64 this is 256+32 KiB and 64+8 KiB, respectively.
Training uses the existing common sample-major preactivation/
activation trace storage in both paths; the E6 producer fills it
layer by layer without a separate hidden-batch activation copy.
Its additional logical packing buffer is 32 KiB and 8 KiB for
these shapes, respectively, released before reverse computation.
These are logical buffer-size bounds, not allocator capacity,
transient reallocation peaks, allocation counts or RSS guarantees.
No direct allocator accounting was performed; retain that
limitation and revisit in E12 alongside diagnostic cleanup and
the broader end-to-end qualification.

Decision: close E6d and qualify E6 for the current conservative
FP64 CPU dispatch on the tested ARM64 M3 and x86-64 Xeon hosts.
The previous E6d2 M3 epoch and target gains, the Xeon positive
aggregate results, E6d4 phase evidence of a faster forward with
essentially unchanged reverse/optimizer medians, and the final
uninstrumented 24/24 median wins under both affinity strata
jointly support this decision. Preserve all earlier losing
rounds and the final adverse trial; no universal speedup, causal
explanation, allocator-level qualification, or arbitrary new
dispatch envelope is claimed. No per-host policy or forced CPU
affinity in production. Keep E5 fallback and current shared
policy unchanged. Further blanket retests are not required for
this gate; specific new evidence can reopen a regression.

Proceed to the next existing CPU milestone E7 (operator fusion
and activation optimization), preserving strict FP64 arithmetic
and numerical contracts, attribution and local benchmark gates.
Preserve the approved FP32-before-Metal roadmap, runtime-optional
accelerator package acceptance and E7-E12 obligations. This
increment updates the design and status only; no numerical code
change and no performance runs in CI.

### E7a homogeneous forward activation rows (2026-12-31)

Parent `d1efd040864f9e58244a7da7ee3555ff975cd117`: 18/18 CI checks successful at
preparation, no reported failure. Start E7 with a narrow, independently
qualifiable optimization. The E6 forward paths currently dispatch
activation through a scalar function-pointer table once per output
element, even though a layer has a single activation. Select a
specialized activation-row callable once per layer invocation instead;
the layer-batch producer reuses that callable for all its sample rows.
The same row implementation serves single/sample-major, Direct and
PackedPair forward, with either aliased affine/output spans or disjoint
preactivation/activation trace slices. Identity does no extra traversal
when aliased and copies the original affine bits when traced. The
other four activation formulas are unchanged, including ReLU's
positive zero at the kink, stable sigmoid and softplus branches,
and standard-library tanh. No approximation, fast-math, altered FMA
order, removed affine check, device-specific duplication, or change
to E6 shape policy. The reverse activation dispatch is deliberately
unchanged for this increment. This is dispatch granularity and
identity-traffic optimization, not a new activation approximation
or fusion of the affine reduction.

Extend the independent scalar-formula bitwise oracle across all five
activation kinds, signed zeros, subnormals, smallest normal, moderate
and extreme finite inputs, on single inference, public sample-major
fallback and explicit Direct/PackedPair layer-batch paths. Existing
mixed-activation trace and training oracles remain applicable.
The direct producer test now supplies a row callback, retaining its
existing traced/untraced, tail and overflow checks.

Next: qualify CI, then hoist reverse activation selection and assess
legal fusion opportunities without changing arithmetic/overflow
semantics. Before E7 qualification, compare matched Release work
against the E6 baseline at `d1efd040864f9e58244a7da7ee3555ff975cd117` on the maintainer's current
ARM64 and x86-64 hosts, including activation-sensitive workloads and
unchanged controls. Do not claim a performance improvement from source
inspection. Preserve the FP32/accelerator roadmap and E8-E12 gates.
No performance execution in CI.

### E7b homogeneous reverse activation dispatch (2026-12-31)

Parent `abb38397e2aa8c99bc85edaa30cccc8c802b2009`: 17/18 CI checks successful at
preparation; no reported failure. Extend the E7a dispatch granularity
change to the reverse sweep. Previously each output neuron selected
its scalar activation derivative through a function-pointer table.
Now select the homogeneous activation once per layer/sample and
instantiate the same reverse output loop with that derivative.
The existing checked dense reverse row kernel is still selected once
per layer, independently of activation. No new temporary delta row,
heap allocation, second sweep, device-specific reverse algorithm
or changed trace layout is introduced.

Keep the five derivative formulas and the computational ReLU
derivative at zero. Keep the separately checked upstream-times-local
product, bias write/reduction, parameter product and checked
adjoint FMA, including signed-zero behavior and increasing output
and sample accumulation orders. No fast-math, approximate
transcendentals, altered dispatch envelope or new reduction order.
The change is a compile-time specialization of one common loop;
it is not a new fused arithmetic operation. Actual generated code
and performance still need qualification.

Extend the E7a independent scalar-formula oracle to standalone VJP
and batch Sum/Mean parameter gradients for all five activation kinds,
extreme finite inputs, subnormals, signed zeros and different
cotangents. Existing mixed-network input-adjoint, overflow, finite
difference and training/checkpoint tests remain applicable.
The master records implementation, not a local speedup or a
completed CI qualification.

Next: E7c examine operator fusion and avoid redundant trace/activation
traffic only where the checked arithmetic and failure semantics can
be preserved. Then E7d compare source-pinned matched Release builds
with the E6 baseline on current ARM64 and x86-64 hosts, including
activation-sensitive cases and unchanged controls. No performance
execution in CI; preserve the FP32-before-Metal and E8-E12 gates.

### E7c1 activation-aware trace storage and in-place activation (2026-12-31)

Parent `79b0649920675a23ada7614e06485da954089bda`: 18/18 CI checks successful at
preparation; no reported failure. Review the intermediates required
by the existing reverse-mode formulas. The E6/E7b trace allocated
two binary64 elements per output neuron (activation and affine
preactivation), regardless of the activation kind. Identity needs
neither value for its local derivative; Tanh and Sigmoid use the
rounded activation; ReLU tests strict positivity, which is exactly
preserved by its activation for finite checked affine inputs.
Only Softplus needs its original affine value to evaluate the
existing stable sigmoid derivative.

Introduce one private activation-aware ForwardTraceBatch layout,
shared by all existing trace consumers. Store the activated row
for every layer, and a distinct affine row only for Softplus.
Write checked affine results directly into the activation destination
for the other four kinds, then activate in place. Identity now
avoids even the traced copy. Both sample-major and layer-batch
producers use the same compact trace; no separate hidden activation
batch, recalculation of affine values or inverse of a rounded
activation is used. Softplus retains both rows and uses the original
preactivation in reverse. Keep the same ordered affine FMA,
finiteness checks, scalar formulas, checked reverse products,
gradient reduction, training rollback and E6 dispatch envelope.
The new header is private, not a public layout or checkpoint change.

Logical trace values per sample change from 2*sum(layer outputs)
to sum(layer outputs)+sum(Softplus layer outputs). For the existing
all-Tanh-hidden/Identity-output benchmark networks this is exactly
half the logical trace values: multidimensional B64 changes from
776 KiB to 388 KiB; Cartpole B64 changes from 129 KiB to 64.5 KiB.
These counts exclude offsets, vector capacity, other scratch,
gradients, model parameters and allocator overhead. The compact
metadata stores two offsets per layer instead of one. No measured
RSS or latency gain is claimed.

Add a direct private-layout regression with mixed widths, two
Softplus layers, three sample rows, alias/disjoint checks, exact
stride, independent row values and checked size overflow. Preserve
the E7b independent bitwise derivative oracle (including extreme
Softplus and ReLU inputs), mixed-activation training path
equivalence, overflow and atomic rollback tests.

This is storage fusion and elimination of redundant intermediate
traffic, not reassociation or fused floating-point evaluation.
Next assess a bounded affine/activation epilogue fusion (especially
PackedPair panels), retaining E6 ordered checked arithmetic and
no speculative numerical approximation. Qualify E7c1 and measure
E7 against the source-pinned E6 baseline on current ARM64/x86-64.
Keep E8-E12 and FP32-before-Metal gates, no performance execution in CI.

### E7c2 row/panel-local activation epilogues (2026-12-31)

Parent `8ef1d68215d64935547817a241636e9b6c22302a`: 18/18 CI checks successful at
preparation; no reported failure. Complete the bounded fusion candidate
at the producer level. The Direct producer now applies the homogeneous
activation immediately after each checked affine row. PackedPair applies
the same activation-row function to each completed panel of the pair,
including the odd sample and short last panel, instead of revisiting all
sample rows after the whole layer. The epilogue consumes the finite
affine values produced by the existing kernels and writes either in
place or to the distinct Softplus activation slice. This is locality
fusion, not a fused register-level or floating-point instruction.
No changes to the packed/Direct arithmetic kernels, packing reuse,
ordered intermediate FMA checks, precision, dispatch envelope or
reverse order. Prior partial results on failure remain operation-local
and are discarded; earlier evaluation of an elementwise activation
cannot suppress a later affine overflow.

For Identity, when the affine destination is the output destination,
omit the callback entirely, including the sample-major layer and
both shared batch producers. The private batch producer checks the
alias requirement before writing any row. Explicit callers that retain
separate affine storage still use the ordinary epilogue, including
an identity copy. No public API change, new persistent state,
or per-architecture duplicate implementation.

Add an independent focused regression for per-row/per-panel callback
counts and sizes, separate retained affine storage, odd sample and
short panel tails, bitwise ReLU values, signed zeros, identity
omission and rejection of disjoint identity destinations.
Check that a negative affine overflow in the final sample/panel
still throws even though ReLU could otherwise mask it. Existing
scalar formula, mixed trace and training rollback tests remain
applicable.

Earlier activation improves temporal locality in principle but can
increase the number of row-function calls for wide packed layers.
This tradeoff is not presumed beneficial. E7d must compare the
cumulative E7 candidate with E6 (`d1efd040864f9e58244a7da7ee3555ff975cd117`)
and isolate E7c2 against E7c1 if the panel epilogue shows a regression;
revert or refine it on measured evidence rather than weakening the
contract. No performance execution in CI. Next increment prepares
a source-pinned matched Release qualification campaign on the current
ARM64 and x86-64 hosts, including activation-sensitive and original
workloads, with raw samples, numerical oracles and memory evidence.
E8-E12 and FP32-before-Metal remain unchanged.

### E7d1a common activation-sensitive qualification harness (2026-12-31)

Parent `268a79da37e1b4a8f55961b03e0ba511098ebc8c`: 18/18 CI checks successful at
preparation; no reported failure. The original engine benchmark uses
Tanh hidden layers and Identity output exclusively. E7 must also
exercise Identity, ReLU, Sigmoid and Softplus hidden layers, including
the compact-trace exception for Softplus. Add an explicit
--hidden-activation selector retaining Tanh as the default. Keep
the original topology, input generation, loss and optimizer settings.

Add optional --result-digest for a single selected operation.
Outside Runner timing, emit canonical SHA-256 of exact binary64
result bits, length-delimited tensors and checkpoint step count.
Cover single/batch inference, input Jacobian, batch VJP (input and
parameter gradients), one-step loss/parameters/both optimizer
moments and fixed-epoch/target final loss/checkpoint. Also hash
initial model/topology/input/target workload and epoch datasets.
The digest describes the final verified trial, not an independent
oracle for every measured sample; existing within-process checks
remain enabled. Do not normalize signed zeros or compare timings
when the paired numerical fingerprints differ.

To compare new activation workloads against E6 without changing the
historical numerical sources or maintaining a second harness,
provide an opt-in standalone CMake project include
benchmarks/e7_common_harness.cmake. In both separate clean worktree
builds, it substitutes the identical current benchmark_engine.cpp
in the existing benchmark target, using private headers and
libraries from the checkout under test. Normal builds retain the
ordinary target and default workload. The hook requires CMake
3.19+, is not used by CI, and must be tested before collecting
measurements. The collector will verify the compile-source path,
matching compiler/configuration, pinned E6 and E7 runtime sources,
actual loaded ANN library and binary/hash identities.

Next implement the paired collector and document exact local build
commands, preserving raw timing samples, numerical digests, RSS,
host/GPU/energy metadata and balanced order. This increment is
benchmark infrastructure only, not a runtime optimization or
performance result; no benchmark execution in CI.

### E7d1b matched E6/E7 local qualification collector (2026-12-31)

Parent `1ebe714e03baea3d0f411a1acb599f5c1b986519`: 18/18 CI checks successful at
preparation; no reported failure. Complete the local comparison
infrastructure with run_engine_e7.py. Pin the historical E6 checkout
to d1efd040864f9e58244a7da7ee3555ff975cd117 and require the current
runtime src/include/ss/CMakeLists trees to match E7c2
268a79da37e1b4a8f55961b03e0ba511098ebc8c. Both Release builds
use the same current harness and CMake hook, separate worktrees
and build directories, matched dependency pins, compiler/version,
CMake configuration and normalized compile commands. Check each
engine source path and the actual loaded ANN shared library with
separate loader probes before and after timing; retain library and
executable hashes, raw loader output and build metadata. The
probes are not part of the performance campaign. No loader or
profiling overrides. The collector checks source/build identity
again at the end; it is not a hermetic build attestation.

47 cases: all five hidden activations on narrow single inference,
Pendulum B16 inference/VJP/training and Cartpole B64 inference/
training; original Tanh fallback and wider packed controls;
two input Jacobian cases; two fixed epoch cases and one
time-to-target; two forced sample-major ReLU controls. Four
rounds, balanced E6/E7 launch order and forward/reverse case
traversal; seven measured trials and two warmups per process.
376 measured processes, 188 paired blocks and 2632 raw trials
per host. Preserve all observations, raw CSV/stderr, reconstructed
timing summaries, workload/result/dataset fingerprints, validation
records, process peak RSS and host/GPU/energy metadata. Reject
numerical mismatches before computing paired speedups and retain
partial evidence. Require matching results across rounds. The
hash describes the final verified trial; it is not a full
independent per-trial reference. No arbitrary performance threshold
or universal speedup claim. A specific panel epilogue regression
may require the already planned E7c1/E7c2 isolation.

No runtime change, no CI performance job. Local cross-build
compilation, collector execution and measurements have not been
performed by the agent. Next: collect the two host archives,
verify qualification and address any numerical/performance
regression before E8. E8-E12 and FP32-before-Metal remain in force.

### E7d2a Xeon matched evidence; E7 gate remains open (2026-12-31)

Archive ann-e7-xeon.tar.gz, independently computed SHA-256:
`5fdbbc6f029cea2d89eab5886e0a48c44b8c34962c8936347128204c08066552`.
E6 checkout d1efd040864f9e58244a7da7ee3555ff975cd117; E7
checkout 7eaad1e9e572b71191368d9fb1be091e383ed551, runtime E7c2.
Both use GCC 13.3 on Xeon W-2155, Release, Unix Makefiles.
Manifest marks the campaign complete. Independently reconstructed
the raw trial statistics from all 376 CSV/stderr pairs (2632
measured trials), verified settings, dispatch markers, workload,
dataset and result fingerprints, balanced per-case mode order,
all 188 paired ratios, and loader log identities before/after.
All 188 pairs match their reported numerical fingerprints,
including epoch checkpoint fingerprints; these are the final
verified trial fingerprints, not an independent cross-build
oracle for every measured trial. Binary and library hashes are
manifest-reported, not independently recomputed from binaries
(which were not included in the archive).

The unweighted median of the 188 paired E6/E7 time ratios is
1.05192x; 164/188 ratios exceed one and 43/47 case medians
exceed one. These heterogeneous case statistics are descriptive,
not a workload-weighted application speedup.

| Operation | Median E6/E7 | Wins |
|---|---:|---:|
| Single inference | 1.05338x | 17/20 |
| Batch inference | 1.05614x | 59/64 |
| Batch VJP | 1.09184x | 19/20 |
| Training step | 1.03467x | 53/64 |
| Input Jacobian | 1.06980x | 8/8 |
| Fixed epochs | 1.02347x | 4/8 |
| Time to target | 1.04546x | 4/4 |

Identity 24/24 wins (median 1.16761x) and ReLU 36/36
(1.15689x); Tanh 62/80 (1.02958x), Sigmoid 20/24
(1.04647x), Softplus 22/24 (1.03960x).
Four case medians below one:

| Case | Median E6/E7 | Four round ratios |
|---|---:|---|
| Quadrotor B64 Tanh train step | 0.96034x | 0.9647, 0.9718, 0.9560, 0.9386 |
| Multidimensional B64 Tanh five epochs | 0.98056x | 0.9975, 0.9669, 0.9834, 0.9777 |
| Stress B64 Tanh train step | 0.99405x | 0.9972, 1.0110, 0.9856, 0.9909 |
| Cartpole B64 Softplus train step | 0.99901x | 0.9823, 1.0042, 1.0355, 0.9938 |

Quadrotor and multidimensional epochs lose all four rounds.
Keep those as explicit regression investigation cases. Stress and
Softplus are near parity in aggregate, not declared wins.
Do not infer that the panel-local activation epilogue is the
cause from the cumulative comparison. Isolate E7c2 versus E7c1
and, if needed, individual E7 changes, preserving numerical
checks and current E6 dispatch. Complete the M3 campaign with
the same runtime sources and harness before final gate closure.
Peak RSS median difference is zero for each operation group;
this is not allocator accounting. Fixed-epoch workloads completed
five epochs/80 updates each; target reached in three epochs/48
updates with identical final loss 0.00063896866008017862.

The M3 collector stopped before measurements on a genuine
CMAKE_GENERATOR mismatch (E6 Unix Makefiles, E7 Ninja).
Keep strict matched configuration checks. Use a fresh Ninja
build directory for E6 while retaining the existing E7 Ninja
build, with the same common hook and Release flags. The already
collected Xeon archive need not be repeated solely because the
diagnostic/loader parser fix was published afterward. No runtime
or benchmark protocol change in this evidence update.
Parent `e3e48bd0b960e8daceb566bad31023cdaa61a4ae`: 18/18 CI checks successful.
E7 remains open; no E8 advancement until regressions are
investigated and host qualification is complete.

### E7d2b M3 matched evidence and cross-host regression gate (2026-12-31)

Parent `41c37e803a48307609260fc49107bb32798ea575`: 18/18
CI checks successful at verification. Archive ann-e7-m3.tar.gz,
independently computed SHA-256:
`046168ef0ff77946067f56aaa802e8c8c8b2efb6c84879e2ebaefd7cae51cf29`.
Reopened both M3 and Xeon archives and reconstructed all raw
statistics and paired ratios. Both complete: 752 successful
processes, 5264 measured trials and 376 matched pairs in total.
All final-trial numerical fingerprints match within each host,
including the epoch checkpoint fingerprints; no cross-host
bitwise equivalence requirement. Independently checked CSV
workload settings, raw trial ordinals, min/max/median/MAD/p95,
path/panel markers, workload/dataset/result records, validation
work, RSS records and per-case mode order, and matched normalized
engine compile commands within each host. Checked before/after
loader paths in the raw loader logs and manifest equality.
The manifests agree on common harness SHA-256
`76a4635b77455a4eaec7f1ab1a73a2c6481906aca003621ac8afb365246474f1`,
hook SHA-256
`a56a992108f7705c02fd14130d4db4f6388e7c89275c3fbe89679563315859f0`
and runtime trees, whose IDs match the E6 and E7c2 GitHub trees.
The collector hashes differ after the diagnostic/loader fix;
the actual harness, workload and runtime tree identities do not.
Executable/library hashes are manifest-reported, not independently
recomputed from binaries, which are absent from the archives.

M3: MacBook Air Mac15,13, Apple M3, 4 P + 4 E cores, 10 GPU cores,
Metal 4, 24 GB unified memory, AppleClang 21.0.0, both Release
-O3 -DNDEBUG and Ninja. E6 checkout d1efd040864f9e58244a7da7ee3555ff975cd117,
E7 checkout 41c37e803a48307609260fc49107bb32798ea575. The macOS
generator mismatch is resolved. AC power at both endpoints, low
power mode off, no reported thermal/performance warning in
endpoint snapshots. These are not continuous frequency or
temperature measurements. No GPU execution is being measured.

| Operation | M3 median E6/E7 | M3 wins | Xeon median E6/E7 | Xeon wins |
|---|---:|---:|---:|---:|
| Single inference | 1.06040x | 15/20 | 1.05338x | 17/20 |
| Batch inference | 1.04778x | 60/64 | 1.05614x | 59/64 |
| Batch VJP | 1.08383x | 19/20 | 1.09184x | 19/20 |
| Training step | 1.04042x | 56/64 | 1.03467x | 53/64 |
| Input Jacobian | 1.06471x | 7/8 | 1.06980x | 8/8 |
| Fixed epochs | 1.01207x | 4/8 | 1.02347x | 4/8 |
| Time to target | 1.04571x | 4/4 | 1.04546x | 4/4 |
| All paired ratios | 1.04597x | 165/188 | 1.05192x | 164/188 |

41/47 M3 case medians and 43/47 Xeon case medians exceed one.
These are unweighted descriptive medians of heterogeneous paired
time ratios, not application-wide weighted speedup.

| Activation | M3 median E6/E7 | M3 wins | Xeon median E6/E7 | Xeon wins |
|---|---:|---:|---:|---:|
| Identity | 1.10622x | 23/24 | 1.16761x | 24/24 |
| ReLU | 1.06373x | 36/36 | 1.15689x | 36/36 |
| Tanh | 1.01953x | 64/80 | 1.02958x | 62/80 |
| Sigmoid | 1.08154x | 24/24 | 1.04647x | 20/24 |
| Softplus | 1.02708x | 18/24 | 1.03960x | 22/24 |

M3 case medians below one, including near-parity cases:

| Case | Median E6/E7 | Four round ratios |
|---|---:|---|
| Pendulum B1 Tanh single inference | 0.96997x | 1.06720, 0.93703, 0.93844, 1.00150 |
| Multidimensional B64 Tanh five epochs | 0.99294x | 0.99218, 0.99077, 0.99582, 0.99370 |
| Pendulum B16 Softplus training step | 0.99473x | 1.04086, 0.89346, 0.97222, 1.01724 |
| Stress B64 Tanh batch inference | 0.99801x | 0.99600, 1.00003, 0.99452, 1.00050 |
| Multidimensional B64 Tanh training step | 0.99935x | 1.00112, 0.99763, 1.00058, 0.99811 |
| Stress B64 Tanh training step | 0.99954x | 1.00076, 1.00013, 0.99861, 0.99896 |

The multidimensional epoch workload loses every round on both
hosts: M3 approximately +0.71% time, Xeon +1.98% time from
the paired median ratios. Quadrotor B64 Tanh training step
loses all four Xeon rounds (+4.13% time), while M3 has 3/4
wins and median 1.01350x. Cartpole fixed epochs improve on
both hosts (all four rounds each); the target is reached in
three epochs/48 updates on both, final M3 loss
0.00063896866008017852, Xeon 0.00063896866008017862, equal
within each host between builds. Fixed epochs complete five
epochs/80 steps.

M3 candidate-minus-E6 peak RSS differences range -784..+1264
KiB, with medians +32 KiB for single/batch inference and
training step, +16 KiB for batch VJP/Jacobian, +312 KiB
for fixed epochs and +72 KiB for time-to-target.
Stress B64 training step median RSS difference -760 KiB;
multidimensional five epochs +552 KiB despite the logical
trace reduction. RSS is a whole-process high-water mark with
allocator/runtime/oracle effects and cannot establish the trace
allocation peak or attribute the difference to a specific buffer.
Retain allocator-accounting work in E12; investigate the epoch
RSS increase if it recurs during targeted isolation.

Decision: E7 numerical and full matched campaign evidence is
complete on the two intended hosts, but E7 performance gate
remains open. Do not repeat the entire 47-case campaign just
to isolate the regressions. Next E7d3a prepare a focused same-host
comparison of E6, E7c1 (8ef1d68215d64935547817a241636e9b6c22302a)
and E7c2 (268a79da37e1b4a8f55961b03e0ba511098ebc8c), using the
identical harness and independent Release worktrees; verify
runtime trees, build settings, actual loaded library, raw
statistics and fingerprints. Primary cases are Quadrotor B64
Tanh training step and Multidimensional B64 Tanh five epochs,
on both hosts. Include matched inference/training controls
on the same wide geometries, Cartpole epoch positive control,
Stress B64 Tanh near-parity cases, and focused ReLU/Identity
positive and Softplus checks where useful to assess the tradeoff.
Use six balanced permutations of the three build orders.
Check short single-inference and narrow Softplus outliers with
a focused repeat rather than assuming a causal explanation.
Keep all results including adverse observations, no CI timing,
no host-specific dispatch change or premature E8 advancement.
If necessary, isolate earlier E7 changes or use the existing
phase instrumentation in a separate diagnostic comparison.
Do not identify panel epilogues as the cause until measured.
No runtime change in this evidence update.

### E7d3a focused three-build isolation collector (2026-12-31)

Parent `bfbad2d157453822ad03250c29cfbe13338b7a23`: 17/18 CI checks successful at
preparation; no reported failure. Extend the existing E7 collector,
rather than duplicating its verification or changing the common
harness. An explicit --e7c1-build-dir selects the focused protocol.
E6 remains pinned to d1efd040864f9e58244a7da7ee3555ff975cd117,
E7c1 to 8ef1d68215d64935547817a241636e9b6c22302a, and current
runtime trees must match E7c2 268a79da37e1b4a8f55961b03e0ba511098ebc8c.
All three builds must have distinct worktrees, executables and
loaded ANN library paths; match dependency pins, compiler,
configuration, normalized engine compile commands and common hook.
Retain existing before/after loader checks, artifact hashes and
numerical equivalence gates for every arm. No change to numerical
code, harness source, workload construction or timing mechanism.

15 unchanged cases from the original campaign: Quadrotor B64
Tanh infer/step, Multidimensional B64 Tanh infer/step/five epochs,
Stress B64 Tanh infer/step, Cartpole B64 Tanh five epochs,
Cartpole B64 Identity and ReLU infer/step, Cartpole B64 Softplus
step, Pendulum B16 Softplus step and Pendulum B1 Tanh single
inference. Six rounds with each of the six permutations of E6,
E7c1 and E7c2 exactly once for each case, cyclically offset by
case; three forward and three reverse case traversals. Validate
permutation and case-position balance before launch and exact
executed schedule at completion. 270 measured processes,
90 three-arm blocks, 1890 raw trials per host (seven measured
trials and two warmups per process). Compute three ratios within
each matched block only after matching numerical fingerprints:
E6/E7c1, E7c1/E7c2 and E6/E7c2. Retain all raw observations,
fingerprints, validation, RSS, metadata and partial failures.
Full two-build campaign remains available with its original
47 cases, four rounds and launch order.

Reuse the existing E6 and E7c2 builds on each host and configure
only the new E7c1 build with the same generator (Ninja on M3,
Unix Makefiles on Xeon) and common harness. README gives commands.
No performance execution in CI. The focused collector and its
new historical build have not been executed on the maintainer
hosts at this increment. E7 performance gate remains open;
do not infer the cause or proceed to E8 before analyzing the
three-build measurements. E8-E12 and FP32-before-Metal unchanged.

### E7d3b three-build isolation evidence (2026-12-31)

Parent `80c52f6df1c61b3d457f2d0e355477d03043398d`: 18/18
CI checks successful at verification. Independently computed archive
SHA-256:
- ann-e7-isolation-xeon.tar.gz:
  `8c48d0003b9859d53d308332b56b1dab765bf2bcefcd9fe988c6c00e8d829bb2`
- ann-e7-isolation-m3.tar.gz:
  `0f75da75eb188a61b1163d23d8e1d59a87af97668338d8256d5f7a8834fd831b`

Both campaigns complete: 540/540 successful measured processes,
3780 raw measured trials, 180 matched three-build blocks (90
per host), 540 pairwise comparisons of process medians. Reconstructed
all min/max/median/MAD/p95 statistics and ratios from the archived
CSV and stderr trial records. Verified shape, activation, parameter
count, seed, batch, worker and warmup/sample counts, dispatch and
validation panel markers, RSS, final-trial result/workload/dataset
fingerprints and epoch validation records. All three builds and
all six rounds match numerical fingerprints within each case and
host; fixed epochs complete five epochs and 80 updates. Verified
the exact executed schedule including all six permutations and
case traversal positions. Normalized engine compile commands and
recorded CMake configuration match within each host. Before/after
loader probes identify one distinct ANN library per build, consistent
with the recorded paths. Executable/library SHA-256 values are
manifest-reported, not independently recomputed without the binaries.

E6 checkout d1efd040864f9e58244a7da7ee3555ff975cd117, E7c1
8ef1d68215d64935547817a241636e9b6c22302a, E7c2 runtime
268a79da37e1b4a8f55961b03e0ba511098ebc8c (current checkout
80c52f6df1c61b3d457f2d0e355477d03043398d). Runtime tree IDs
match GitHub for all three revisions. Both archives record common
harness SHA-256 76a4635b77455a4eaec7f1ab1a73a2c6481906aca003621ac8afb365246474f1,
hook a56a992108f7705c02fd14130d4db4f6388e7c89275c3fbe89679563315859f0,
collector db33783c201a1a7a0e3cb84992542c3cf7c8d484cd46294c75cccbc72b9916f4.
Xeon GCC 13.3 / Unix Makefiles; M3 AppleClang 21 / Ninja.
M3 AC power, low power off and no reported thermal/performance
warning in endpoint snapshots; Xeon schedutil. These are not
continuous clock/temperature traces.

Paired medians with wins out of six in parentheses. Each ratio
is computed within a matched block; multiplying separately
reported medians need not recover the total median.

| Case | Xeon E6/c1 | Xeon c1/c2 | Xeon E6/c2 | M3 E6/c1 | M3 c1/c2 | M3 E6/c2 |
|---|---:|---:|---:|---:|---:|---:|
| Quadrotor B64 Tanh step | .97200 (0) | 1.01065 (5) | .99025 (2) | 1.02667 (6) | .99752 (3) | 1.01949 (6) |
| Multidimensional B64 Tanh five epochs | .98875 (1) | .99620 (0) | .98463 (1) | .99797 (2) | .99565 (0) | .99383 (0) |
| Quadrotor B64 Tanh infer | .98195 (1) | 1.05606 (5) | 1.02898 (5) | 1.02351 (4) | .98495 (1) | 1.01036 (4) |
| Multidimensional B64 Tanh infer | 1.00864 (5) | 1.00228 (5) | 1.01005 (5) | 1.00764 (5) | .99446 (1) | 1.00241 (5) |
| Multidimensional B64 Tanh step | 1.00856 (4) | .99994 (3) | 1.00983 (4) | .99826 (1) | .99769 (2) | .99596 (1) |
| Stress B64 Tanh infer | 1.00814 (4) | .99868 (2) | 1.00586 (4) | 1.00246 (6) | .99745 (2) | 1.00090 (4) |
| Stress B64 Tanh step | 1.01181 (5) | 1.00130 (3) | 1.01524 (6) | 1.00194 (5) | .99836 (2) | 1.00027 (3) |
| Cartpole B64 Tanh five epochs | 1.05038 (5) | 1.00689 (4) | 1.05760 (6) | 1.03727 (6) | .99078 (0) | 1.02850 (6) |
| Cartpole B64 ReLU infer | 1.09345 (6) | 1.05444 (5) | 1.15849 (6) | 1.08883 (6) | .99756 (1) | 1.08465 (6) |
| Cartpole B64 ReLU step | 1.13925 (6) | 1.01716 (5) | 1.14692 (6) | 1.03602 (6) | 1.00466 (4) | 1.04098 (6) |
| Cartpole B64 Identity infer | 1.15583 (6) | 1.10544 (6) | 1.26679 (6) | 1.13294 (6) | 1.01250 (5) | 1.14539 (6) |
| Cartpole B64 Identity step | 1.08206 (6) | 1.00710 (4) | 1.07916 (6) | 1.04472 (6) | 1.00116 (4) | 1.04672 (6) |
| Cartpole B64 Softplus step | 1.01054 (4) | 1.01554 (5) | 1.02852 (6) | 1.02767 (6) | .99834 (3) | 1.02620 (6) |
| Pendulum B16 Softplus step | 1.01658 (5) | 1.01393 (5) | 1.02827 (6) | 1.03046 (5) | 1.01440 (4) | 1.03939 (5) |
| Pendulum B1 Tanh single | 1.05344 (6) | .98706 (1) | 1.03889 (6) | 1.03148 (3) | 1.03228 (4) | 1.06227 (4) |

All 90 paired-ratio medians per host: Xeon E6/c1 1.01658
(64/90 wins), c1/c2 1.00629 (58/90), E6/c2 1.02910 (75/90);
M3 E6/c1 1.02446 (73/90), c1/c2 .99820 (36/90), E6/c2
1.02508 (68/90). E6/c2 case medians favor E7c2 in 13/15
cases on each host. These are descriptive heterogeneous ratios.

Interpretation:
- Quadrotor Xeon training regression is already present before
  E7c2: E7c1 loses 6/6 vs E6 (~2.88% more time). E7c2
  partially recovers the loss, winning 5/6 vs E7c1. Removing
  E7c2 would not resolve this regression. Quadrotor inference
  likewise improves from c1 to c2 on Xeon.
- Multidimensional epochs: c2 loses to c1 all six rounds on
  both hosts; incremental time increase ~0.38% Xeon and
  ~0.44% M3. E7c1 also has a negative median vs E6 (~1.14%
  Xeon, ~0.20% M3), although the M3 earlier contribution
  is small and not consistently adverse. E7c2 vs E6 remains
  ~1.56% slower Xeon and ~0.62% M3. The added cost of the
  c2 revision is reproducible for this workload; the internal
  cause (calls, locality, code generation, etc.) is not established.
- The M3 Cartpole epochs positive control also loses 6/6
  c2 vs c1, while retaining a substantial total gain vs E6.
  Identity/ReLU benefits remain, particularly on Xeon.
  Stress, narrow Softplus and short Tanh inference no longer
  show negative total case medians on either host. No universal
  reversal or host-specific policy is justified.
- M3 multidimensional epoch RSS: paired medians c1-E6 +544
  KiB, c2-c1 +16 KiB, c2-E6 +576 KiB. M3 multidimensional
  step c1-E6 +1208 KiB, c2-c1 zero; Stress step c1-E6 -768
  KiB, c2-c1 -16 KiB. Epoch increase recurs and appears
  primarily before c2; process RSS does not identify allocation
  sites or establish causal attribution. Xeon epoch total
  RSS median difference zero.

Decision: retain current code and E7 performance gate open.
Next perform focused phase diagnostics on the existing three
builds for Quadrotor B64 step, Multidimensional B64 step/five
epochs, and Cartpole B64 five epochs positive control, with
identical common harness, phase instrumentation outside the
unmeasured qualification protocol, and explicit production
candidate plus matched sample-major controls where useful.
Localize forward/packing, reverse, optimizer and validation
cost separately; keep uninstrumented E7d3 as performance
evidence. If the earlier loss remains localized, isolate E7a
(abb38397e2aa8c99bc85edaa30cccc8c802b2009), E7b
(79b0649920675a23ada7614e06485da954089bda) and E7c1 on the
affected phases/workloads rather than repeating the entire
matrix. Inspect trace allocation/capacity and epoch validation
behavior, including the reproducible M3 RSS increase; retain
full allocator accounting for E12. Evaluate a common epilogue
refinement against evidence, preserving Identity/ReLU gains,
ordered checked arithmetic and the E6 dispatch envelope.
No host-specific policy, CI performance run or premature E8.
This commit changes only the design record.

### E7d4a focused comparative training phase diagnostics (2026-12-31)

Parent `fad965b26be157e6861fd50cdb3952adc4ad8ac5`: 18/18 CI checks successful at
preparation; no reported failure. Extend run_engine_e7.py with
--phase-diagnostics requiring the existing three-build isolation
option. Reuse the unchanged common harness and E6 phase timing
API/parser rather than introducing a second timer implementation.
Do not rebuild the E6/E7c1/E7c2 numerical code or change its
dispatch. Retain all common build, runtime-tree, loader, hash
and numerical verification gates. Both uninstrumented E7 modes
retain their original workload and ordering.

Select four existing Tanh workloads at B64: Quadrotor training
step, Multidimensional training step and five epochs, Cartpole
five epochs (positive control). For each compare the automatic
candidate path and forced sample-major E5 path on all three
revisions. E5 here is a traversal control within each revision,
not a historical E5 executable. Eight cases, six balanced
permutations per case, 144 measured processes, 48 matched
three-arm blocks and 1008 measured phase trials per host.
Each trial records either one optimizer update or 80 updates
and the final validation of five epochs on 1024 training
states. Seven trials and two warmups. Require exact workload,
dataset and final-result fingerprints across revisions, rounds
and both paths for the same workload.

Reuse parse_phase_samples to check all individual trial
ordinals, training call counts, phase sums, and reconstruction
of total median/min/max/MAD/p95. Retain traced-forward/packing
(including trace allocation, input checks and predictions),
loss/cotangent, reverse sweep, optimizer/commit, validation
and residual. Record per-process phase medians and signed
differences of phase medians within each three-build block.
Instrumented elapsed ratios have distinct field names, never
the uninstrumented speedup fields. Medians of component times
need not sum to the total median; the residual is computed
per trial before aggregation. Final fixed-epoch validation is
timed, initial validation belongs to untimed preparation.
Existing phase-only CLI does not emit raw-samples process
affinity/migration markers; no new harness required. RSS is
retained but includes diagnostic and oracle effects; it is
not allocator accounting.

Use existing qualified builds on both hosts if unchanged;
README gives exact commands. This diagnostic campaign is not
a replacement for E7d3 uninstrumented performance evidence.
No new runtime optimization, no CI performance execution.
The new collector mode has not been run on the maintainer
hosts. Next use phase and path contrasts to choose the
smallest justified refinement or earlier-change isolation,
then qualify that refinement uninstrumented. Preserve the
E7 performance gate and the FP32/accelerator roadmap.

### E7d4b comparative phase evidence and next isolation (2026-12-31)

Parent `07989f415be048b91773e1c4f7b26a0d67c5ed27`: 18/18
CI checks successful at verification. Independently computed archive
SHA-256:
- ann-e7-phases-xeon.tar.gz:
  `2d114f5f350412c3eef0582b2936b3f17b5908ed94e859ea3f05787bae2cd765`
- ann-e7-phases-m3.tar.gz:
  `d4a3ff01d8dbb77fb8c7c18ed326a6d2cd4ac41125a7daa0001b68484d600641`

Both campaigns complete: 288/288 successful processes, 2016
measured phase trials, 96 three-build blocks (48 per host).
Independently parsed every CSV and phase stderr record, checked
shape/activation/parameter count/seed/batch/worker/sample/warmup,
path and candidate panel/SIMD/validation panel markers, RSS,
phase identities and counts, nonnegative phase durations and
residual, reconstructed total min/max/median/MAD/p95 and every
paired elapsed ratio and signed phase-median delta. Confirmed
exact scheduled six permutations and forward/reverse traversal,
and matching workload/result/dataset fingerprints and epoch
validation within each workload/host across revisions, paths and
rounds. Every fixed epoch trial reports 80 training calls; final
epoch records show five epochs and 80 updates. No raw uninstrumented
trial records. The result digest is for the final verified trial.

The runtime trees match the E6, E7c1, E7c2 trees previously
verified in GitHub; current c2 checkout is the parent above.
Both archives have common harness SHA-256
76a4635b77455a4eaec7f1ab1a73a2c6481906aca003621ac8afb365246474f1
and collector SHA-256
9c4cf9c2b8179d2fe4bfcd96b0c1c4498ff50ae5b073514ba0f88850c5fe0979.
Independently compared normalized compile commands, CMake
configuration and compiler version within each host. Checked
before/after probe identity equality, distinct in-build library
paths and their presence in raw loader logs. The executable and
library hashes are manifest-reported, not recomputed without
the binaries. M3 AC, low power off and no reported thermal
warning at endpoints; Xeon schedutil. Neither is a continuous
frequency or thermal record.

Instrumented elapsed paired medians (wins out of six):

| Workload/path | Xeon E6/c1 | Xeon E6/c2 | M3 E6/c1 | M3 E6/c2 |
|---|---:|---:|---:|---:|
| Quadrotor step candidate | .94543 (1) | .95421 (1) | 1.01667 (6) | 1.01439 (6) |
| Quadrotor step E5 | .96952 (2) | .96141 (1) | 1.01875 (6) | 1.01400 (6) |
| Multidimensional step candidate | 1.00984 (6) | 1.01328 (5) | .99785 (1) | .99774 (2) |
| Multidimensional step E5 | 1.01833 (5) | 1.02967 (5) | 1.00106 (4) | 1.00368 (5) |
| Multidimensional epochs candidate | .97741 (0) | .98498 (0) | .99756 (2) | .99336 (1) |
| Multidimensional epochs E5 | .94774 (0) | .95273 (0) | 1.00300 (4) | .99943 (2) |
| Cartpole epochs candidate | 1.04918 (6) | 1.06566 (6) | 1.03673 (6) | 1.02878 (6) |
| Cartpole epochs E5 | 1.05350 (6) | 1.07145 (6) | 1.03255 (6) | 1.03266 (6) |

Selected signed paired median differences of process phase medians,
in milliseconds (positive is added time). The total column is
independently aggregated from paired process total medians;
component medians are not additive.

| Host/case/path/change | Forward | Reverse | Optimizer | Validation | Total |
|---|---:|---:|---:|---:|---:|
| Xeon Quadrotor step candidate c1-E6 | +.04961 | -.21093 | +.32071 | 0 | +.15592 |
| Xeon Quadrotor step E5 c1-E6 | -.02626 | -.18226 | +.31151 | 0 | +.09549 |
| Xeon Multi epochs candidate c1-E6 | +12.66146 | +.20639 | +2.14751 | +.82077 | +18.90855 |
| Xeon Multi epochs E5 c1-E6 | -.68602 | +27.75366 | +1.76637 | -.19603 | +51.75324 |
| Xeon Multi epochs candidate c2-c1 | +2.33228 | -.83046 | -.33620 | +.09044 | -4.07926 |
| M3 Multi epochs candidate c1-E6 | -.98298 | +1.93142 | +.06975 | -.04994 | +1.20269 |
| M3 Multi epochs candidate c2-c1 | +1.56575 | +.77181 | +.18812 | +.07350 | +2.73206 |
| M3 Multi epochs E5 c1-E6 | -3.47192 | +1.71148 | +.06377 | -.17354 | -1.84656 |
| M3 Cartpole epochs candidate c2-c1 | +.10248 | +.02846 | +.00001 | +.00994 | +.14337 |

Quadrotor Xeon: pooled medians of the 42 individual trials per
build/path show optimizer/commit 0.36754 / 0.67266 / 0.66615 ms
(candidate) and 0.36209 / 0.66123 / 0.66522 ms (E5), ordered
E6/c1/c2. Paired optimizer deltas c1-E6 are positive in all six
rounds for both paths, range +282..381 us candidate and
+254..329 us E5. Reverse improves rather than regresses.
Thus the dominant diagnosed added time is optimizer/commit,
not the packed activation epilogue or reverse arithmetic.
M3 Quadrotor shows no comparable optimizer penalty, and the
total improves in all six rounds with either path.

Source verification: src/training.cpp is byte-identical across
E6, E7a, E7b, E7c1, E7c2 (Git blob
eb9cc68203009ad0f05ea788a06f60a5ba9e3ca0); src/network.cpp,
dense_kernels.hpp, packed_affine.hpp, and training_forward.hpp
are also unchanged. The optimizer timer includes copying the
parameter vector and both moments, checked optimizer arithmetic,
new snapshot validation, and commit/swap. The trace and prediction
temporaries have already been destroyed when this timer begins
(the gradient function returns first). Same source and matched
final results do not guarantee identical machine code, allocation
history, cache residency or execution conditions. Do not claim
an optimizer algorithm regression or assume a memory cause yet.

A concrete allocation-size hypothesis warrants testing: Quadrotor
has 35,204 parameters (281,632 bytes per binary64 parameter/moment
vector), old trace 397,312 bytes, compact trace 198,656 bytes.
Trace compaction crosses the size of one parameter vector;
allocation/release/reuse behavior might therefore change before
the subsequent optimizer copies, even with identical optimizer
source. Multidimensional parameter vector is 1,136,704 bytes,
trace old/new 794,624/397,312; Cartpole parameter vector 36,360
bytes, trace old/new 132,096/66,048. These are logical sizes,
not observed allocator requests, capacities or mappings.
The hypothesis is not evidence that mmap, allocator thresholds,
cache misses or page faults explain the measured differences.

Wide epochs: Xeon candidate c1 loss is concentrated in forward,
whereas forced sample-major c1 also shows a large reverse cost
and loses every round. M3 candidate c2 adds forward/reverse cost
and loses 6/6 vs c1; M3 E5 path largely avoids the added c2
elapsed penalty. Instrumented Xeon candidate c2 vs c1 wins 3/6
(median 1.00503), unlike the earlier uninstrumented 0/6 wins.
Do not collapse instrumented and uninstrumented ratios or assert
a consistent c2 regression on the basis of the phase run alone.
Cartpole remains a positive control on both paths/hosts.

M3 paired RSS medians for multidimensional epochs c1-E6 and
c2-E6 are +584/+560 KiB candidate and +1664/+1632 KiB E5.
This again localizes the whole-process high-water change
before c2, not to an allocation site. Xeon corresponding
candidate values -10/0 KiB, E5 0/0. RSS includes oracle and
instrumentation effects and cannot establish retained trace
capacity or live allocation peaks.

Decision: keep E7 open, do not roll back c2 or rewrite the
optimizer based on these measurements. Next isolate E7a and
E7b versus E6 and c1 on the affected workloads with the same
common harness and phase/path controls. For Quadrotor prioritize
the Xeon optimizer/commit anomaly: determine whether it first
appears with compact storage, check emitted optimizer code
and linked symbol identity, and use separate local allocator/
page-fault diagnostics to test the concrete size/reuse hypothesis.
If the cost appears with c1, distinguish storage effects from
changes in the generated reverse code. Use matched uninstrumented
runs to qualify any actual refinement. For multidimensional
epochs, distinguish the earlier forward/reverse cost and c2
epilogue call/locality effects from the optimizer anomaly;
retain the Cartpole control. Scope allocator diagnostics to
this regression and keep comprehensive allocator accounting
in E12. No system-wide tuning, host-specific dispatch, weaker
arithmetic checks, CI timing or premature E8. This commit
records evidence only; no numerical code changes.

### E7d5a earlier-change onset and optimizer code/page-fault diagnostics (2026-12-31)

Parent `d07e24f4cbda47eb563e0c544854d76f330987e8`: 18/18 CI checks successful at
preparation; no reported failure. Extend the existing E7 diagnostic
collector, retaining the already-qualified harness and runtime
sources. Supplying E7a and E7b build directories together with
E7c1 and --phase-diagnostics selects four-arm onset isolation:
E6 d1efd040864f9e58244a7da7ee3555ff975cd117,
E7a abb38397e2aa8c99bc85edaa30cccc8c802b2009,
E7b 79b0649920675a23ada7614e06485da954089bda,
E7c1 8ef1d68215d64935547817a241636e9b6c22302a.
Current E7c2 checkout supplies only the common harness/collector.
Reuse E6/E7c1 binaries; create two independent Release worktrees
using the same generator, compiler, hook and settings. Verify
pinned runtime trees, distinct builds/loaded libraries, artifact
hashes, exact fingerprints within host across revisions, paths
and rounds, raw phase records and validation work. Verify the
common harness checkout is clean and unchanged during collection.

Use the same eight E7d4 B64 Tanh phase/path cases. Four rounds
using a four-sequence Williams design, each sequence once per
case, offset by case. Every arm occupies each launch position
once and every directed adjacent pair occurs once; two forward
and two reverse case traversals. Verify design balance before
launch and exact execution afterward. 128 measured processes,
32 four-arm blocks, 896 raw phase trials per host. Record all six
pairwise elapsed ratios and signed phase-median differences.
No new performance claim; retain E7d3 uninstrumented evidence.

For each measured process collect RUSAGE_CHILDREN differences
across the single reaped child: user/system CPU seconds,
minor/major page faults and voluntary/involuntary context
switches. Record inherited allocator environment without
changing it. Whole-child counters include preparation, warmups,
oracles and teardown; they cannot localize faults or allocations
to optimizer/commit or establish allocator causation. No RSS
subtraction from cumulative rusage. This is observational
memory evidence, not the controlled allocator experiment.

On Linux, additionally identify the training.cpp object from
the recorded compile command, record its SHA-256 before/after,
and after measurements save relocation-aware disassembly and
symbols for that object plus disassembly and ordinary/dynamic
symbols for the actually loaded ANN library, using available
objdump/nm. Record command status, versions, output hashes
and missing tools. Examine the optimizer implementation,
inlined helpers, calls and relocation/symbol targets; identical
source or object hashes alone cannot establish equal linked
execution, and different addresses alone are not a code
difference. No disassembly comparison or allocation measurement
has yet been performed. M3 captures whole-child counters only;
the particular emitted-code investigation targets Xeon.

Next determine the first affected revision, inspect optimizer
machine-code evidence and compare child page-fault distributions.
If the anomaly first appears with trace compaction, use a
separate focused local allocator-policy/allocation experiment
to test the size/reuse hypothesis before changing numerical
code. Keep wide epoch forward/reverse and Cartpole controls.
Do not treat instrumented timings as final performance evidence.
No new runtime code, harness changes, host-specific dispatch,
CI performance jobs or premature E8. E7-E12 and the approved
FP32/accelerator roadmap remain in force.

### E7d5b four-build onset and code/page-fault evidence (2026-12-31)

Both supplied E7d5 archives were read directly; independently
computed SHA-256:
- Xeon: 1188a961920954a2fb3e8c96bbe7e955329f3029deb91c9271164afc7d51289d
- M3: 0dcd65b472de0398b1d4a21b5038dd0ee193f292d946ac0463d113fd2cdde46c

Both campaigns completed: 256 successful measured processes,
1792 individual phase trials, 64 matched four-arm blocks.
Reconstructed raw phase sums/residuals, total min/max/median/MAD/p95,
all six elapsed contrasts and signed phase-median differences.
Verified shape, parameter count, batch, seed, workers, sample/warmup
counts, path and candidate markers, RSS, raw workload/result/dataset
fingerprints and manifest equivalence across revisions, paths and
rounds. Verified four balanced positions and all directed adjacent
arm pairs per case. Fixed epochs report five epochs and 80 updates;
every measured epoch trial has 80 training calls. Checked loader
paths in raw before/after logs, matching manifest probes. The
fingerprint is for the final verified trial. Both record the same
common harness/hook hashes as E7d4; collectors differ due to the
object-path fix. Both report empty inherited allocator environment.
Executable, library and object hashes are reported by the
collector; the actual binaries are not included. No claim of
independent binary hashing or hermetic attestation.

Xeon Quadrotor B64: pooled phase medians across 28 measured
trials per revision/path (ms), and median whole-child minor faults
across four processes per revision/path:

| Path/revision | Forward | Reverse | Optimizer | Minor faults |
|---|---:|---:|---:|---:|
| Candidate E6 | .79926 | 1.81014 | .38950 | 1794.5 |
| Candidate E7a | .73669 | 1.47762 | .36971 | 1793.5 |
| Candidate E7b | .71827 | 1.57414 | .36715 | 1794 |
| Candidate E7c1 | .78937 | 1.45825 | .66219 | 3794.5 |
| E5 E6 | 1.10807 | 1.65982 | .35077 | 1793.5 |
| E5 E7a | 1.10214 | 1.44318 | .35930 | 1794 |
| E5 E7b | 1.09014 | 1.57187 | .36805 | 1794 |
| E5 E7c1 | 1.09439 | 1.44986 | .66450 | 3795.5 |

The optimizer anomaly begins at E7c1, not E7a or E7b.
E7c1 versus E7b optimizer pooled median increases ~80.4%
candidate and ~80.5% E5. Every paired optimizer difference
is positive: +288.5..385.3 us candidate and +298.2..397.8 us
E5. Whole-child minor fault differences are +2000..2001 and
+2001..2002 respectively, with zero major faults on Xeon.
All eight E7b/c1 elapsed comparisons lose. E7a improves E6
all eight times; E7b loses to E7a all eight times but does
not exhibit the optimizer/fault discontinuity. M3 optimizer
medians stay near .100 ms and Quadrotor faults near 640-650
per child across the four revisions. One early M3 process is
noisy; retain it and all other observations.

Xeon emitted-code evidence: verified SHA-256 of every archived
disassembly/symbol output and stderr against manifest, all
commands successful. The training.cpp object SHA-256 is
reported identical before/after and across all four revisions:
a552ee34dfd04dd2735bba71c21986916bf8968bd1629f7de63ee09242805923.
Independently compared relocation-aware object disassemblies:
identical except the object filename header; object symbol
tables identical. Linked train_batch_impl hot and cold bodies
also have identical instruction/operand sequences after
normalizing direct branch/call addresses to named targets and
RIP-relative relocation displacements (including unnamed
read-only-data offsets); 786 and 326 parsed instruction lines
respectively. This does not independently verify bytes of
referenced constants, all callees, dynamic binding or cache/
layout effects. No evidence of changed optimizer instructions
explains the onset; memory history becomes the priority.

Xeon multidimensional B64 five epochs: E7c1 vs E7b loses all
four rounds on both paths (paired median b/c1 .97882 candidate,
.95578 E5). Added minor faults are +55545..55550 candidate
and +61997..61998 E5 per whole child. Paired median phase
deltas c1-b: forward +14.7801 ms, reverse -2.4191 ms candidate;
forward +1.0809 ms, reverse +22.2069 ms E5. By contrast the
single-step multidimensional workload has ~290 fewer faults
and near-parity or improved c1 elapsed median vs b. Cartpole
epoch control has fewer faults (~2289 candidate, ~150 E5)
and improves c1 vs b in all eight comparisons. Thus do not
infer a universal effect of compact storage. M3 multidimensional
candidate epoch c1 versus b improves all four rounds, but c1
RSS median 19736 KiB versus b 18032 KiB; candidate step
20480 versus 19264 KiB. RSS is whole-process high-water,
not allocation size or direct evidence of a leak. M3 data
also show some major faults; do not compare OS fault counters
as if their semantics were identical across hosts.

Decision: E7c1 is the revision at which the Xeon optimizer
and minor-fault discontinuities appear. Strong evidence for
an indirect memory-management effect, not yet proof of
mmap/threshold/reuse or phase-specific fault attribution.
Next E7d6 prepare a narrowly scoped controlled Linux allocation
experiment on E7b/E7c1 (Quadrotor step both paths, multidimensional
epochs, Cartpole control). Use unchanged existing binaries,
balanced matched arms and explicitly recorded per-child glibc
allocator settings, default versus a fixed mmap threshold
chosen to test the trace/parameter-size crossover, with no
system-wide setting changes. Distinguish direct allocation
evidence (e.g. separate mmap/munmap/brk tracing if locally
available) from whole-child faults and instrumented phases.
Do not use syscall-traced times as performance evidence; no
privileged tooling required. Do not prescribe glibc environment
settings in production. If evidence supports allocation-history
causation, design reusable operation/session scratch or another
shared, bounded lifetime solution preserving rollback, thread
safety, numerical semantics and compact logical traces; qualify
with uninstrumented matched runs. E7b reverse cost and c2
epilogue cost remain separate issues. Do not repeat the broad
matrix or advance to E8 before resolving the gate. No runtime
change, CI performance run or host-specific dispatch in this
increment.

### E7d6a controlled glibc allocation intervention (2026-12-31)

Parent `572303489c0590f2f32dcbf90a914e206fc82f8c`: 17/18 CI checks successful at
preparation; no reported failure. Reuse E7b and E7c1 pinned
Release binaries and common harness on Xeon W-2155 only.
Add run_engine_e7_allocator.py, using existing build, loader,
phase/raw-trial and fingerprint validators. No runtime or harness
change. Compare a clean inherited default allocator environment
with a single child-only setting:
GLIBC_TUNABLES=glibc.malloc.mmap_threshold=524288.
The GNU C Library manual documents that setting this threshold
disables its dynamic adjustment, and smaller allocations may
still be mapped:
https://sourceware.org/glibc/manual/latest/html_node/Memory-Allocation-Tunables.html
The 512 KiB fixed threshold places both Quadrotor logical trace
sizes (388/194 KiB) and parameter/moment vectors (about 275 KiB)
below it, whereas the multidimensional old trace (776 KiB) and
parameter vectors (about 1110 KiB) are above it and the compact
trace (388 KiB) is below it. Cartpole is the small-size control.
This is a test of sensitivity to the dynamic allocation policy,
not proof of particular allocation routes; glibc rounding,
reuse, arena state and coupled trim-threshold behavior matter.
No system-wide or production tunable is prescribed.

Select Quadrotor B64 step, Multidimensional B64 five epochs and
Cartpole B64 five epochs, candidate and forced E5 for each.
Four arms (revision x allocator policy), four Williams sequences
per case, 96 measured processes, 24 matched blocks and 672
phase trials. Match fingerprints across revisions, policies,
paths and rounds; preserve all raw timings, whole-child CPU,
fault and context-switch counts, RSS, phase medians and paired
contrasts. Record the difference of revision differences under
fixed versus default policy for time, each phase and minor faults.
Reject external allocator/loader overrides; record glibc version,
page size, per-child settings and host/GPU/energy metadata.
Retain existing distinct build and before/after library probes
(default environment), hashes and exact schedule verification.
No claim that whole-child counters localize a specific fault.

If available, run strace after the timed campaign on all four
arms for each of the three candidate workloads, collecting
mmap/munmap/brk/mremap/madvise calls, arguments, returns and
raw outputs. The tracer itself retains default settings; -E
sets the inferior's fixed policy. Verify completed traced
workload/result fingerprints, retain failed trace evidence,
do not use syscall-traced times or resource counters in the
paired timing comparison. Missing trace evidence is explicitly
recorded. Syscalls alone do not identify individual malloc/free
sites, phases, or live allocation peaks. No privileged operations.

Next assess whether the fixed threshold removes the excess
faults and optimizer time at E7c1, and whether the same effect
appears in wide epochs or only selected workloads. Use syscall
sizes and counts to check the proposed mechanism where possible.
If supported, design bounded reusable scratch/lifetime changes
without allocator dependencies, retaining compact logical traces,
rollback and numerical semantics. If not, investigate alternative
allocation/cache mechanisms. Keep earlier reverse and c2 costs
separate. Qualify actual runtime changes with uninstrumented
matched benchmarks; no M3 repeat for this glibc-specific
experiment, no CI timing, no E8 advancement. The collector has
not been executed on the target host at preparation.

### E7d6b controlled allocator evidence (2026-12-31)

Archive ann-e7-allocator-xeon.tar.gz independently read and hashed:
55a0205882b009d52ae0531358e55babf8dfe005aac2bafc42c04a968e1deda0.
Measured collector checkout `99bdca19d5f4f0155206f6a1d88a9203fe03b3a3`: 18/18
CI checks successful at verification. Xeon W-2155, glibc 2.39,
4096-byte pages, GCC 13.3, Unix Makefiles, Release -O3 -DNDEBUG.
Both builds have matching normalized compile commands, compiler,
CMake configuration and dependency pins; source tree IDs match
GitHub E7b and E7c1. Default environment is clean; fixed512 records
only glibc.malloc.mmap_threshold=524288. Governor schedutil at both
endpoints. No continuous frequency/thermal evidence.
Archive contains logs and manifest, not executables or libraries.
Binary hashes are reported rather than independently recomputed.
Default-environment before/after loader records match and identify
distinct libraries; raw loader logs contain the expected paths and
fingerprints.

Campaign complete: 96/96 successful measured processes, 672 phase
trials, 24 four-arm blocks. Independently reconstructed per-trial
phase sums/residuals, all min/max/median/MAD/p95, six contrasts per
block and revision-by-policy interactions. Checked workload settings,
path/panel markers, RSS records, exact execution order and all final
trial fingerprints across revisions/policies/paths/rounds. Every
fixed epoch trial reports 80 training calls; final records five
epochs, 80 updates. No major faults in measured children.
All 12 optional strace runs completed and archive file hashes match
their manifest entries; traced workload/result digests agree with
the timed runs. No traced timings used below. Fault counters cover
whole child lifetime, not only timed work.

Paired median elapsed ratios, E7b/E7c1 (wins out of four), and
median paired whole-child minor-fault difference E7c1 minus E7b:

| B64 Tanh workload/path | Default ratio | Fixed512 ratio | Default fault delta | Fixed512 fault delta |
|---|---:|---:|---:|---:|
| Quadrotor step candidate | .903555 (1) | 1.075414 (4) | +2000 | +20.5 |
| Quadrotor step E5 | .911497 (0) | 1.061994 (4) | +2000 | +20.5 |
| Multidimensional epochs candidate | .994043 (0) | 1.011198 (4) | +39916.5 | -98686.5 |
| Multidimensional epochs E5 | .958346 (0) | 1.016898 (4) | +70420.5 | -98680 |
| Cartpole epochs candidate | 1.057335 (4) | 1.110471 (4) | -2696 | -9833 |
| Cartpole epochs E5 | 1.023055 (4) | 1.070204 (3) | -140 | -6480 |

Quadrotor: paired median optimizer/commit difference c1-b changes
from +351.53 to +0.57 us candidate and from +352.06 to +7.89 us E5.
Pooled individual-trial optimizer medians in ms (28 per cell):

| Path | b default | c1 default | b fixed | c1 fixed |
|---|---:|---:|---:|---:|
| Candidate | .41547 | .69265 | .40203 | .39748 |
| E5 | .39312 | .68074 | .39126 | .40370 |

Fixed512 reduces c1 elapsed median by 15.73% candidate and 14.75%
E5 (paired within revision). b changes +0.34% and -0.20%.
c1 wins all eight fixed-policy comparisons versus b. The excess
minor-fault difference is reduced by about 99% on both paths.
Retain the one default candidate win and all other observations.
Together with unchanged optimizer code evidence from E7d5, this
controlled intervention strongly supports an allocation-policy
mediated cost; not a new optimizer algorithm regression.

Multidimensional: fixed512 reverses the relative regression in
all eight matched comparisons, but worsens ABSOLUTE elapsed time
of b and c1 respectively by 29.30%/27.00% candidate and
24.28%/17.21% E5 (paired median fixed/default ratios).
Pooled candidate totals in ms: 815.10/821.03 default versus
1053.26/1042.21 fixed (b/c1). Whole-child median minor faults:
227923.5/267840 default versus 1163692/1065005.5 fixed.
Consequently the fixed threshold is not a generally beneficial
policy, and the relative reversal must not be called an absolute
improvement. Cartpole remains a positive control; one adverse
fixed-policy E5 round is retained.

Separate syscall traces (one process per candidate arm, all
counts include setup/warmups/oracles/teardown):
- Quadrotor: default b/c1 have 16/57 brk calls, with 1/10
  downward changes in returned break addresses; fixed 20/21
  calls, 3/3 downward changes. Default anonymous mmap requests
  of 282624 bytes occur 10/13 times, with matching unmap counts;
  trace-size-class requests 401408 (b) and 200704 (c1) occur
  once each. None of these sizes occurs under fixed512.
- Multidimensional: default b/c1 have 1121/1343 brk calls,
  268/335 downward changes; both have 8 anonymous maps of
  1138688 bytes. Under fixed512 each has 3663 maps of 1138688
  bytes and 36 of 528384 bytes, with matching unmap counts.
  b additionally has 720 anonymous maps of 798720 bytes and
  matching unmaps, absent in c1 (consistent with 80 steps x
  nine warmup/measured trials and the old logical trace size).
  c1 still has 1290 brk calls, including 640 downward changes
  of 397312 bytes; b has 8 brk calls, no downward changes.
- Cartpole: default b/c1 have 575/44 brk calls; fixed512
  2069/83. c1 retains far fewer faults than b in both settings.

The syscall counts and requested sizes directly establish
different memory acquisition/release behavior. Size associations
to C++ buffers are consistent with their logical sizes, not
site-level allocation attribution. No stack traces or phase-local
fault counters. The glibc setting changes threshold adjustment
and can affect heap trimming as well; do not identify mmap alone
as the sole cause. Whole-process RSS is not live scratch or
allocator accounting. No policy change for users or deployment.

Decision: stop expanding the allocator-policy experiment. Proceed
to a portable reusable-scratch/lifetime refinement, keeping
activation-aware compact traces, numerical checks, rollback,
independent sessions and safe concurrent read-only operations.
First inspect exact ownership, public interfaces, trace and
gradient return lifetimes, and optimizer snapshot/moment copies.
Separate reusable non-observable working buffers from checkpoint
state; do not retain unbounded capacities or use mutable global
or thread-local scratch as a shortcut. Start with the narrowest
training path change that demonstrably removes repeated large
allocations/releases, with explicit scratch ownership and
bounded capacity policy. Preserve standalone differentiation and
inference semantics; consider later reuse in them only if warranted.
Qualify failures, reset/copy/move/session semantics and capacity
behavior functionally. Then use focused default-allocator matched
runs on Xeon and M3 with E6 and current E7 controls; include
Quadrotor, multidimensional epochs and Cartpole, both paths,
and numerical oracles. Keep phase/allocator evidence separate
from uninstrumented performance gate. Earlier reverse and c2
epilogue costs remain open; no blanket reversion, E8 advancement,
external CPU backend, or CI timing. This increment records
evidence and next design gate only, no runtime changes.

### E7d7a bounded reusable training trace values (2026-12-31)

Parent `dbc52367648c89cb72e6c1b55e1a4283a4cdbb46`: 18/18
CI checks successful at preparation. Begin the portable lifetime
refinement with the dominant identified trace allocation, not an
optimizer rewrite or a platform-dependent allocator policy.
NeuralTrainingSession owns one private reusable vector of binary64
trace values. The shared compact ForwardTraceBatch borrows this
storage exclusively during a training operation; all active affine
and activation slots are written before reverse or prediction reads
them. The two traversal paths and diagnostic/ordinary entry points
share the same implementation. Keep the existing compact layout
and Softplus preactivation exception, checked affine arithmetic,
loss and reverse operations, optimizer code, checkpoint values
and update/rollback order. Standalone VJP and inference keep their
operation-local storage; const loss_batch does not touch the cache.

Retain at most 1 MiB of vector element capacity per training
session (131072 binary64 values). This initial engineering bound
covers the compact B64 trace sizes in the affected cases and
limits idle retention; it is separate from the E6 dispatch policy.
Do not grow geometrically past the cap; if even a fresh vector
has excess capacity, use it operation-locally. Oversized valid
operations use local storage and release the old cache. Smaller
requests reuse adequate capacity; all active slots are overwritten,
so previous or partially failed forward values cannot enter a
successful result. Offset metadata and other temporary buffers
remain operation-local. No global, thread-local or shared cache.
The cap concerns retained trace-vector element capacity only,
not allocator overhead, temporary growth peaks or total session
memory. One session remains sequential for mutation; independent
sessions and existing const operations do not share scratch.

The scratch cache is not checkpoint state. Fresh construction,
checkpoint restore and session copies start cold; move transfers
the vector and reset by assignment from a fresh session clears it.
The private object layout changes (rebuild C++/Python consumers);
public method signatures and checkpoint representation do not.
No attempt to reuse snapshot, parameter-gradient, prediction,
optimizer or moment buffers yet. In particular the trace buffer
now survives through optimizer update instead of being freed
before it; the allocator-history effect must be measured even
for cold single-step operations. Repeated same-session updates
reuse the allocation, but a benchmark that reconstructs a session
in each preparation does not measure that amortization.

Add direct tests for aliasing, smaller/re-expanded batches, retained
capacity and oversized fallback; training tests compare warm
and fresh-checkpoint sessions bitwise (loss, parameters, both
moments and step count), mixed Softplus/ReLU trace paths, changed
batch size, post-forward loss failure, recovery, copy, move,
reset and const loss behavior. Existing checked overflow and
frozen-layer tests remain applicable. No numerical code change
in the optimizer. No speedup or peak RSS improvement claimed
from the storage change alone. Next qualify CI and prepare
focused default-allocator comparisons with cold steps and
repeated same-session work, including E6/current E7 controls,
both hosts and phase evidence where useful. Further workspace
reuse should be driven by those results, not introduced in a
single broad refactoring. E7 performance gate stays open;
earlier reverse and c2 epilogue issues remain separate. No
CI performance execution or E8 advancement.

### E7d7b default-allocator matched reusable-trace qualification (2026-12-31)

Parent test-only shadowing fix `539f0dd1b32fe22592c2d9af414c58a8724781c6`: 17/18
CI checks successful at preparation, no known failure. E7d7a runtime
is unchanged. Extend the existing shared E7 collector with a separate
--e7c2-build-dir mode, comparing qualified E6, historical E7c2
(268a79da37e1b4a8f55961b03e0ba511098ebc8c) and current reusable
trace runtime (ff4c7ff0c7bbceaa57e47c8b9a6b449a588d1c81).
Pin runtime/dependency trees; allow subsequent test and document
changes. Use the same common benchmark source, hook, independent
worktrees, matching Release configuration and compiler commands,
actual loaded library probes and artifact hashes. The historical
E7c2 binary must be built separately before rebuilding the current
checkout; do not identify an old main binary as the new runtime.
Existing historical modes retain their schedules and validation.

Fifteen B64 training cases: Quadrotor, Multidimensional and
Cartpole Tanh single steps and five fixed epochs, each in both
production candidate and forced sample-major paths; Stress Tanh
step and Cartpole Identity/ReLU steps as candidate controls.
Each epoch trial is 1024 examples, batch 64, five epochs, 80
updates, starting with a fresh session and then reusing it.
Each single-step trial starts with a fresh session, so it tests
cold allocation/lifetime effects rather than amortized reuse.
Epoch timing includes the first update, subsequent updates, batch
construction and final validation; do not infer isolated warm
step latency by subtracting unrelated medians.

Six balanced permutations, 270 measured processes and 90 matched
three-build blocks per host, seven measured trials and two warmups
per process (1890 raw trials). Require matching workload/result/
dataset fingerprints and validation records across revisions,
paths and rounds; preserve all three ratios, raw trials and RSS.
Record whole-child CPU time, minor/major faults and context switches
on both hosts, without attributing them to individual phases or
allocation sites. Reject inherited allocator overrides (including
GLIBC_TUNABLES and MALLOC_/Malloc variables) in reuse mode. No
glibc intervention or profiling in the uninstrumented comparison.
A separate optional phase-diagnostics mode uses the identical
matrix and distinct ratio fields, not combined with uninstrumented
timing. Run uninstrumented first on M3 and Xeon; use phase mode
only if needed to localize residual costs. No benchmark or runtime
source change in this increment, no CI timing. Local collector
execution and builds are pending. E7 gate remains open; assess
whether lifetime reuse solves the observed allocation-sensitive
regressions before widening scratch reuse or addressing E7b/c2
residual costs. Preserve numerical contracts and all later gates.

### E7d7c default-allocator reusable-trace evidence (2026-12-31)

Both supplied archives read directly, independently computed SHA-256:
- ann-e7-reuse-xeon.tar.gz:
  1c07471efb3317e076058f1620234bb7388e70f02ffad202c7df48690a6fbb30
- ann-e7-reuse-m3.tar.gz:
  67028d2b24d376265d986681d07a679ca15096cc6d167b6af30e0fddf774972d

Measured checkout `66f9bd62c90f579daafa998e7648d0e969d08fce`: 18/18
CI checks successful at verification. Both campaigns complete:
540 successful measured processes, 3780 individual uninstrumented
timing trials, 180 matched three-arm blocks. Independently parsed
all 540 CSV/stderr pairs, checked workload settings and parameter
counts, path/SIMD/panel markers, raw sample identities, counts and
positivity, reconstructed min/max/median/MAD/p95 and all 540
pairwise ratios. Checked RSS and affinity/migration records, exact
executed launch and case-traversal schedule, all six permutations,
and raw workload/result/dataset fingerprints across arms, rounds
and paths within each host. Each epoch trial's final verified record
reports five epochs, 80 updates and 1024 examples. Fingerprints
describe the last verified trial, not an independent oracle for
every timed sample. Child resource counters are manifest-reported,
not independently measured by this analysis.

The three runtime tree sets match the GitHub trees of E6
d1efd040864f9e58244a7da7ee3555ff975cd117, E7c2
268a79da37e1b4a8f55961b03e0ba511098ebc8c and reuse
ff4c7ff0c7bbceaa57e47c8b9a6b449a588d1c81, respectively.
Common harness SHA-256
76a4635b77455a4eaec7f1ab1a73a2c6481906aca003621ac8afb365246474f1,
hook a56a992108f7705c02fd14130d4db4f6388e7c89275c3fbe89679563315859f0,
collector cf8ccd58f03e9ef4cbd28d0273e57dadb68aa2e31300c93c4f820289d018988f
agree between archives. Within each host, normalized compile
commands, compiler version, CMake configuration and submodule
SHAs/paths match (human-readable git-describe suffixes differ
for some M3 submodules, not the pins). Checked distinct loaded
ANN library paths and probe digests against raw before/after
loader stderr and equal manifest probes. Binaries absent, so
executable/library SHA-256 values are manifest-reported.

Xeon W-2155 GCC 13.3, Unix Makefiles, schedutil. M3 MacBook Air
Mac15,13, 4 P + 4 E cores, 10 GPU cores, Metal 4, 24 GB unified
memory, AppleClang 21, Ninja; AC power and low power mode off,
no reported thermal/performance warning in endpoint snapshots.
Both Release -O3 -DNDEBUG, empty inherited allocator override
environment. Endpoint energy records are not continuous frequency
or thermal traces. CPU workloads only.

Paired median ratios (wins out of six in parentheses). R is
the bounded trace reuse runtime. Each ratio is independently
aggregated from matched blocks, so medians are not multiplicative.

| B64 workload/path | Xeon E6/c2 | Xeon c2/R | Xeon E6/R | M3 E6/c2 | M3 c2/R | M3 E6/R |
|---|---:|---:|---:|---:|---:|---:|
| Quadrotor Tanh step candidate | .98821 (2) | 1.01856 (5) | 1.00401 (4) | 1.01078 (5) | 1.00027 (3) | 1.01220 (6) |
| Quadrotor Tanh step E5 | .98372 (0) | 1.01575 (4) | .99179 (1) | 1.01294 (5) | 1.00394 (4) | 1.01754 (6) |
| Quadrotor Tanh epochs candidate | 1.12187 (6) | .98573 (2) | 1.10667 (6) | 1.00623 (6) | 1.00253 (6) | 1.00936 (6) |
| Quadrotor Tanh epochs E5 | 1.08101 (6) | 1.03551 (5) | 1.13232 (6) | 1.01257 (5) | 1.00039 (3) | 1.01275 (6) |
| Multidimensional Tanh step candidate | 1.00434 (5) | 1.04847 (6) | 1.05388 (6) | .99736 (1) | 1.00013 (3) | .99693 (1) |
| Multidimensional Tanh step E5 | 1.03979 (6) | 1.03534 (5) | 1.08965 (5) | 1.00094 (5) | .99871 (1) | .99997 (3) |
| Multidimensional Tanh epochs candidate | .98571 (0) | .99163 (1) | .97650 (0) | .99402 (0) | .99969 (2) | .99318 (1) |
| Multidimensional Tanh epochs E5 | .97497 (1) | 1.05945 (6) | 1.03336 (6) | 1.00043 (4) | .99804 (0) | .99612 (1) |
| Cartpole Tanh step candidate | 1.03703 (6) | 1.00469 (5) | 1.04756 (6) | 1.03514 (6) | .98834 (0) | 1.02547 (6) |
| Cartpole Tanh step E5 | 1.03530 (4) | 1.01561 (4) | 1.04294 (5) | 1.03434 (6) | .98726 (1) | 1.02437 (6) |
| Cartpole Tanh epochs candidate | 1.05377 (5) | 1.01106 (4) | 1.05790 (6) | 1.03204 (6) | .98763 (0) | 1.01930 (6) |
| Cartpole Tanh epochs E5 | 1.03566 (6) | 1.00077 (3) | 1.04003 (6) | 1.03275 (6) | .99480 (0) | 1.02730 (6) |
| Stress Tanh step candidate | 1.01650 (6) | 1.00026 (4) | 1.00794 (5) | 1.00045 (4) | 1.00068 (4) | 1.00017 (3) |
| Cartpole ReLU step candidate | 1.15803 (5) | 1.00955 (4) | 1.16891 (5) | 1.03866 (6) | .99640 (1) | 1.03679 (6) |
| Cartpole Identity step candidate | 1.09339 (6) | .99940 (3) | 1.08301 (6) | 1.04692 (6) | .99654 (0) | 1.04328 (6) |

Aggregate paired ratio medians and wins (descriptive, not a
workload-weighted application speedup):

| Host/subset | E6/R | c2/R |
|---|---:|---:|
| Xeon all | 1.048679 (73/90) | 1.007117 (61/90) |
| Xeon steps | 1.048059 (43/54) | 1.015148 (40/54) |
| Xeon epochs | 1.057180 (30/36) | 1.003617 (21/36) |
| M3 all | 1.012753 (69/90) | .998119 (28/90) |
| M3 steps | 1.015330 (43/54) | .998184 (17/54) |
| M3 epochs | 1.009796 (26/36) | .998038 (11/36) |

Case medians favor R over E6 in 13/15 Xeon and 11/15 M3;
favor R over c2 in 12/15 Xeon and 6/15 M3. Retain all
observations, including one very slow early M3 E6 Quadrotor
step; the candidate step ratio E6/R remains >1 in all rounds
and the median is not dominated by that observation.

Whole-child minor fault pooled medians on Xeon (six processes
per cell, not paired deltas):

| Case/path | E6 | c2 | R |
|---|---:|---:|---:|
| Quadrotor step candidate | 1796 | 3792.5 | 3324.5 |
| Quadrotor step E5 | 1794.5 | 3792 | 3324 |
| Quadrotor epochs candidate | 24006 | 64792 | 55387 |
| Quadrotor epochs E5 | 28732.5 | 57427.5 | 64244 |
| Multi step candidate | 15509 | 15218.5 | 14288.5 |
| Multi step E5 | 15509 | 15218.5 | 14288 |
| Multi epochs candidate | 257507 | 267447 | 249346 |
| Multi epochs E5 | 255306 | 282995 | 249424 |

Quadrotor cold step: paired c2->R fault reduction 468.5/468
(candidate/E5), only ~23% of the earlier excess; paired
R-E6 remains +1529/+1529.5 faults. Candidate cold step reaches
near parity/slight gain vs E6, while E5 still loses 5/6
(median +0.83% time). Quadrotor candidate epochs remain faster
than E6 but c2->R loses 4/6 (median +1.45% time); E5 epochs
improve despite additional faults. Hence reuse improves the
cold-step time anomaly but does not eliminate the allocation
discontinuity or establish optimizer-phase improvement.
All Xeon major fault counts zero.

Multidimensional Xeon: paired c2->R minor fault deltas
-930 on both cold-step paths, -18101 candidate epochs and
-33571 E5 epochs. Both cold steps improve; E5 epochs recover
and beat E6 in all six rounds. Production candidate epochs
still lose all six rounds vs E6 (median +2.41% time) and
five vs c2 (median +0.84% time), despite fewer faults than
either comparator. The six c2/R candidate ratios are
1.00295, .99168, .98638, .99157, .99947, .98518; E6/R
.98686, .97790, .97440, .97776, .97524, .97073.
The residual time problem is not explained by whole-process
minor fault totals alone. M3 candidate epochs still lose 5/6
vs E6 (+0.69% time), E5 epochs also lose 5/6 (+0.39%).
M3 Cartpole candidate epochs lose 6/6 vs c2 (+1.25% time)
while retaining 6/6 wins vs E6. Cold ReLU/Identity controls
retain cumulative gains on both hosts.

M3 paired RSS medians R-c2 for Multi step -384 KiB on both
paths, epochs -1872 KiB candidate and -408 KiB E5; R-E6
still +808/+824 KiB steps and +544/+1224 KiB epochs.
Stress step R-E6 -776 KiB M3, +562 KiB Xeon; Xeon Multi
and Quadrotor paired RSS medians zero against both comparators.
The retained vector deliberately lives longer than before.
Whole-process RSS includes oracle, allocator and runtime effects;
not an accounting of live scratch or a leak detector. Cold
steps recreate sessions before each trial, while epoch trials
include cold first step and 79 later updates, dataset handling
and final validation; neither isolates warm update latency.

Decision: retain bounded trace reuse as a promising portable
increment, not yet a qualified E7 closure. Stop broad allocator
policy exploration; do not extend every scratch buffer at once.
Next run a narrowed version of the already available phase
comparison (E6/c2/R, default allocator, same binaries and
common harness): Quadrotor cold step both paths on Xeon,
Multidimensional epochs both paths on both hosts, Cartpole
epochs both paths as control, and Quadrotor candidate epochs
on Xeon to inspect its incremental cost. Use matched balanced
orders, phase and whole-child fault evidence; keep it separate
from these uninstrumented results. Specifically test whether
remaining Quadrotor optimizer/commit cost and the Multi
candidate epoch forward/reverse/validation cost persist.
If justified, refine scratch lifetimes or epilogue/reverse
implementation narrowly, preserving compact layout, rollback,
bounded ownership and numerical equivalence. Qualify changes
with targeted default-allocator uninstrumented comparisons.
No blanket reversion, host-specific allocator/dispatch policy,
CI timing, external CPU backend or premature E8. E7b/c2
residual costs remain open. No runtime change in this evidence
update.

### E7 closure with performance reservations; E8 opening (2026-12-31)

Following the maintainer's decision to continue the roadmap rather
than pursue small residual regressions, supersede the further E7
diagnostic gate proposed at the end of E7d7c. The parent
`e4d8ed2fcaddc5b5fab2820f35914837a0034f07` has 18/18 successful CI checks. Retain all E7
runtime changes, including bounded reusable trace values. E7 is
closed for development with performance reservations, not a claim
of monotonic speedup or a resolved allocation discontinuity.

Preserve the measured evidence in E7d2 through E7d7. In particular
the final sequential reuse candidate loses all six Xeon
Multidimensional production epoch rounds against E6 (+2.41%
median time), and five of six M3 rounds (+0.69%). M3 sample-major
epochs are +0.39%; Xeon Quadrotor sample-major cold step is +0.83%.
The Xeon Quadrotor cold-step fault excess remains, and M3
multidimensional RSS remains above E6 despite the reuse improvement
against c2. These are known residuals, not dismissed as noise.
The comparisons had exact final verified trial fingerprints and
the aggregate training results favor E7 over E6 on both hosts.
Do not require every individual benchmark to improve at every
increment, and do not invent a universal acceptable regression
percentage. No further standalone E7 profiling run is required
now. Revisit multi-epoch handling in E10 and the residuals,
memory accounting and full matched qualification in E12; retain
the prior sequential artifacts and workload controls. Reopen
earlier only on evidence of a material structural or numerical
problem. No external CPU engine, allocator-specific production
policy, CI timing or weakened arithmetic checks.

### E8a bounded independent-row parallel inference candidate

First introduce a private explicit parallel sample-major producer,
using the existing pinned Threading
`dbaf62b1956de605433bc392017bdf6a73942c65` rather than std::async,
new native threads or a second persistent scheduler. Its
`parallel_for` accepts a caller-owned ThreadPool, per-call lane
limit and optional shared ConcurrencyBudget. The existing managed
ThreadManager owns a private pool and offers tracked tickets and
TaskGroup support, but this pin does not expose a parallel_for
overload for the manager. Do not construct a fresh pool inside
ANN operations or change the shared dependency to work around
that gap. E8a is an explicitly controlled private experiment;
public inference, training and the historical E5 control remain
unchanged.

Partition independent input rows into at most the specified
lane limit (including the caller), available pool lanes and
ceil(samples/minimum_block_rows) balanced contiguous blocks.
The minimum block size is a scheduling-granularity hint rather
than a dispatch threshold or hard minimum on each balanced
partition. Allocate one parity LayerScratch per executing block
and use the existing checked forward for every row, writing
into distinct elements of a pre-sized outer result vector.
Validate input rows before launching. Zero worker/single block
cases reuse the original serial producer. Use the existing
Threading scoped rounding-mode mechanism with the caller's
reported rounding mode; no new guarantee of nondefault rounding
or full floating-point-environment equivalence is made. Join
every task before returning or propagating failure; partial
results cannot escape. Optional shared nonblocking permits
constrain extra submitted lanes; they do not reserve physical
cores or constrain unrelated clients. No numerical reduction,
new arithmetic, change of snapshot ownership, or data shared
between independent operations. Scratch cost is proportional
to the bounded number of executing blocks and the model's
two parity widths, not the batch size times the widths; returned
output rows are not scratch. No tuned grain, performance claim
or new public concurrency setting yet.

Add focused C++ tests on 0/1/3 worker pools for bitwise row
equivalence to the serial sample-major producer with mixed
activations and 17 rows, uneven partition tails, one/multiple
lanes, small/large grain, exhausted and available shared permits,
empty batch, invalid limits, malformed/nonfinite input, overflow
in the last row, permit restoration and successful reuse after
failure. Test and cross-platform qualification pending.

Subsequent E8 steps:
- E8b: agree managed scheduling/admission contract on the existing
  Threading interface, including nested work and concurrency-zero
  serial path. Extend the independent-work producer to packed
  forward and training trace production without multiplying
  full-batch trace allocations or discarding packing reuse.
- E8c: design bounded parallel reverse and gradient reduction.
  First preserve the existing increasing sample accumulation and
  checked intermediate arithmetic; arbitrary block reduction
  can change rounding and which intermediate overflows are
  detected. Any alternative grouping requires an explicit,
  separately qualified numerical/failure contract, not just
  repeatability with a fixed worker count. Bound active partial
  gradient storage by parameter count and admitted lanes; avoid
  unbounded per-sample full gradients.
- E8d: integrate transactional training and independent inference,
  shared worker budgets, failure joining and serial fallback;
  qualify deterministic results, frozen layers, overflow,
  rollback, concurrency/nesting and sanitizers. Enable automatic
  dispatch only after local evidence identifies useful shapes and
  work sizes. Prefer a single shared scheduling abstraction and
  no per-session pool or nested oversubscription.
- E8e: maintainer-local Release worker/batch/shape scalability
  and memory/latency campaign versus the qualified E7 sequential
  baseline, including effective 1/2/4/8/16 and available maximum
  worker budgets where supported. Separate measured speedups
  from correctness and allocation evidence; preserve the
  sequential path for small work and reference comparisons.

This is an initial implementation, not parallel training or
production multithreaded dispatch. E9-E12 and the approved
native CPU FP32-before-Metal roadmap remain in force. No
performance execution in CI.

### E8b1 shared managed block admission (2026-12-31)

The E8a runtime and registry-initialization test fix at
`f9a0ae01594886866904c245ad7548e248c8370e` passed all 18 CI checks, including ThreadSanitizer
and AddressSanitizer/UBSan. Keep the existing Threading pin.
Establish the managed scheduling contract before changing packed
or traced forward. Add a private ThreadManager overload of the
independent sample-major inference candidate, requiring a
caller-owned ConcurrencyBudget shared by nested work. Both the
explicit ThreadPool and ThreadManager paths now use one internal
IndependentBlockPlan with TaskGroup tracked submission and
targeted cooperative join, rather than a separate managed
scheduler or duplicate forward implementation.

The plan computes the block bound from worker availability,
caller-inclusive lane limit and the existing grain hint; obtains
additional permits nonblockingly before partitioning, and uses the
actual admitted block count for balanced row ranges. No available
permit, concurrency zero or unavailable caller rounding selects
the original serial sample-major producer. Every additional lane
keeps one permit until all children have joined. Each executing
block has independent parity scratch; row writes remain disjoint
and use the existing checked forward. Scope rounding mode with
Threading on each parallel block. Preserve caller-first exception
propagation followed by fork-order errors, and join submitted
children also on submission failure. Unlike the prior parallel_for
early-stop flag, admitted independent blocks may finish their
work on error; no partial result escapes. No reduction or numerical
reassociation is introduced. Scheduler and budget must outlive
the operation; keep worker configuration stable during each call.
The shared budget bounds submitted lanes, not external callers,
physical cores, or unrelated clients. No global mutable ANN budget,
pool resize, or production dispatch change in this increment.

Add managed tests for concurrency zero, one worker if available,
bitwise row results, exhausted and restored shared permits, nested
tasks on the sole managed worker (ordinary future wait on the
external caller; targeted inner join), overflow from a child
block and subsequent successful reuse. Restore the manager's
previous worker configuration after the test. Existing explicit
pool matrix remains in place. The code uses the pinned
TaskGroup/ThreadManager APIs; no shared dependency changes.
New CI and local compilation are pending. Next extend this block
admission to the packed forward layer, keeping each weight panel
packed once and shared read-only, and then to training trace
production with one full-batch trace owner. Do not enable public
automatic parallel dispatch before functional and performance gates.
No benchmarks in CI, no E7 regression campaign reopening.

### E8b2 shared packed-panel parallel inference (2027-01-01)

The actual E8b1 main tip `30d26cc0a6684b50b9d8d3c25f5366ede5f2d4ed`
has 18/18 successful GitHub Actions checks (including both sanitizer
configurations). Separate Codecov statuses are red: project 96.75%
(-0.32 percentage points versus f9a0ae0) and patch 86.88% (target
97.06%); the previous tip also had red Codecov statuses. Do not equate
functional CI success with complete coverage qualification. Add explicit
caller-only and simultaneous caller/child failure checks for the E8b1
admission path; exact uncovered-line attribution and new coverage
results remain pending.

Extend the existing layer-batch inference producer, not the public
dispatch. Share the same forward_batch_layer traversal with serial
inference and the existing serial training trace producer. The default
inline runner retains the original serial arithmetic and allocates no
tasks. A private managed candidate reuses one IndependentBlockPlan
across the operation. For direct affine, partition sample rows; for
packed affine partition aligned two-sample units with only the final
odd row using the original single-row kernel. Round the row grain up
to whole pair units. Preserve pair grouping across block boundaries,
the ordered checked FMA and existing activation epilogue.

Pack each bounded weight panel once on the caller (see Goto and van de
Geijn 2008, Van Zee and van de Geijn 2015, Smith et al. 2014, already
in references.bib). All admitted blocks read this panel concurrently
and write disjoint rows; join before overwriting the panel or advancing
the layer. Keep exactly one set of parity batch buffers, one output
batch and one panel workspace; no copy of full-batch storage per worker.
Reuse the existing managed scheduler, rounding scope and shared permits;
no new dependency pin, worker pool, global budget or public setting.
Zero workers or unavailable permits execute inline. No claim that a
task wave per panel is profitable: scheduling overhead and the grain
crossover need E8e local evidence.

Add C++ tests for direct/packed equivalence bit-for-bit to their serial
paths, empty/single/odd/even samples, mixed activations, uneven panels,
grain variants, concurrency zero/one, exhausted permits, nested
cooperative join, later-layer overflow in caller/child, recovery and
invalid configuration/input. E8b2 is a private candidate; compilation,
sanitizer and coverage qualification are pending. Next E8b3 extends the
same block runner to a single-owner training trace, keeping the reverse
sweep and parameter accumulation serial and unchanged until E8c.
No CI timing, E7 reopening or automatic production dispatch.

### E8b3 managed single-owner training forward trace (2027-01-01)

E8b2 `45de9375a7f8d77ade5ac18f03cd02d445efca05` has 18/18
successful GitHub Actions checks including ThreadSanitizer and ASan/UBSan.
Both Codecov statuses recovered: project 97.00% (+0.25 points versus
30d26cc), patch 100.00% (target 96.75%). This qualifies the functional
increment, not its performance.

Introduce a private gradient candidate that uses the managed block
admission of E8b2 for all three explicit forward traversals: sample-major
(no layer path), direct layer-batch, and packed pair layer-batch.
Factor the pair-unit admission and rounding into one operation-local
helper shared with untraced layer-batch inference. For sample-major
work, each block fills its existing disjoint trace rows with the same
checked forward; for layer-batch work, reuse the same panel runner and
join before advancing the panel/layer. There is one compact
ForwardTraceBatch with fixed ownership and offsets, optionally using
the existing bounded reusable training storage. No per-worker copy of
the full trace, no additional hidden activation batch, no change to
Softplus preactivation retention or the existing 1 MiB retention cap.

Scope all managed permits to forward production only. After all
children have joined and admission is released, copy predictions in
sample order and call the loss/cotangent callback exactly once on the
calling thread. This also permits independent nested work in the
callback. The original serial reverse, checked increasing sample-order
parameter accumulation and mean division remain unchanged. Preserve
the serial sample-major fast path without adding the extra prediction
copy traversal there. Scratch may contain partial values after failure,
but cannot escape as a result; the next operation overwrites it before
use. No optimizer or public training dispatch change, no dependency
changes, no new mathematical algorithm or bibliography entry.

C++ tests exercise bitwise predictions and gradients against the
independent public VJP path, mixed activations, odd/even/single rows,
grain variants, concurrency zero/one, exhausted permits, nested managed
calls, callback thread/permit lifetime, bounded storage reuse across
batch sizes, caller/child forward overflow with no callback, callback
failure, invalid cotangents, reverse overflow and successful reuse.
CI, coverage and local performance of E8b3 are pending. Next E8c:
parallel reverse work with bounded scratch while preserving increasing
sample accumulation and every intermediate checked operation. No
automatic dispatch until the functional gates and E8e local evidence;
no CI timings or reopening E7.

### E8c1 bounded ordered-wave reverse candidate (2027-01-01)

E8b3 `63a3245ef20eadef981c1606c0915bb6cbb7eba1` has 18/18
successful GitHub Actions checks including both sanitizer jobs.
Codecov project 97.20% (+0.19 points per Codecov), patch 100%
(target 97.00%), both green. Forward trace candidate is functionally
qualified within this test scope; no measured scaling yet.

Implement the first E8c numerical reference candidate, using the
existing managed admission and cooperative join. The reverse phase
acquires permits separately, after the loss callback, with the same
caller-inclusive lane limit and sample grain. Compute independent
sample reverse sweeps with the existing overwrite-mode checked
kernel (Rumelhart et al. 1986; Baydin et al. 2018); no new backpropagation
formula or alternate CPU engine. Allocate one gradient and one
adjoint workspace per actually admitted lane, not per batch sample.
Reuse the slots across waves, including a shorter final wave. Each
successful wave joins before the caller reduces its sample gradients,
in original sample order, via the existing checked FMA with multiplier
one. Start with positive zero, keep separately rounded products,
preserve all input-adjoint checks, and divide only after the full
checked sum. For each parameter this is the same arithmetic sequence
as in the serial path. Independent failure detection order may differ
but no partial result is returned. A single admitted lane reuses the
existing fused serial reduction, without allocating per-lane gradients.

This is an explicit private experiment: the existing E8b3 forward-only
candidate stays the default control. Public VJP, training dispatch,
optimizer, trace ownership and dependency pins are unchanged. Extra
scratch is O(L*(P+adjoint workspace)) for L admitted lanes and P
parameters, independent of total batch size at fixed L; it is not the
E7 reusable trace cache. The candidate pays an extra full parameter
gradient write/read and a join per wave. Its ordered scalar reduction
may be a bottleneck; no speedup or acceptable memory footprint is
claimed. Do not select automatic dispatch based on this design alone.

Tests cover exact bitwise gradients versus the independent public
serial VJP for mixed activations, all three forward paths, zero/one/
three workers where supported, grain variants, full and partial waves,
budget exhaustion and partial admission, nested managed calls,
separate product rounding, cancellation, signed zeros, individual
product overflow, weight and bias sum overflow, unreturned input
adjoint overflow and recovery. CI and coverage pending. Next verify
the functional contract and evaluate whether the ordered reduction
needs a shared optimized implementation or a more compact representation
of independent contributions before E8d. Do not loosen arithmetic,
prematurely tune thresholds, or run timing benchmarks in CI.

### E8c2 ordered disjoint parameter-range reduction (2027-01-01)

E8c1 `e397389f2f9380f8d3879ef5f928e4d6b1714856` passed all
18 GitHub Actions checks including both sanitizer jobs. Codecov project
97.26% (+0.06 points), patch 98.70% (target 97.20%); both green.
This qualifies the ordered-wave reference functionally, not its speed.

Extend the same ordered-wave reverse producer with an explicit
experimental reduction traversal: Serial (E8b3 forward-only control),
OrderedSampleWaves (E8c1 caller-side reduction), and
OrderedParameterWaves (E8c2). Use an enum rather than two ambiguous
booleans. Keep all three private and leave production unchanged.

In E8c2, after the independent sample sweeps join, reuse the existing
admission plan to partition the accumulated parameter vector into
balanced contiguous disjoint ranges. Within each range use exactly
the E8c1 reduction body: visit the sample slots in original order,
apply the existing checked FMA with multiplier one to every parameter,
then proceed to the next sample. Join before reusing the slots for
the next wave. Thus each individual parameter sees precisely the
same arithmetic sequence, including the initial positive zero,
signed zeros, intermediate overflow checks, and final mean division.
Only independent parameters may be reordered. All sample derivatives
are still separately rounded and checked by the existing reverse
kernel. The first failing diagnostic may differ; no partial gradient
can escape. A single admitted lane uses the original fused serial path.

No additional full gradients, extra permits, per-lane trace copies,
new kernel family or dependency changes. Extra scratch remains
O(L*(P+adjoint workspace)). The reduction writes disjoint ranges of
the existing accumulator and reads the same sample-gradient slots.
The extra join per wave, memory traffic and possible boundary false
sharing are real costs. No scalar/vector speedup or dispatch threshold
is claimed. Keep E8c1 as a matched control; do not introduce a compact
delta representation or a new SIMD reduction speculatively before
measuring the existing alternatives. The underlying backpropagation
and checked rank-one derivative contracts retain their existing
Rumelhart/Baydin and dense-kernel attributions.

Run the same C++ numerical and concurrency matrix for both wave
reductions, including exact gradients, signed zeros, cancellation,
intermediate product/sum overflow, hidden input-adjoint failure,
nested calls and exhausted/partially admitted budgets. Add a five-
parameter uneven range, late bias overflow and subsequent reuse, and
reject unknown explicit reverse paths. CI/coverage pending.

Next, E8d: integrate explicit managed candidates into transactional
training and inference without enabling automatic dispatch. Qualify
rollback and frozen-layer semantics with the actual optimizer. Then
E8e local matched benchmarks must compare serial, forward-only,
caller-side ordered waves and disjoint-parameter ordered waves at
matched work and worker budgets. Select or refine only on evidence,
including memory footprint and synchronization overhead. No timing
in CI, no external CPU backend, no premature E9.

### E8d explicit managed training transaction and loss (2027-01-01)

At entry, E8c2 `19f303a4eca661eed9b420335c13441a2a77f8e8` had
17/18 successful Actions checks including both sanitizer jobs;
macOS coverage still running and no Codecov statuses available.
No known failure; do not declare full qualification yet.

Connect the explicit E8 forward/reverse candidates to the existing
NeuralTrainingSession transaction, using a private borrowed
ManagedBatchTraining configuration (scheduler, caller-inclusive lanes,
grain, shared budget and explicit reverse path). Add only an optional
private argument to train_batch_impl. The selected gradient producer
is the only change to its computation: the same target validation,
loss and cotangent callback, SGD/AdamW update, frozen parameter mask,
snapshot validation and commit remain in one implementation. All
managed work joins before the caller modifies optimizer state.
No persistent scheduler reference, new worker pool or public selector;
the E6/E7 production dispatch remains unchanged. Scratch retention,
checkpoint semantics, and failure atomicity are unchanged. Threaded
training still requires exclusive mutation of a session.

Add private TrainingAccess entry points for actual managed training
and read-only loss, the latter using the existing managed inference
producers without touching the trace cache. Thread optional diagnostic
phase totals through the existing gradient implementation and
transaction; no clocks on the ordinary path. This permits E8e matched
end-to-end timings, not just microkernel or isolated gradient timings.
No separate optimizer or loss algorithm, no new bibliography method
or dependency pin. Explicit caller-owned scheduler configuration
and permits can be reused across steps; no automatic thresholds.

Tests compare complete checkpoint parameters, both moment vectors,
step count and loss bitwise to sample-major serial training across
all three forward and three reverse choices, SGD with momentum and
AdamW, MSE and BCE logits, frozen layers, and alternating batch sizes.
Read-only loss must not alter checkpoint or trace cache. Test invalid
inputs/targets, forward overflow, loss overflow, frozen derivative
product/sum overflow, optimizer-only overflow, successful recovery,
and budget exhaustion through the actual transaction. Optional timing
path exercised without asserting wall-clock durations.

E8d is implemented, CI pending. Next E8e prepare maintainer-local
Release benchmark controls for serial production, explicit same-path
serial where useful, forward-only, ordered sample waves and ordered
parameter waves, plus managed inference and loss. Report actual
worker configuration, budget, numerical/checkpoint parity, phase
times and memory evidence. No CI timing or automatic production
dispatch before measured evidence; keep E8c1 and E8c2 as controls.

### E8e1 matched engine benchmark entry points (2027-01-01)

E8c2 `19f303a4eca661eed9b420335c13441a2a77f8e8` completed all
18 Actions checks with Codecov project 97.27%, patch 100%.
E8d's corrected tip `5fa34964df7aa8d4b594238f97ef29eb0d01ad66`
completed 18/18 including TSan and ASan/UBSan, with Codecov project
97.30% (+0.02 points as reported), patch 100% (target 97.27%).
This closes the functional E8d gate within its test scope, not E8.

Extend the existing benchmark_engine executable, not the numerical
engine or a duplicate harness. Preserve old sequential commands and
CSV format. Explicit --managed-reverse forward|sample-waves|parameter-waves
opts into the private E8 candidates with --concurrency (managed worker
count), --lane-limit (including caller) and --block-rows. The Runner
still executes a single caller; it does not introduce another pool.
One shared spawn budget is bounded by the lesser of configured
workers and lane limit minus one; verify its restoration outside
each timed trial. Report configured and maximum scheduler workers,
lane limit, grain and budget. The CSV workers field for E8 denotes
the caller-inclusive budget ceiling, not the measured active
parallelism, which can be lower because of grain, pair grouping,
batch size or runtime admission. Do not equate it with utilization.

Reuse the identical workloads, result digests, checked inference
and one-step checkpoint oracles, and epoch dataset and validation
loss. For candidate forward selection recompute the E6 panel
decision for each batch, including epoch tail and validation;
explicit e5/direct/packed-pair controls retain their arithmetic.
Managed epochs use the actual training transaction and read-only
managed validation. Support optional existing phase diagnostics
on e5/candidate training, separately from raw uninstrumented trials.
Require fixed work and one selected operation for managed modes;
time-to-target remains outside this first E8 measurement envelope.
No automatic parallel dispatch, CI timings, new dependency or
changes to the production library. Existing benchmark build CI
continues to compile the target; this is not a timing run.

Next E8e2: a local collector using the existing source/build identity,
hardware/GPU/power and result-fingerprint helpers. Compare E7 serial
production and the three managed modes at matched forward policy,
with caller-inclusive 1/2/4/8/16 and maximum supported budgets,
rotated order and repeated trials, including same-path serial
controls where needed. Separate raw timing from phase instrumentation,
report RSS and throughput; do not infer actual parallel utilization
from the budget ceiling. Use the same host for each comparison.
The current ARM64 reference host is the MacBook Air M3 Mac15,13,
4P+4E, integrated 10-core GPU Metal 4, 24 GB unified memory, not
the M2 Ultra. Record observed hardware and energy conditions rather
than assuming them. No performance claim until maintainer-local
results; no E9 or automatic dispatch yet.

### E8e2 local matched scaling collector (2027-01-01)

At entry E8e1 `f6592c3490c7523bccbbd16791a08f9f4bca5e65` had
16/18 successful Actions checks including both sanitizer jobs;
macOS Debug and Coverage queued and no Codecov statuses yet.
No known failure; do not declare full qualification.

Add benchmarks/run_engine_e8.py using the existing engine executable,
Release build/source checks, loaded-library probe, hardware/GPU and
energy capture, raw-trial verifier and phase diagnostics. Extend the
shared CSV verification helper with an optional worker-ceiling
argument (default one, preserving historical callers). No engine or
dispatch change. Compare the unchanged E7 serial production path and
three explicit E8 modes on the same executable and host, with the
same candidate forward policy; --forward-path e5 supplies a separate
sample-major control campaign. This isolates scheduling and reverse
choices without mixing revisions. Retain the single-lane managed
controls. Probe actual maximum scheduler workers and omit unsupported
caller-inclusive lane budgets from 1/2/4/8/16/max, deduplicating max.
Record the budget ceiling, not actual utilization or worker occupancy.

The initial raw screen has 16 fixed infer/train cases (small, odd,
packed and stress) and two fixed five-epoch workloads. Inference
compares serial and managed forward only, training compares all
three managed modes. Seven measured trials and two warmups per
fresh process, three default rounds with rotating/reversing order.
This is a screening design, not full positional counterbalancing.
Use --case, --lanes and --rounds for focused reruns or a smoke check;
--block-rows is an explicit grain, initially one, not a tuned policy.
The separate phases profile includes two single-step and two epoch
workloads with the same timing controls, never mixed with raw timing.
No early stopping, no change to seed, loss, batch or optimizer work.

Require bitwise result and workload digests, including final checkpoint
and both optimizer moments, dataset and epoch-validation identity,
and matched fixed work across modes and rounds. Validate raw trial
statistics or phase totals, explicit CLI identity and budget, and
before/after executable and loaded-library hashes. Preserve logs and
incremental manifest on failures; mark complete only after successful
checks. Export paired.csv and summary.csv with paired speedup,
same-mode scaling from one lane, throughput, dispersion and process
peak RSS (not allocation accounting). The logical extra gradient
bytes upper bound is L*P*sizeof(double) for the wave modes, not a
measured allocation or proof of actual admitted lanes. Epoch sample
throughput includes timed final validation. No timing in CI.

Run locally on the current M3 reference (Mac15,13, 4P+4E,
10-core GPU/Metal 4, 24 GB unified memory); actual hardware and
energy state are captured rather than hard-coded. Use the same host
for all matched cases, separate outputs for different policies,
grains and instrumented phases. A short local smoke is required
before the full campaign; this collector has not been executed on
the maintainer's machine. Example commands from a clean checkout:

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-release --target benchmark_engine --parallel
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-smoke --case cartpole-b16-train_step --case cartpole-b16-infer_batch --lanes 1,2 --rounds 1
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-screen --conditions "AC power; low power mode off"
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-phases --profile phases --lanes 1,2,4,8,max
```

Local smoke, full screen and analysis remain pending. Do not select
automatic dispatch or claim E8 performance qualification on CI
alone. Revisit only evidenced common costs; preserve E7 numerical
and failure contracts and native FP32-before-Metal roadmap.

### E8e3 M3 raw scaling screen and focused diagnostic follow-up (2027-01-01)

Evidence: maintainer-supplied e8-screen.tar.gz, archive SHA-256
`97c87c9cccf68d6e832c89a9614796f9f241bb80b7a930d86364a6a0e63b9561`.
Checkout `325cb63831c48bab982f7ba7fcf937f316409d5b`, executable
SHA-256 `4a4f22dc9cb13c96408314e6ee472fe17c01f66fdc1d869d10bc2c44628512eb`,
loaded ANN library SHA-256
`fbeed1b2d617b668b8ed222693c8b7d147e0f25365b1f6358241a5f44ac478e4`.
Corrected benchmark tip 18/18 Actions green including both sanitizers;
Codecov project 97.30%, patch unaffected and green. No CI timing.

Manifest marks complete, 624/624 unique completed processes, 208
case/mode combinations, three rounds and 4,368 positive measured
trials (seven per process; two additional warmups per process).
Rechecked trial counts and medians, case/mode identities and
workload/result/dataset/validation signatures: no mismatch.
Before/after loaded-library probe identities agree. Host Mac15,13
M3 MacBook Air, 4P+4E, integrated 10-core GPU Metal 4, 24 GB unified
memory; AC power and low power mode disabled at both endpoints,
no recorded thermal/performance warnings. This is not a continuous
temperature or frequency measurement. Budget ceilings 1/2/4/8/9,
maximum scheduler workers 8, sample grain 1, candidate E6 forward
policy. The 9-lane ceiling is not nine physical cores. Campaign
13:10:40–13:15:29 UTC, about 289 seconds. Same binary/host controls.

Median of three paired serial/candidate time ratios (higher better);
parentheses indicate min–max across three paired rounds.

| Workload | Mode and lane ceiling | Speedup (range) |
|---|---|---|
| Cartpole b16 inference | forward 9 | 0.067 (see manifest for range) |
| Cartpole b64 inference | forward 2 | 1.033 (1.030–1.220) |
| Quadrotor b64 inference | forward 2 | 1.515 (0.490–1.523) |
| Multidimensional b64 inference | forward 4 | 1.623 (1.555–1.710) |
| Multidimensional b256 inference | forward 4 | 2.578 (1.137–3.919) |
| Stress b64 inference | forward 4 | 2.168 (1.067–2.289) |
| Cartpole b64 step | forward 2 | 1.026 (1.023–1.046) |
| Quadrotor b64 step | forward 2 | 1.095 (1.093–1.107) |
| Multidimensional b64 step | parameter waves 4 | 1.625 (1.338–1.632) |
| Multidimensional b256 step | parameter waves 4 | 1.991 (1.967–2.019) |
| Stress b64 step | parameter waves 4 | 1.206 (1.130–1.337) |
| Cartpole b64 epochs | forward 2 | 1.070 (0.965–1.216) |
| Multidimensional b64 epochs | parameter waves 4 | 1.545 (1.543–1.654) |

Single-lane managed controls (38 combinations) have median paired
speedup approximately 1.0003, range of combination medians
0.9813–1.0213: no material systematic single-lane penalty observed.
Across the 40 sample-wave configurations at ceilings above one,
none wins in all three rounds; median of combination medians 0.725.
Retain sample waves as diagnostic control, not a production choice
on this evidence. Parameter waves with four lanes consistently
win for both Multidimensional step sizes, its epochs, and Stress.
Eight/nine lanes frequently regress relative to four; do not infer
core affinity or actual utilization from these results. Small-work
regressions are substantial (Cartpole b16 inference at nine lanes
about 15x elapsed time). A serial fallback is essential. Distinguish
stable wins from variable inference results and modest Cartpole gains.

Memory: Multidimensional b256 step median peak RSS 19.91 MiB serial,
20.09 MiB parameter waves 4, 25.78 MiB parameter waves 9.
Stress b64 step 64.17, 64.38 and 86.36 MiB respectively.
These are whole-process high-water marks, not live scratch
allocation estimates; pre-timing oracle and allocator reuse can mask
incremental storage. The existing logical L*P gradient bound remains.
The evidence does not establish a memory bandwidth or scheduler
bottleneck by itself.

Decision: E8 demonstrates useful scaling but is not yet a qualified
automatic dispatch policy. Do not select all available workers,
reopen E7, or change checked arithmetic. The small-block overhead,
ordered reduction cost and stress-model scaling require diagnostic
separation. Extend the existing phases profile by adding
Multidimensional b256 and Stress b64 step cases to its two prior
step and two epoch workloads. Run 1/2/4/8 lane ceilings, grain 1,
three rounds, separate from raw timing. Compare forward, loss,
reverse (including reduction and scheduling), optimizer and
validation totals; this instrumentation does not split reverse
production from reduction. If warranted, follow with a focused raw
grain sensitivity campaign (e.g. grain 4/8) and/or narrowly scoped
reverse diagnostic; no speculative alternate implementation or
universal threshold. The raw screen remains valid at its original
checkout. This follow-up changes only the collector and design
record, not the engine or dependencies. Local diagnostic execution
and cross-host production policy qualification remain pending.

```sh
git pull --ff-only
cmake --build build-release --target benchmark_engine --parallel
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-phases-focused --profile phases --lanes 1,2,4,8 --rounds 3 --conditions "AC power; low power mode off"
tar -czf e8-phases-focused.tar.gz -C results e8-phases-focused
```

### E8e4 M3 focused phase evidence and reverse-wave attribution (2027-01-01)

Maintainer archive e8-phases-focused.tar.gz SHA-256
`8cb2cf34e4a7aa2c9942484e7ccd77051fce2ae8fc9e83730726d4bc186aa1d8`.
Checkout `280cf272de951858af8c13062df80dd342768262`; executable
`4a4f22dc9cb13c96408314e6ee472fe17c01f66fdc1d869d10bc2c44628512eb`
and loaded ANN library
`fbeed1b2d617b668b8ed222693c8b7d147e0f25365b1f6358241a5f44ac478e4`
match the E8e3 raw screen exactly. Loaded-library probes agree.
At entry Actions 17/18 successful (Ubuntu GCC Coverage in progress);
both Codecov statuses green (97.30%, patch unaffected).

234/234 completed unique processes, 1,638 measured trials, 6 workloads,
13 modes/budgets, 3 rounds. Rechecked individual phase log records
against the manifest, positive durations, nonoverlapping top-level
phase sums, trial statistics and per-case workload/result/dataset/
validation identity; no discrepancy. M3 Mac15,13, 4P+4E, GPU 10 cores
Metal 4, 24 GB, AC power and low power mode disabled at endpoints;
no recorded thermal/performance warning. Duration 225.5 seconds.
Instrumented results are not merged with uninstrumented timings.

Median across three process medians, milliseconds (independent phase
medians need not sum to total). Four caller-inclusive lanes:

| Work | Serial forward/reverse | Sample waves forward/reverse | Parameter waves forward/reverse | Parameter waves total (serial total) |
|---|---|---|---|---|
| Quadrotor B64 step | 0.458 / 0.994 | 0.374 / 1.523 | 0.362 / 0.804 | 1.262 (1.553) |
| Multidimensional B64 step | 1.675 / 4.068 | 1.044 / 5.319 | 1.151 / 2.670 | 4.238 (6.208) |
| Multidimensional B256 step | 6.738 / 16.965 | 2.268 / 21.292 | 2.439 / 9.792 | 13.030 (24.201) |
| Stress B64 step | 6.236 / 16.049 | 3.056 / 24.859 | 3.008 / 13.262 | 18.296 (24.258) |
| Cartpole B64 epochs | 7.248 / 10.950 | 7.775 / 26.401 | 7.328 / 23.028 | 32.000 (19.942) |
| Multidimensional B64 epochs | 140.966 / 345.767 | 78.299 / 442.231 | 75.641 / 199.574 | 318.423 (534.703) |

Parameter-wave median paired total speedups at four lanes 1.232,
1.465, 1.857, 1.326, 0.630 and 1.654 respectively. At eight
lanes Multidimensional B64 step reverse is slightly faster (2.413
vs 2.670 ms) but forward is slower (1.909 vs 1.151 ms); its
epoch reverse is nearly unchanged (201.978 vs 199.574 ms) while
forward rises to 145.882 from 75.641 ms. Cartpole epoch forward
only at two lanes gives paired speedup 1.058; parameter waves
regress already at two lanes. Stress's two-lane parameter waves
increase reverse to 22.613 ms vs 16.049 ms serial. These data
support serial fallback and separate forward/reverse admission
policy, not using all workers or a hardware-independent threshold.
The optimizer is not the primary bottleneck here.

The original phase timer combines reverse allocation, independent
sweeps, checked accumulation and scheduling. Thus neither a memory
bandwidth bottleneck nor a reduction/scheduling split can be inferred
from its totals. Before changing the reverse representation, add an
explicit opt-in nested diagnostic to the existing timer, covering
slot setup (excluding admission), production including join,
reduction including join, and actual wave/sample/batch counts.
Remaining reverse time includes admission, validation, allocation of
the result, destruction, mean division and timing overhead; it is
not pure scheduler time. All wall intervals are measured on the
caller outside worker callbacks, and belong to reverse_sweep_ns.
No clocks in raw runs or coarse-only phase runs. Preserve existing
phase CSV rows; emit separate reverse_wave_sample records only
with --reverse-wave-diagnostics and --phase-diagnostics. Collector
validates nested sums and counts. Tests exercise exact sample and wave
counts in real managed transactions, including serial and one-row
fallback; do not require strictly positive clock ticks. No numerical
kernel, dispatch, optimizer or dependency change.

Do not run a generic grain 4/8 sweep expecting a different wave size:
the current grain limits admission, not work per already admitted
lane; at B64 with four/eight lanes those grains may not reduce the
lane count (packed forward rounds to pairs). No new tuning parameter
until evidence. Restrict additional diagnostics to Multidimensional
B256, Stress B64 and Cartpole B64 epochs at 2/4/8 lanes, two rounds,
including serial control, to discriminate reverse costs and small
work. No raw screen rerun, no CI timings. After this attribution
decide whether common reverse improvement is justified or proceed
to conservative cross-host dispatch qualification. E8 remains open.

```sh
git pull --ff-only
cmake --build build-release --target benchmark_engine --parallel
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-reverse-split --profile phases --reverse-wave-diagnostics --case multidimensional-b256-train_step --case stress-b64-train_step --case cartpole-b64-train_epochs --lanes 2,4,8 --rounds 2 --conditions "AC power; low power mode off"
tar -czf e8-reverse-split.tar.gz -C results e8-reverse-split
```

### E8e5 M3 reverse split evidence and checked native reduction (2027-01-01)

Maintainer archive e8-reverse-split.tar.gz SHA-256
`bd3fb3d4f0f6302145dea4a6eb13e4dac27e7f25c01a195586372847d0066da8`.
Checkout `95a4790cdfe0625a52daa8687909e2e1eb7117d4`; executable
`bd7269112e0e67041174d718fb9c2bc67d64e97b6d3a09002d044c43cb71de34`,
ANN library
`7d868d359fb1f01ac102de1ec184c708102b4d1eea6f035e6c02c023174aab2a`.
60/60 processes, 420 measured trials, 3 cases, 10 modes each,
2 rounds, duration 19.4 s. Verified individual phase and reverse-wave
records against the manifest, nested/top-level nonoverlap, medians,
per-case result/workload/dataset/validation signatures and loader
probe equality. Same M3 Mac15,13, AC power and low power mode off
at endpoints; no recorded thermal/performance warning. Instrumented,
not raw timing. At entry CI 17/18 successful (Windows ARM Debug
in progress), both sanitizers green; Codecov project 97.27% (-0.03
points), patch 95.65% below 97.30% target. Extend the existing
managed transaction test to exercise coarse timing with waves as
well as split timing. Do not claim coverage recovery until reported.

Median of two process medians, milliseconds; component medians are
independent. Four lane ceiling:

| Work | Serial reverse | Sample waves produce / reduce | Parameter waves produce / reduce | Parameter waves setup / total reverse |
|---|---|---|---|---|
| Multidimensional B256 | 16.026 | 5.414 / 15.327 | 5.045 / 4.007 | 0.025 / 9.119 |
| Stress B64 | 16.030 | 7.929 / 15.480 | 8.037 / 4.379 | 0.188 / 12.731 |
| Cartpole B64 epochs | 11.056 | 15.086 / 10.973 | 10.979 / 11.416 | 0.097 / 22.565 |

At four lanes actual waves per trial are 64, 16 and 1280 respectively.
At eight lanes the parameter-wave reduce+join intervals become
4.091, 5.341 and 19.153 ms, with 32, 8 and 640 waves. More lanes
do not consistently help. Four-lane parameter-wave paired total
speedups 1.933, 1.376 and 0.639; Cartpole forward-only two lanes
1.069. Setup is small compared with production/reduction, so scratch
reuse is not a priority based on this evidence. Scalar caller-side
reduction takes about 15.3–15.5 ms for the two large cases regardless
of producer lane count. Reduction with parallel parameter partitions
remains about 34–44% of total reverse at four lanes. These wall
intervals include joins; do not identify memory bandwidth or pure
scheduler overhead from them.

One bounded common optimization is justified before dispatch selection:
replace the scalar per-parameter loop of BOTH wave reductions by a
shared checked contribution kernel. The input gradient is already
rounded and checked. Use the existing unit-coefficient FMA operation
and finiteness check in independent NEON binary64 pairs or runtime-
guarded AVX+FMA quads, with scalar tails and fallback, selected once
per reverse operation. This is the unit-coefficient AXPY family
(Lawson et al. 1977), with the existing Arm/Intel intrinsic references
in Doxygen. No horizontal reduction, reassociation, changed rounding,
new CPU backend, extra memory, change in sample order or omission of
intermediate overflow checks. No change to fused serial reverse,
forward, optimizer, worker admission or public dispatch. Different
independent failure ordering remains permitted. Test selected kernel
against scalar bitwise across short/unaligned ranges, signed zeros,
subnormal inputs and overflow in vector and tail positions; existing
whole-transaction parity and rollback matrix applies to both waves.
No new tuning thresholds beyond vector width, no extra algorithm
variant; prior revision is the scalar-wave reference.

E8e5 is an implementation candidate, not an observed speedup.
Qualify CI/coverage, then use a focused local raw retest on the same
host (Multidimensional B256/B64 steps, Stress B64 step, Cartpole and
Multidimensional B64 epochs; 2/4/8 lanes, three rounds). Compare
against existing screen and use a separate old worktree/build for a
contemporaneous scalar-wave comparison if necessary before causal
claims. Retain all other work and arithmetic. Avoid another broad
diagnostic campaign unless the focused retest reveals a material
unexplained regression. Proceed next to conservative dispatch policy
qualification, including other host evidence; no CI timing, no E9
before E8 gate.

### E8e6 M3 checked SIMD retest and dispatch qualification gate (2027-01-01)

Maintainer archive e8-simd-focused.tar.gz SHA-256
`db2eec891be19fdaa84cdaa217b77fbaaaabbe2954f9491e35a241764278f8f4`.
Checkout `df0d39ff97dd7fe50257b16f4e32fb52ee3ce61e`,
executable SHA-256
`bd7269112e0e67041174d718fb9c2bc67d64e97b6d3a09002d044c43cb71de34`,
loaded ANN library SHA-256
`f36386b2c39e5c8e9758d9a411b14dbda76eabcb82c3158eb62541414e17e009`.
The unchanged executable hash relative to E8e4 is consistent with
the kernel change being in the dynamically loaded library; the
library hash differs, and the loader identities agree before/after.
CI at measured tip 18/18 successful including both sanitizer jobs;
Codecov project 97.35% (+0.07 points as reported), patch 100%
(target 97.27%), both green. The earlier coverage regression is
resolved.

150/150 unique completed processes, 50 case/mode combinations,
three rounds, 1050 positive measured trials; duration 150.0 s.
Uninstrumented candidate forward policy, grain 1, lane ceilings
2/4/8 and serial control. Independently rechecked raw logs,
medians/min/max/MAD/p95, CSV worker ceilings, paired ratios and
workload/result/dataset signatures against the original E8e3
raw screen for every run, including validation identity.
No numerical discrepancy. Same M3 Mac15,13, 4P+4E, integrated
10-core GPU Metal 4, 24 GB unified memory, AC power and low
power mode off at endpoints, no recorded thermal/performance
warning. Not continuous temperature or clock telemetry.

Four-lane results: median across three paired speedups vs each
campaign's contemporaneous E7 serial control; raw median time
change compares process medians between campaigns.

| Workload | E8c1 scalar -> SIMD speedup | E8c2 scalar -> SIMD speedup | E8c2 time before -> after (ms) | E8c2 time change |
|---|---|---|---|---|
| Multidimensional B64 step | 0.930 -> 1.332 | 1.625 -> 1.747 | 3.892 -> 3.613 | -7.2% |
| Multidimensional B256 step | 1.014 -> 1.550 | 1.991 -> 2.188 | 12.248 -> 11.038 | -9.9% |
| Stress B64 step | 0.814 -> 1.190 | 1.206 -> 1.443 | 20.792 -> 17.131 | -17.6% |
| Cartpole B64 epochs | 0.534 -> 0.768 | 0.602 -> 0.640 | 33.508 -> 31.354 | -6.4% |
| Multidimensional B64 epochs | 0.971 -> 1.401 | 1.545 -> 1.851 | 331.009 -> 278.038 | -16.0% |

Scalar-wave and SIMD-wave raw campaigns were collected separately,
not interleaved old/new builds. Their serial medians differ by
-3.3% to +0.3%; the same-mode control also varies. Thus the
consistent improvement in normalized speedups supports retaining
the shared SIMD kernel, but exact causal kernel-only gains cannot
be claimed from the raw time differences. E8c1 now provides
meaningful speedup for some large workloads, so do not eliminate
it solely on pre-SIMD evidence. E8c2 still wins on all four
large workload medians in this retest. E8c2 at four lanes has
paired ranges 1.697-1.761, 2.160-2.246, 1.205-1.473 and
1.752-1.882 respectively for Multidimensional B64/B256, Stress
and Multidimensional epochs. The preferred measured Cartpole
epoch mode is forward-only at two lanes (1.066, range
1.050-1.085); the reverse waves still regress. Eight lanes do
not outperform four in the best mode for any of the five cases.
No additional kernel optimization or broad diagnostic rerun is
justified by this evidence alone.

Peak RSS (whole process, not live scratch): Multidimensional B256
serial/parameter waves 4/8 lanes 19.89/20.08/24.67 MiB; Stress
64.14/64.38/81.91 MiB. Keep the bounded scratch contract; do not
infer allocation savings or actual core occupancy from RSS.

Next: close the M3 optimization loop and qualify a conservative
dispatch policy, rather than chase more speedup. The policy must
remain based on work dimensions and existing admission budget,
not named benchmark networks; distinguish inference/forward and
reverse decisions; preserve serial fallback, shared permits,
checked arithmetic and transaction semantics. Four lanes are a
useful M3 observation, not a universal hardware limit. The current
data do not establish useful thresholds on x86 or other ARM hosts.
Use the same checked SIMD implementation on the established
Xeon W-2155 reference (when available) for the existing raw screen,
with all supported default budgets and same-host serial controls.
The screen includes the forward and training choices and both
wave modes; no extra instrumentation or old build is required
for this policy calibration. If the second host is not available,
retain the explicit candidates and mark cross-host qualification
pending; do not substitute CI timings. After other-host evidence
choose an explicit conservative policy candidate, qualify
functional equivalence and actual selected dispatch vs serial
and explicit controls, including small work and exhausted permits.
Do not require universal best-of-grid selection or absolute
performance parity, and avoid hardware-specific duplicated
numerical paths. No automatic dispatch has been enabled yet.
No changes to kernels, dependencies or collectors in this
evidence-only increment. E8 remains open; E9 not started.

On the other host, from a clean checkout at the updated main:

```sh
git pull --ff-only
git rev-parse HEAD
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-release --target benchmark_engine --parallel
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-x86-screen
tar -czf e8-x86-screen.tar.gz -C results e8-x86-screen
```

Record actual power/governor conditions in the manifest (optional
--conditions note); do not compare absolute M3 and Xeon timings
as though they were measurements on the same host.

### E8f1 Xeon raw screen and conservative dispatch selector (2027-01-01)

Maintainer archive e8-x86-screen.tar.gz SHA-256
`6b90f8f2f2eb2f4c7932a24fe7d0e51ba64a07e5630a01de4cc2702914842db6`.
Checkout `bc427d4f6b8f73fd6d9ad4e9bbd285b0170bbdc9`, executable
`6d62a5192d3e2d400f45342a08dc78423cfee0ea990aec3b30de977611915068`,
loaded ANN library
`52383e9e6a0118b97a570ebe370d89bd53c5c85ee5259db2aa904c3826b26607`.
All 18 Actions checks at this tip green, both Codecov statuses green
(project 97.35%, patch unaffected). Linux x86-64, GCC 13.3.0,
Xeon W-2155 (10 physical cores/20 logical CPUs), Quadro P1000
present but unused by CPU benchmark. Governor schedutil at both
endpoints, power supply field empty; no continuous frequency,
temperature or power telemetry. 904.8 s (15 min 5 s).

Archive rechecked: 738/738 unique completed processes, 246
case/mode combinations, 18 workloads, three rounds, 5166 positive
raw timings (seven per process) and two warmups per process. Raw
logs match manifest trial vectors, medians/min/max/MAD/p95 and CSV
worker ceilings. Rechecked within-host workload/result/dataset
digests and per-case validation identity across modes and rounds,
paired speedup ratios and matching loader probes. No numerical
mismatch within the Xeon campaign. Do not compare bitwise
fingerprints between architectures as a requirement. Lane ceilings
1/2/4/8/16/21 with maximum 20 workers; 21 is not a physical core
count. Candidate forward policy, grain 1, same-host serial control.

Selected Xeon median paired speedups (min-max across three rounds):

| Work | Mode and lane ceiling | Speedup (range) |
|---|---|---|
| Pendulum B7 inference | forward 2 | 1.136 (1.086-1.163) |
| Cartpole B64 inference | forward 4 | 1.207 (1.111-1.220) |
| Quadrotor B64 inference | forward 4 | 1.359 (1.315-1.400) |
| Multidimensional B64 inference | forward 8 | 1.217 (1.078-1.434) |
| Multidimensional B256 inference | forward 8 | 2.168 (1.917-2.405) |
| Stress B64 inference | forward 8 | 1.334 (1.321-1.383) |
| Quadrotor B64 step | parameter waves 4 | 1.165 (1.114-1.212) |
| Multidimensional B64 step | parameter waves 8 | 1.318 (1.027-1.433) |
| Multidimensional B256 step | parameter waves 8 | 1.299 (1.122-1.313) |
| Stress B64 step | forward 8 | 1.130 (1.021-1.193) |

Unlike the M3 results, neither multi-epoch B64 workload has a
parallel configuration faster in all three rounds; even median
speedups at all ceilings above one are below unity. Multidimensional
B64 parameter waves at eight lanes: step 1.318, epochs 0.77.
Its forward-only epochs at eight lanes 0.92. Cartpole epoch
forward four lanes 0.72. No sample-wave configuration above one
lane has a stable win on Xeon. Do not assume a single-step win
extends to sustained training. Multidimensional B256 single-lane
managed controls already show roughly 16-19% higher median paired
speedup than serial, and Stress B64 about 11%, so not all
cross-mode differences can be attributed causally to parallelism.
At 16/21 lanes performance usually deteriorates; no need to use
the entire pool. No new common-kernel optimization justified
from these data alone.

Implement a pure private selection candidate, with explicitly
supplied work-size calibration, not CPU identification by ISA,
network name, or number of logical workers. This first increment
does not route any computation yet. Inference and training are
independently selected; training reverse is either serial or
ordered parameter waves, using the existing implementation.
Calibrations are provisional rounded screening boundaries:

| Reference calibration | Inference | Training |
|---|---|---|
| M3 | B>=64, P>=100000: 4 lanes | B>=64, P>=100000: parameter waves, 4 lanes |
| Xeon | B>=64, P>=4000: 4 lanes; B>=64, P>=100000: prefer 8 lanes | B>=256, P>=100000: parameter waves, 8 lanes |

B is sample count and P total parameter count (including biases).
These are initial testable rules, not measured crossover values.
The M3 small/medium forward wins are deliberately omitted because
small-work gains are modest or variable. Xeon B64 training remains
serial despite some single-step gains, since sustained performance
is poor. Xeon B256 training has not been measured across epochs,
so the candidate is not yet a production default even there.
Insufficient budget falls back to a smaller calibrated inference
tier or serial. Training uses serial if its calibrated ceiling
cannot be met at selection; a later admission race may still
reduce actual lanes, with existing checked fallback. No new
persistent state, clocks, online learning, pool or numerical
algorithm. Tests exercise boundary dimensions, zero/insufficient
budget, independent inference/training choice and fallback. Both
calibrations are exercised on every host in tests. CI pending.

Next E8f2: wire this pure selector to explicit benchmark access
for actual inference, training and validation transactions, including
the real serial producer on fallback; retain explicit serial and
wave controls. Report chosen ceiling/path separately from actual
admission. Add a held-out B256 multi-epoch workload to test sustained
Xeon training, and mixed/odd shape cases where useful. Qualify
selected-vs-serial and explicit controls locally on both reference
hosts, including smaller budgets and exhausted permits. No need
to repeat broad screening or diagnostics. If a candidate rule
regresses materially, narrow it; do not tune for absolute best-of-grid.
Do not automatically equate reference profiles with ARM/x86 ISA
or scheduler maximum; the final default and configuration contract
remain to be decided after validation. No public dispatch activation,
new dependency, benchmark timing in CI or E9 start.

### E8f2a explicit calibrated transaction routing (2027-01-01)

E8f1 corrected tip passed all 18 Actions checks including both
sanitizer jobs. Codecov project 97.32% (-0.03 points), patch
93.33% against 97.35%; both statuses red. Extend selector tests
with disabled tiers (zero and single-lane thresholds). No coverage
threshold changes; recovery must be verified, not assumed.

Integrate the private selector with actual inference, training and
validation-loss operations. Bound observed available lanes by the
caller-inclusive limit, scheduler workers and available shared
permits. Reject invalid grain/limit even if the policy is serial.
This snapshot does not reserve or guarantee subsequent admission.
Use the existing affine path and original serial producer when
selection is serial, rather than a managed one-lane surrogate.
For selected managed inference, reuse the existing sample-major
or packed/direct block runner. For training use the same
train_batch_impl, overriding only the lane ceiling and reverse path
in a borrowed operation-local configuration. Loss uses inference
selection independently and does not write optimizer or trace
state. No new arithmetic, pool, persistent policy, public API or
automatic profile identification.

Tests use a small synthetic calibration rather than benchmark-sized
networks. Compare bitwise predictions, loss and complete AdamW
checkpoints with frozen layer, three forward traversals, one/odd/even
batch sizes, zero/one worker, exhausted permits, selected reverse
wave counts, rollback on forward overflow and invalid grain/limit.
Actual plan admission may shrink after selection if other operations
take permits. No new scheduler contract. CI/coverage pending.

Next E8f2b: expose explicit reference calibration in existing engine
benchmark and collector, report selected ceiling/path apart from
actual admission, add held-out B256 multi-epoch and odd workload
cases, then local qualification on both reference hosts. No automatic
production dispatch or E9 until evidence and gate decisions.

### E8f2b explicit calibrated benchmark qualification collector (2027-01-01)

At entry E8f2a `8afeae57c4e8b6805109ed84a4f87483e3ac3473`
passed all 18 Actions checks including both sanitizer jobs;
Codecov project 97.41%, patch 100%, both green. The earlier
coverage regression has been recovered.

Expose calibrated-m3 and calibrated-xeon as explicit managed modes
in benchmark_engine. Neither is automatically identified with a CPU
architecture. Call the existing calibrated transaction access inside
the timed operation; record the choice returned by that operation
via an optional caller-owned output, with no logging in the timed
region. Emit the final trial's selected ceiling and reverse path
for work, epoch tail when present, and validation separately.
These are decisions, not measurements of actual admitted lanes
or utilization. The benchmark still checks restoration of shared
permits after every trial. No kernel, policy threshold, optimizer,
public API or dependency change. Extend functional tests of the
choice report and preserve optional-report behavior.

The dispatch collector uses the same workload identities, raw
trial and Release build/library checks, fixed work, paired ratios
and three rounds. Add a separate dispatch profile with 6 inference,
4 single-step and 4 multi-epoch cases, including held-out odd B65
and B256 sustained training. B65 epochs include a smaller final
batch of 49, which exercises the selector on each actual batch.
With requested ceilings 1/2/4/8, compare calibrated execution at
all four budgets, E7 serial, and explicit forward and parameter-wave
controls at 4/8 (inference forward only). Independently verify the
recorded choices against the calibration, including the validation
and tail. Preserve the logical extra gradient bound for the
calibrated reverse selection; the bound is not an allocation
measurement. Existing screen and phases profiles retain their
workloads and behavior. No benchmark timing in CI.

Run a short local smoke first, then the dispatch campaign on each
reference host with its explicitly named calibration. Both must
retain identical within-host result/checkpoint/dataset fingerprints.
Do not declare E8 complete until the actual selected policy and
fallbacks are assessed. The benchmark report covers the final
trial's choices under an isolated fixed budget; exhausted permits
and transaction failure are covered by functional tests, not by
simulating additional competing load during this timing campaign.
The held-out Xeon B256 epochs are specifically required before any
parallel training default. No automatic production dispatch yet.

```sh
git pull --ff-only
cmake --build build-release --target benchmark_engine --parallel
# M3:
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-dispatch-m3-smoke --profile dispatch --calibration m3 --case multidimensional-b65-train_epochs --lanes 1,4 --rounds 1
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-dispatch-m3 --profile dispatch --calibration m3 --lanes 1,2,4,8 --rounds 3
tar -czf e8-dispatch-m3.tar.gz -C results e8-dispatch-m3
# Xeon:
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-dispatch-xeon-smoke --profile dispatch --calibration xeon --case multidimensional-b256-train_epochs --lanes 1,8 --rounds 1
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-dispatch-xeon --profile dispatch --calibration xeon --lanes 1,2,4,8 --rounds 3
tar -czf e8-dispatch-xeon.tar.gz -C results e8-dispatch-xeon
```

### E8f3a calibrated dispatch evidence and conservative Xeon narrowing (2027-01-01)

Both maintainer archives are from checkout
`f66a3b6aa9cb1b03c0e269abc888a8feb72ce347` (18/18 Actions checks
green including sanitizers, Codecov project 97.42%, patch 100%).
Archive SHA-256:
- M3: `6666deed53721a42d2e1c600071bcb8c7b71c94d634e66ed1670e8c20a848312`.
- Xeon: `8c798472a46a9d92d344005c867a98666fc6dbb95418be9b9bcfb6330f6fcb36`.

M3 executable `0f32f8767e6e11516b9b52012d91b3573fc9874d538518835d6778bf9e7614d2`,
loaded ANN library `ab18353279be617dd4e7f62965ec546ff2f1aac606084f2e1eb3c6a35f657e54`.
Xeon executable `8cd1c86c341dbda282c63de3ce60024bd7034c697dabb6ef482e5d9af70b77bd`,
loaded ANN library `13a3fe47e6ce04912843586a09b5f62d8fdc90f39f8d1ae5437e76f0e4bdf6`.
Loader probes before/after agree on each host. Each archive contains
342 unique completed processes, 114 case/mode combinations, 14 cases,
3 rounds, 2394 positive raw measurements and 684 warmups. Independent
checks of all raw vectors, median/min/max/MAD/p95, CSV ceilings,
result/workload/dataset fingerprints, validation results, paired
speedups and all reported dispatch choices against original thresholds
passed. Within-host bitwise parity, not a cross-architecture bitwise
requirement. M3 Mac15,13, 4P+4E, integrated 10-core Metal 4 GPU,
24 GB, AC power and low power mode disabled, no recorded warnings
at endpoints; duration 335.6 s. Xeon W-2155, 10 cores/20 logical
CPUs, schedutil before/after, duration 682.7 s. No continuous
frequency or thermal measurements. Both use caller-inclusive
ceilings 1/2/4/8 and grain 1.

Median paired speedups vs contemporaneous serial (M3 selected
ceiling 4; Xeon requested ceiling 8 except column as indicated):

| Workload | M3 L4 | Xeon L4 | Xeon L8 |
|---|---:|---:|---:|
| Pendulum B1 inference | 0.941 | 0.977 | 0.957 |
| Cartpole B64 inference | 1.007 | 1.154 | 0.973 |
| Quadrotor B64 inference | 1.007 | 1.248 | 1.198 |
| Multidimensional B65 inference | 3.589 | 2.407 | 4.160 |
| Multidimensional B256 inference | 2.803 | 1.525 | 2.106 |
| Stress B64 inference | 2.072 | 0.932 | 1.194 |
| Cartpole B16 step | 0.992 | 1.046 | 1.049 |
| Multidimensional B65 step | 2.146 | 0.996 | 0.990 |
| Multidimensional B256 step | 2.191 | 1.005 | 1.043 |
| Stress B64 step | 1.485 | 1.010 | 1.017 |
| Cartpole B64 epochs | 0.981 | 0.940 | 0.967 |
| Multidimensional B64 epochs | 1.773 | 0.975 | 0.977 |
| Multidimensional B65 epochs | 1.978 | 1.002 | 0.973 |
| Multidimensional B256 epochs | 2.119 | 0.980 | 0.991 |

M3 policy is retained unchanged as an explicit reference calibration.
All nine selected parallel work cases at L4 improve in all three
rounds (inference B65/B256/Stress, steps B65/B256/Stress and
multidimensional epochs B64/B65/B256).
B65 inference uses sample-major, not packed, and its large speedup
cannot be generalized to even batches. B65 epochs correctly select
parameter waves for full batches and serial for the 49-row tail.
The B1 fallback has measurable relative overhead (median about 6%,
absolute tens of ns); preserve production serial path and do not
force calibration on tiny operations without considering this.
At requested 8 the M3 still selects 4, but extra configured
workers may change scheduling/conditions; measured speedups
are not proof of actual occupancy.

Xeon eight-lane B256 training is not justified: step 1.043
(1.017-1.077), epochs 0.991 (0.960-0.992), no sustained gain.
Explicit four-lane parameter waves at B256 epochs are promising
1.669 (1.619-1.685) but regress at B256 step (0.817 median).
Do not replace the eight-lane tier with a four-lane tier on this
conflicting evidence. Disable the training tier of the Xeon
reference calibration, leaving explicit modes available.
Validation loss remains independently eligible for inference.
Cartpole inference at L4 is unstable (0.863-1.279), and at
requested L8 median 0.973 (0.648-1.102). Raise the lower inference
parameter threshold from 4000 to 30000 to exclude Cartpole while
retaining Quadrotor. This rounded threshold is a conservative
candidate, not an experimentally located crossover. Keep the
large inference tier (8 lanes) and smaller-budget 4-lane fallback:
the latter is beneficial for multidimensional, but Stress L4
0.932 (0.921-1.018) is a residual risk. Do not invent further
shape-specific thresholds from one case. Qualify the narrowed
policy on a focused Xeon retest before deciding default/profile
configuration. No kernel optimization, new algorithm, dependency,
production dispatch activation or CI timing. Update independent
collector verifier and functional threshold tests with the policy.

Focused local retest (Xeon only; M3 unchanged):

```sh
git pull --ff-only
cmake --build build-release --target benchmark_engine --parallel
python3 benchmarks/run_engine_e8.py --build-dir build-release --output results/e8-dispatch-xeon-narrow --profile dispatch --calibration xeon --case cartpole-b64-infer_batch --case quadrotor-b64-infer_batch --case stress-b64-infer_batch --case cartpole-b64-train_epochs --case multidimensional-b256-train_step --case multidimensional-b256-train_epochs --lanes 1,4,8 --rounds 3
tar -czf e8-dispatch-xeon-narrow.tar.gz -C results e8-dispatch-xeon-narrow
```

E8 remains open for final qualification and the explicit production
configuration contract. Avoid repeating the complete M3 or Xeon
campaign, chasing the best of every grid or forcing parallel training
where there is no robust advantage.

### E8f3b explicit public C++ parallel context (2027-01-02)

At entry E8f3a `a60d10b79466361360f28bd13cdd22b8a7055df0`
has 18/18 successful Actions checks including both sanitizer jobs;
Codecov project 97.42%, patch unaffected, both successful.

The maintainer's focused Xeon retest (e8-dispatch-xeon-narrow.tar.gz)
was reviewed in the preceding intervention: 126 completed processes,
882 raw timings, within-host bitwise parity and all dispatch decisions
consistent with the narrowed policy. Selected median paired speedups:
Cartpole B64 inference at requested 4 lanes, serial choice 1.001;
Quadrotor B64 inference at 4 lanes 1.291 (1.092–1.335);
Stress B64 inference at 8 lanes 1.338 (1.064–1.447);
Multidimensional B256 step at requested 8, serial choice 1.006;
Cartpole B64 epochs at requested 8, serial training 0.966;
Multidimensional B256 epochs at requested 8, serial training 0.996.
The explicit four-lane parameter-wave B256 control again shows
conflicting results: step 0.861, epochs 1.664. Retain the narrowed
Xeon calibration and unchanged M3 calibration. Do not equate serial
training with serial validation when inference is independently
eligible. Residual fallback overhead and sustained training opportunities
remain for E10/E12. No additional calibration timing campaign is
required for this increment. Evidence here records the preceding
analysis rather than a new execution or independent archive reread.

Expose opt-in C++ NeuralCpuParallelContext and NeuralCpuParallelProfile.
The caller supplies borrowed ThreadManager and shared ConcurrencyBudget,
a positive caller-inclusive lane ceiling and an explicitly named
reference calibration. No automatic hardware identification, global ANN
policy, scheduler resize, pool, persistent context or checkpoint changes.
The original methods remain the default and unchanged. Separate named
methods infer_batch_with_context, train_batch_with_context and
loss_batch_with_context avoid changing existing method signatures or
creating ambiguity for existing Python binding pointers. Reuse the
same candidate packed/sample-major path, calibrated routing and atomic
training transaction, with grain 1 as in measured campaigns. Unknown
profiles and zero ceilings reject explicitly. Context lifetime ends with
the synchronous operation; the shared permit ceiling is not a physical
core count or guarantee of actual admission.

C++ tests exercise actual reference profile dimensions, small and
even/odd batches, complete checkpoint bitwise comparison, independent
validation, exhausted/restored permits, empty inference, invalid
configuration, input failure and overflow rollback. CI pending.
Python remains unchanged in this increment; a borrowed C++ scheduler
context is not implicitly a safe Python lifetime contract. E8f3c must
review public API qualification, remaining coverage, binding scope and
cleanup before closing E8. No additional kernel optimization or timings
in CI.

### Coordination with the CEGIS prototype (2027-01-02)

Record the ANN-side roadmap extension discussed with the maintainer,
based on cegis_plan.md revision 17, sections 2 and 3.1. No CEGIS
implementation, new upstream dependencies or pin adoption in this
increment. E9a immediately after E8: expose externally supplied
parameter gradients using the existing SGD/AdamW transaction, verify
canonical parameter layout, frozen snapshot identity, finiteness,
trainability, step/moment state and atomic failure; no implicit
reduction. This is the already planned learning-paradigm-independent
capability, now an explicit CEGIS L1 priority. E9b: retain the existing
first-order inference/VJP/Jacobian optimization work. E9c: add input
directional derivatives and contracted mixed input-parameter derivatives
for smooth networks, rather than materialising a full mixed matrix or
introducing a general autodiff engine. CEGIS L2 permits an approximate
finite-difference learner baseline; rigorous derivative bounds remain
Neural Function/Function responsibilities. Qualify the exact derivative
semantics and numerical implementation with analytic and independent
finite-difference checks and verified scientific citations. E10 retains
dataset, multi-epoch, monitoring and stopping work, and extends the
generic objective/cotangent and independent-session infrastructure as
needed for downstream objectives and counterexample sampling. E11/E12
retain matched external comparisons and final qualification, including
generic differential-residual workloads when supported. Do not move
STL, HJ, certificate, dynamics or solver-specific loss construction
into ANN. This refines the existing campaign, not a separate CEGIS
engine or a mandate to advance downstream pins. E9 implementation
remains gated on E8 completion.

### E8f3c public contract review and final gate (2027-01-02)

Review the actual public API at
`814196dda67cb4f2d0b38387428d70e22d0f22eb`.
At the latest check during this intervention, 15/18 Actions checks
were successful, including Linux ARM/x86, Windows ARM/x86,
ThreadSanitizer, ASan/UBSan and Ubuntu Coverage. macOS Coverage
was in progress and macOS Debug/Release queued. No Codecov statuses
yet. Do not mark the public API or E8 fully qualified until the
remaining checks and coverage are available and green.

Document the opt-in C++ context in README, including the actual
Threading headers, shared budget and stable scheduler contract,
caller-inclusive ceiling, serial fallback, reference profile scope,
and independent validation selection. The mutable training session
does not acquire concurrent-update safety merely by accepting a
parallel context. The original C++ and Python methods remain
sequential (with the existing SIMD dispatch).

Binding review: the pinned Threading revision
`dbaf62b1956de605433bc392017bdf6a73942c65` has no Python bindings
for ThreadManager or ConcurrencyBudget; ANN's existing Python
bindings expose neither. Do not bind a borrowed reference aggregate
without an ownership/lifetime contract, invent a private Python
worker pool, or allocate an independent budget implicitly per call.
Keep the parallel context C++ only for this E8 gate. Track Python
parallel context exposure as a follow-up in E10/E12 (earlier only
if required by a concrete consumer), coordinated with the shared
Threading binding contract. This is a scope decision, not a claim
of C++/Python parallel feature parity. The existing sequential
Python interface remains supported. CEGIS L1/L2 bindings are
separate and must not be deferred on this account.

The existing E8 explicit modes and opt-in diagnostic collectors
remain useful as controls for E10 sustained training and E12
qualification; do not remove their evidence or reintroduce
diagnostic clocks in ordinary execution. Final cleanup remains
in E12. No new kernel, API, test, dependency or timing changes
in this documentation increment. No additional E8 local benchmark
is requested. Once the public C++ CI and coverage gate is green,
close E8 within the measured reference-host envelope with the
documented residual fallback and sustained Xeon training limitations,
then start E9a (CEGIS L1) without another optimization campaign.

### E8 closure and E9a external parameter-gradient updates (2027-01-02)

E8f3b `814196dda67cb4f2d0b38387428d70e22d0f22eb` and E8f3c
`090252b9e99813e0cc89c90775d0dcff05e6af2c` both passed all 18
Actions checks including both sanitizer jobs. Codecov project
97.46%, public API patch 100%, documentation patch unaffected;
all statuses green. Close E8 within the previously documented
reference-host performance envelope. No new timing evidence or
claim of universal speedup. Preserve the C++ opt-in context,
sequential defaults, explicit experimental controls and the E10/E12
follow-up for sustained Xeon training, fallback overhead, Python
shared Threading ownership and final cleanup.

E9a implements CEGIS L1 in the existing native CPU training session:
apply_gradient(snapshot_sha256, parameter_gradient), in C++ and
Python. The caller supplies one finite value per canonical weight
and bias (including frozen layers), with the exact current snapshot
content digest. Reject wrong size, nonfinite entries and mismatched
topology/parameter bits before publication. The digest is the
existing canonical SHA-256 identity, not a session generation or
proof of gradient provenance. A zero update or return to identical
model contents may permit reuse of the digest; no replay-prevention
claim. The caller owns objective, reduction and scaling; no implicit
loss evaluation, averaging, clipping or gradient recomputation.

Extract the existing SGD/AdamW update and publication body into
one private commit_parameter_gradient method. The supervised path
retains its early step-count check, gradient producer, arithmetic
order and phase timing around the same update. The external path
checks its own step count and complete gradient, then invokes that
same transaction. No extra hashing or gradient scan on ordinary
supervised training. Preserve frozen bits, moments, decay, step
count, and complete rollback on failed arithmetic. No new optimizer,
serialization format, backend or dependency. The external path
does not touch the retained forward trace. Existing scientific
attribution for the optimizer algorithms remains applicable; this
increment introduces no new mathematical update rule.

C++ tests compare mixed ordinary/external updates against ordinary
training for SGD with momentum and AdamW, including frozen signed
zero and exact moment bits; exercise stale digest, wrong topology,
wrong signed-zero identity, wrong dimensions, nonfinite frozen and
trainable entries, step-count overflow and late arithmetic failure.
Independent direct gradient oracle checks absence of implicit scaling
and repeated identical-content updates. Python smoke test exercises
the public derivative-to-update path and stale-digest rejection.
README documents both language APIs. Functional CI/coverage pending;
no local performance measurement requested for E9a. The external
gradient is approximate binary64 learner data, not a validated
derivative or certificate. Next E9b after qualification, followed
by E9c contracted mixed derivatives (CEGIS L2).
