#!/usr/bin/env python3
"""Matched E6/E7 FP64 engine qualification; run locally, never in CI."""

import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys

from inspect_engine_libraries import find_loaded_library
from run_engine_baseline import capture, digest
from run_engine_dispatch import inspect_build, verify
from run_engine_phase_diagnostics import PHASES, parse_phase_samples
from run_packed_affine import energy, hardware, timestamp

E6_SHA = "d1efd040864f9e58244a7da7ee3555ff975cd117"
E7_RUNTIME_SHA = "268a79da37e1b4a8f55961b03e0ba511098ebc8c"
E7C1_SHA = "8ef1d68215d64935547817a241636e9b6c22302a"
E7A_SHA = "abb38397e2aa8c99bc85edaa30cccc8c802b2009"
E7B_SHA = "79b0649920675a23ada7614e06485da954089bda"
EARLIER_MODES = ("e6", "e7a", "e7b", "e7c1")
MODES = ("e6", "e7")
ISOLATION_MODES = ("e6", "e7c1", "e7c2")
REUSE_SHA = "ff4c7ff0c7bbceaa57e47c8b9a6b449a588d1c81"
REUSE_MODES = ("e6", "e7c2", "reuse")
ACTIVATIONS = ("identity", "relu", "tanh", "sigmoid", "softplus")
SAMPLES, WARMUPS, ROUNDS = 7, 2, 4
EXPLICIT = ("infer_batch", "train_step", "train_epochs", "time_to_target")


def cases():
    result = []

    def add(shape, batch, operation, activation="tanh", path=None, **extra):
        if operation in EXPLICIT and path is None:
            path = "candidate"
        name = f"{shape}-b{batch}-{activation}-{operation}"
        if path:
            name += "-" + path
        result.append(dict(id=name, shape=shape, batch=batch, operation=operation,
                           activation=activation, path=path, **extra))

    for activation in ACTIVATIONS:
        add("pendulum", 1, "infer_single", activation)
        for op in ("infer_batch", "batch_vjp", "train_step"):
            add("pendulum", 16, op, activation)
        for op in ("infer_batch", "train_step"):
            add("cartpole", 64, op, activation)
    for shape, batch in (("pendulum", 7), ("cartpole", 4), ("quadrotor", 64),
                         ("multidimensional", 64), ("stress", 64)):
        for op in ("infer_batch", "train_step"):
            add(shape, batch, op)
    for activation in ("relu", "tanh"):
        add("pendulum", 1, "input_jacobian", activation)
    for shape, batch in (("cartpole", 64), ("multidimensional", 64)):
        add(shape, batch, "train_epochs", epochs=5, dataset_size=1024, target_loss=0.0)
    add("pendulum", 64, "time_to_target", epochs=20, dataset_size=1024, target_loss=0.001)
    for op in ("infer_batch", "train_step"):
        add("cartpole", 64, op, "relu", "e5")
    if len({c["id"] for c in result}) != len(result):
        raise RuntimeError("Duplicate case")
    return result


def isolation_cases():
    # Select from the previously qualified workload matrix, unchanged.
    requested = (
        "quadrotor-b64-tanh-train_step-candidate",
        "multidimensional-b64-tanh-train_epochs-candidate",
        "quadrotor-b64-tanh-infer_batch-candidate",
        "multidimensional-b64-tanh-infer_batch-candidate",
        "multidimensional-b64-tanh-train_step-candidate",
        "stress-b64-tanh-infer_batch-candidate",
        "stress-b64-tanh-train_step-candidate",
        "cartpole-b64-tanh-train_epochs-candidate",
        "cartpole-b64-relu-infer_batch-candidate",
        "cartpole-b64-relu-train_step-candidate",
        "cartpole-b64-identity-infer_batch-candidate",
        "cartpole-b64-identity-train_step-candidate",
        "cartpole-b64-softplus-train_step-candidate",
        "pendulum-b16-softplus-train_step-candidate",
        "pendulum-b1-tanh-infer_single",
    )
    by_id = {case["id"]: case for case in cases()}
    return [by_id[name] for name in requested]


def phase_cases():
    requested = (
        "quadrotor-b64-tanh-train_step-candidate",
        "multidimensional-b64-tanh-train_step-candidate",
        "multidimensional-b64-tanh-train_epochs-candidate",
        "cartpole-b64-tanh-train_epochs-candidate",
    )
    by_id = {case["id"]: case for case in cases()}
    result = []
    for name in requested:
        original = by_id[name]
        calls = (original["epochs"] *
                 ((original["dataset_size"] + original["batch"] - 1) // original["batch"])
                 if original["operation"] == "train_epochs" else 1)
        for path in ("candidate", "e5"):
            result.append(dict(original, id=name.removesuffix("-candidate") + "-" + path,
                               path=path, training_calls=calls,
                               workload_id=name.removesuffix("-candidate")))
    return result


def reuse_cases():
    # A cold update is prepared with a new session on every trial.
    # An epoch trial likewise starts cold, then performs 80 updates
    # without resetting that session. Keep those distinct measurements.
    result = []
    for shape in ("quadrotor", "multidimensional", "cartpole"):
        for operation in ("train_step", "train_epochs"):
            for path in ("candidate", "e5"):
                name = f"{shape}-b64-tanh-{operation}"
                case = dict(id=name + "-" + path, shape=shape, batch=64,
                            operation=operation, activation="tanh", path=path,
                            workload_id=name, training_calls=1)
                if operation == "train_epochs":
                    case.update(epochs=5, dataset_size=1024, target_loss=0.0,
                                training_calls=80)
                result.append(case)
    # Large compact trace and positive activation controls.
    for shape, activation in (("stress", "tanh"), ("cartpole", "relu"),
                              ("cartpole", "identity")):
        name = f"{shape}-b64-{activation}-train_step"
        result.append(dict(id=name + "-candidate", shape=shape, batch=64,
                           operation="train_step", activation=activation,
                           path="candidate", workload_id=name, training_calls=1))
    return result


def campaign_schedule(workload, modes, rounds):
    isolation = len(modes) == 3
    earlier = len(modes) == 4
    if len(modes) not in (2, 3, 4):
        raise RuntimeError("Unexpected arm count")
    if earlier:
        # Four-sequence Williams design: every mode occupies every
        # position once and every directed adjacent pair occurs once.
        # Cyclically offset the sequence index by case.
        permutations = [tuple(modes[(index + offset) % 4]
                              for offset in (0, 1, 3, 2))
                        for index in range(4)]
    else:
        permutations = list(itertools.permutations(modes))
    if rounds != (len(permutations) if isolation or earlier else 4):
        raise RuntimeError("Unexpected campaign round count")
    schedule = []
    for round_index in range(1, rounds + 1):
        forward = round_index in ((1, 4, 5) if isolation else (1, 4))
        traversal = workload if forward else list(reversed(workload))
        for case_position, case in enumerate(traversal):
            original = workload.index(case)
            if isolation or earlier:
                order = permutations[(round_index - 1 + original) % len(permutations)]
            else:
                order = modes if (round_index + original) % 2 else tuple(reversed(modes))
            schedule.append((round_index, case_position, case, order))
    # Verify both position and full-order balance before launching children.
    for case in workload:
        blocks = [block for block in schedule if block[2]["id"] == case["id"]]
        expected_orders = permutations if isolation or earlier else permutations * 2
        if sorted(block[3] for block in blocks) != sorted(expected_orders):
            raise RuntimeError(f"Unbalanced permutations: {case['id']}")
        positions = [block[1] for block in blocks]
        original = workload.index(case)
        expected_positions = [original, len(workload) - 1 - original] * (rounds // 2)
        if sorted(positions) != sorted(expected_positions):
            raise RuntimeError(f"Unbalanced case traversal: {case['id']}")
        if earlier:
            for position in range(4):
                if sorted(block[3][position] for block in blocks) != sorted(modes):
                    raise RuntimeError(f"Unbalanced arm position: {case['id']}")
            adjacent = [pair for block in blocks for pair in zip(block[3], block[3][1:])]
            if sorted(adjacent) != sorted(itertools.permutations(modes, 2)):
                raise RuntimeError(f"Unbalanced adjacent pairs: {case['id']}")
    return schedule


def pins(identity):
    return sorted((line[1:].split()[0], line[1:].split()[1])
                  for line in identity["submodules"].splitlines() if line)


def normalized_commands(identity, harness):
    root = Path(identity["root"])
    build = Path(identity["executable"]).parents[1]
    result = {}
    for entry in identity["engine_compile_commands"]:
        source = Path(entry["file"])
        if not source.is_absolute():
            source = Path(entry["directory"]) / source
        source = source.resolve()
        name = source.name
        expected = harness if name == "benchmark_engine.cpp" else root / "src" / name
        if source != expected.resolve() or name in result:
            raise RuntimeError(f"Unexpected/duplicate compiled source: {source}")
        arguments = entry.get("arguments") or shlex.split(entry["command"])
        # Normalize checkout/build locations, not flags. Object output paths
        # can differ because CMake encodes the external harness source path.
        normalized = []
        skip = False
        for arg in arguments:
            if skip:
                normalized.append("<object-output>")
                skip = False
                continue
            if arg == "-o":
                normalized.append(arg)
                skip = True
                continue
            arg = arg.replace(str(harness), "<common-harness>")
            arg = arg.replace(str(build), "<build>").replace(str(root), "<source>")
            normalized.append(arg)
        result[name] = normalized
    return result


def require_equal_mapping(label, old, new, new_label="E7"):
    # Report the exact differences without relaxing the matched-build gate.
    differences = [
        f"  {key}: E6={old[key]!r}; {new_label}={new[key]!r}"
        if key in old and key in new else
        f"  {key}: E6={old[key]!r}; {new_label}=<absent>" if key in old else
        f"  {key}: E6=<absent>; {new_label}={new[key]!r}"
        for key in sorted(old.keys() | new.keys())
        if key not in old or key not in new or old[key] != new[key]
    ]
    if differences:
        raise RuntimeError(label + " differs:\n" + "\n".join(differences))


def runtime_trees(root, ref):
    return {path: capture(["git", "rev-parse", f"{ref}:{path}"], root)
            for path in ("src", "include", "ss", "CMakeLists.txt")}


def one(lines, key, required=True):
    values = [line.split(",", 1)[1] for line in lines if line.startswith(key + ",")]
    if not values and not required:
        return None
    if len(values) != 1:
        raise RuntimeError(f"Missing/duplicate record {key}: {values}")
    return values[0]


def sha(value):
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise RuntimeError(f"Invalid digest: {value}")
    return value


def verify_trials(csv_path, stderr_path, case, instrumented=False):
    result = verify(csv_path, stderr_path, case, case["path"], SAMPLES, WARMUPS)
    lines = stderr_path.read_text(errors="replace").splitlines()
    if instrumented:
        if any(line.startswith("raw_sample,") for line in lines):
            raise RuntimeError("Unexpected uninstrumented raw sample in phase campaign")
        result["phase_samples"] = parse_phase_samples(lines, case, result)
    else:
        verify_uninstrumented_samples(lines, case, result)
    if one(lines, "hidden_activation") != case["activation"]:
        raise RuntimeError("Hidden activation mismatch")
    operation, fingerprint = one(lines, "result_sha256").split(",")
    if operation != case["operation"]:
        raise RuntimeError("Result operation mismatch")
    result["workload_sha256"] = sha(one(lines, "workload_sha256"))
    result["result_sha256"] = sha(fingerprint)
    epoch = case["operation"] in ("train_epochs", "time_to_target")
    dataset = one(lines, "dataset_sha256", required=epoch)
    if epoch:
        result["dataset_sha256"] = sha(dataset)
        if case["operation"] == "train_epochs" and (
                result["validation"]["completed_epochs"] != case["epochs"]):
            raise RuntimeError("Fixed epoch workload incomplete")
        if instrumented and result["validation"]["steps"] != case["training_calls"]:
            raise RuntimeError("Fixed epoch optimizer update count mismatch")
    elif dataset is not None:
        raise RuntimeError("Unexpected epoch dataset digest")
    if not instrumented:
        for stage in ("before", "after"):
            for key in ("process_affinity", "main_thread_migrations"):
                value = one(lines, f"{key}_{stage}")
                result[f"{key}_{stage}"] = None if value == "unavailable" else value
    return result


def verify_uninstrumented_samples(lines, case, result):
    if any(line.startswith("phase_sample,") for line in lines):
        raise RuntimeError("Phase instrumentation must be disabled")
    rows = list(csv.reader(line for line in lines if line.startswith("raw_sample,")))
    if len(rows) != SAMPLES:
        raise RuntimeError(f"Expected {SAMPLES} raw samples")
    values = []
    for index, row in enumerate(rows):
        if len(row) != 4 or row[1] != case["operation"] or int(row[2]) != index:
            raise RuntimeError(f"Invalid raw sample: {row}")
        value = float(row[3])
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"Invalid raw duration: {row}")
        values.append(value)
    ordered = sorted(values)
    med = statistics.median(values)
    for key, expected in {
        "median_ns": med, "min_ns": ordered[0], "max_ns": ordered[-1],
        "mad_ns": statistics.median(abs(x - med) for x in values),
        "p95_ns": ordered[math.ceil(0.95 * len(values)) - 1],
    }.items():
        if not math.isclose(result[key], expected, rel_tol=1e-12, abs_tol=1e-6):
            raise RuntimeError(f"Raw samples do not reproduce {key}")
    result["raw_samples_ns"] = values


def loader_probe(identity, output, label):
    root = Path(identity["root"])
    exe = Path(identity["executable"])
    build = exe.parents[1]
    env = os.environ.copy()
    if sys.platform == "darwin":
        kind = "dyld"
        env["DYLD_PRINT_LIBRARIES"] = "1"
    else:
        kind = "glibc"
        env["LD_DEBUG"] = "libs"
    command = [str(exe), "--concurrency", "0", "--seed", "42",
               "--shape", "pendulum", "--batch-size", "1",
               "--operation", "infer_batch", "--forward-path", "candidate",
               "--hidden-activation", "tanh", "--result-digest",
               "--samples", "3", "--warmups", "0"]
    run = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
    (output / (label + ".loader.stderr.txt")).write_text(run.stderr)
    (output / (label + ".loader.csv")).write_text(run.stdout)
    run.check_returncode()
    loaded = find_loaded_library(run.stderr, kind)
    if len(loaded) != 1:
        raise RuntimeError(f"Expected exactly one loaded ANN library: {loaded}")
    library = Path(loaded[0])
    if not library.is_relative_to(build) or not library.is_file():
        raise RuntimeError(f"Unexpected ANN library: {library}")
    lines = run.stderr.splitlines()
    op, result = one(lines, "result_sha256").split(",")
    if op != "infer_batch":
        raise RuntimeError("Invalid loader probe result")
    return {"library": str(library), "library_sha256": digest(library),
            "loader": kind, "command": command,
            "result_sha256": sha(result),
            "workload_sha256": sha(one(lines, "workload_sha256"))}


def training_object(build):
    # The compiler's -o argument is relative to the command directory.
    # CMake's optional output field may instead be build-root-relative
    # (Unix Makefiles), so use it only as a consistency check.
    entries = [entry for entry in build["engine_compile_commands"]
               if Path(entry["file"]).name == "training.cpp"]
    if len(entries) != 1:
        raise RuntimeError("Expected one training translation unit")
    entry = entries[0]
    arguments = entry.get("arguments") or shlex.split(entry["command"])
    if arguments.count("-o") != 1:
        raise RuntimeError("Cannot identify training.cpp object output")
    index = arguments.index("-o") + 1
    if index == len(arguments):
        raise RuntimeError("Missing training.cpp object output")
    directory = Path(entry["directory"])
    build_root = Path(build["executable"]).parents[1].resolve()
    path = (directory / arguments[index]).resolve()
    output = entry.get("output")
    if output is not None and path not in {
            (directory / output).resolve(), (build_root / output).resolve()}:
        raise RuntimeError(f"Inconsistent training.cpp object output: {output!r} vs {path}")
    if not path.is_file() or not path.is_relative_to(build_root):
        raise RuntimeError(f"Training object is missing or outside its build: {path}")
    return path


def code_evidence(build, probe, output, label):
    # Separate untimed Linux diagnostics. Save complete relocation-aware
    # object disassembly and linked disassembly/symbols, rather than infer
    # code identity from a source hash or compare address-dependent text
    # automatically. No profiler, interposer or privileged operation.
    obj = training_object(build)
    library = Path(probe["library"])
    result = {"training_object": str(obj), "training_object_sha256": digest(obj),
              "library": str(library), "library_sha256": digest(library),
              "commands": {}}
    if result["library_sha256"] != probe["library_sha256"]:
        raise RuntimeError(f"Library changed before code inspection: {label}")
    for tool, flags, target, suffix in (
            ("objdump", ("-drC",), obj, "training-object.disassembly.txt"),
            ("nm", ("-anC",), obj, "training-object.symbols.txt"),
            ("objdump", ("-dC",), library, "linked-library.disassembly.txt"),
            ("nm", ("-anC",), library, "linked-library.symbols.txt"),
            ("objdump", ("-T", "-C"), library, "linked-library.dynamic-symbols.txt")):
        executable = shutil.which(tool)
        if not executable:
            result["commands"][suffix] = {"available": False, "reason": f"{tool} not found"}
            continue
        command = [executable, *flags, str(target)]
        path = output / f"{label}.{suffix}"
        errors = output / f"{label}.{suffix}.stderr"
        with path.open("wb") as stdout, errors.open("wb") as stderr:
            run = subprocess.run(command, cwd=build["root"], stdout=stdout, stderr=stderr)
        result["commands"][suffix] = {
            "available": True, "command": command, "returncode": run.returncode,
            "tool_version": subprocess.run([executable, "--version"], text=True,
                                            capture_output=True).stdout.splitlines()[:2],
            "stdout": path.name, "stdout_sha256": digest(path),
            "stderr": errors.name, "stderr_sha256": digest(errors),
        }
    return result


def child_usage_delta(before, after):
    # RUSAGE_CHILDREN includes the complete child lifetime (startup,
    # warmups, preparation, timed work, oracles and teardown). It is not
    # a phase-local or per-allocation counter. Only one child is reaped
    # between these two snapshots.
    return {field: getattr(after, field) - getattr(before, field)
            for field in ("ru_utime", "ru_stime", "ru_minflt", "ru_majflt",
                          "ru_nvcsw", "ru_nivcsw")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--e6-build-dir", type=Path, default=Path("../ann-e6/build-release"))
    parser.add_argument("--e7c1-build-dir", type=Path,
                        help="Enable focused three-build E6/E7c1/E7c2 isolation")
    parser.add_argument("--e7c2-build-dir", type=Path,
                        help="Enable E6/E7c2/reusable-trace comparison")
    parser.add_argument("--e7a-build-dir", type=Path,
                        help="With --e7b-build-dir, isolate the earlier E7 changes")
    parser.add_argument("--e7b-build-dir", type=Path,
                        help="With --e7a-build-dir, isolate the earlier E7 changes")
    parser.add_argument("--phase-diagnostics", action="store_true",
                        help="Separate instrumented training phase campaign")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", default="")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    harness = root / "benchmarks" / "benchmark_engine.cpp"
    hook = root / "benchmarks" / "e7_common_harness.cmake"
    if sys.platform not in ("darwin", "linux"):
        parser.error("Use a macOS ARM64 or Linux x86-64 Release build")
    host = hardware(root)
    machine = platform.machine().lower()
    if not ((sys.platform == "darwin" and machine in ("arm64", "aarch64"))
            or (sys.platform == "linux" and machine in ("x86_64", "amd64"))):
        parser.error("This gate targets macOS ARM64 and Linux x86-64")
    if any(os.environ.get(key) for key in (
            "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_DEBUG", "LD_AUDIT",
            "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES",
            "DYLD_FRAMEWORK_PATH", "DYLD_FALLBACK_FRAMEWORK_PATH",
            "DYLD_PRINT_LIBRARIES", "ARIADNE_ANN_PROFILE_WAIT")):
        parser.error("Unset external loader/profiling overrides before comparison")
    isolation = args.e7c1_build_dir is not None
    reuse = args.e7c2_build_dir is not None
    instrumented = args.phase_diagnostics
    earlier = args.e7a_build_dir is not None or args.e7b_build_dir is not None
    if reuse and (isolation or earlier):
        parser.error("Reuse comparison is separate from historical isolation")
    if instrumented and not (isolation or reuse):
        parser.error("--phase-diagnostics requires --e7c1-build-dir or --e7c2-build-dir")
    if earlier and not (args.e7a_build_dir and args.e7b_build_dir and isolation and instrumented):
        parser.error("Earlier isolation requires both E7a/E7b builds, E7c1 and --phase-diagnostics")
    if reuse and (any(key == "GLIBC_TUNABLES" or key.startswith(("MALLOC_", "Malloc"))
                      for key in os.environ) or os.environ.get("LD_PROFILE")):
        parser.error("Reuse qualification requires the default allocator environment")
    observe_usage = earlier or reuse
    if observe_usage:
        import resource
    if capture(["git", "status", "--porcelain", "--untracked-files=no"], root):
        raise RuntimeError("Tracked changes in the common harness checkout")
    harness_checkout = capture(["git", "rev-parse", "HEAD"], root)
    modes = (REUSE_MODES if reuse else EARLIER_MODES if earlier else
             ISOLATION_MODES if isolation else MODES)
    rounds = ROUNDS if earlier else 6 if isolation or reuse else ROUNDS
    candidate_mode = modes[-1]
    builds = {"e6": inspect_build(args.e6_build_dir, expected_sha=E6_SHA)}
    if earlier:
        builds["e7a"] = inspect_build(args.e7a_build_dir, expected_sha=E7A_SHA)
        builds["e7b"] = inspect_build(args.e7b_build_dir, expected_sha=E7B_SHA)
    if isolation:
        builds["e7c1"] = inspect_build(args.e7c1_build_dir, expected_sha=E7C1_SHA)
    if reuse:
        builds["e7c2"] = inspect_build(args.e7c2_build_dir, expected_sha=E7_RUNTIME_SHA)
    if not earlier:
        builds[candidate_mode] = inspect_build(args.build_dir, root)
    old = builds["e6"]
    if (len({value["root"] for value in builds.values()}) != len(modes)
            or len({value["executable"] for value in builds.values()}) != len(modes)):
        raise RuntimeError("Separate worktree/build directories required")
    if not earlier:
        expected_runtime = REUSE_SHA if reuse else E7_RUNTIME_SHA
        if runtime_trees(root, "HEAD") != runtime_trees(root, expected_runtime):
            raise RuntimeError(f"Current runtime/dependency trees differ from {expected_runtime}")
    pinned = {"e6": E6_SHA, "e7a": E7A_SHA, "e7b": E7B_SHA,
              "e7c1": E7C1_SHA, "e7c2": E7_RUNTIME_SHA, "e7": E7_RUNTIME_SHA,
              "reuse": REUSE_SHA}
    for mode, build in builds.items():
        if runtime_trees(Path(build["root"]), "HEAD") != runtime_trees(root, pinned[mode]):
            raise RuntimeError(f"{mode} runtime or dependency source differs from pinned revision")
    for mode in modes[1:]:
        new = builds[mode]
        if pins(old) != pins(new):
            raise RuntimeError(f"Dependency pins differ: E6 vs {mode}")
        for key in ("compiler", "compiler_version", "cmake_version"):
            if old[key] != new[key]:
                raise RuntimeError(
                    f"Build configuration differs: {key}: E6={old[key]!r}; {mode}={new[key]!r}")
        require_equal_mapping(f"CMake configuration (E6 vs {mode})",
                              old["cmake_configuration"], new["cmake_configuration"], mode)
        require_equal_mapping(f"Normalized engine compile commands (E6 vs {mode})",
                              normalized_commands(old, harness),
                              normalized_commands(new, harness), mode)
    for identity in builds.values():
        cache = Path(identity["executable"]).parents[1] / "CMakeCache.txt"
        entries = [line.split("=", 1)[1] for line in cache.read_text().splitlines()
                   if line.startswith("CMAKE_PROJECT_AriadneAnn_INCLUDE:")]
        if len(entries) != 1 or Path(entries[0]).resolve() != hook.resolve():
            raise RuntimeError("Both builds must use the same common CMake hook")
    output = args.output.resolve()
    workload = (reuse_cases() if reuse else phase_cases() if instrumented else
                isolation_cases() if isolation else cases())
    schedule = campaign_schedule(workload, modes, rounds)
    identity = {
        "campaign": ("E7d7-reusable-trace-phases" if reuse and instrumented else
                     "E7d7-reusable-trace-matched" if reuse else
                     "E7d5-earlier-change-isolation" if earlier else
                     "E7d4-training-phase-isolation" if instrumented else
                     "E7d3-focused-epilogue-isolation" if isolation else
                     "E7d-matched-FP64-engine"), "instrumented": instrumented,
        "started_utc": timestamp(), "builds": builds,
        "harness_checkout": harness_checkout,
        "runtime_trees": {mode: runtime_trees(Path(build["root"]), "HEAD")
                          for mode, build in builds.items()},
        "harness_sha256": digest(harness), "hook_sha256": digest(hook),
        "collector_sha256": digest(Path(__file__)),
        "helper_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                          ("inspect_engine_libraries.py", "run_engine_baseline.py",
                           "run_engine_dispatch.py", "run_packed_affine.py",
                           "run_engine_phase_diagnostics.py")},
        "hardware": host, "system": platform.system(), "release": platform.release(),
        "machine": machine, "conditions": args.conditions, "energy_before": energy(root),
        "rounds": rounds, "samples": SAMPLES, "warmups": WARMUPS,
        "cases": workload, "modes": modes, "loader_before": {}, "loader_after": {},
        "runs": [], "paired": [], "campaign_complete": False,
    }
    if observe_usage:
        identity["allocator_environment"] = {
            key: value for key, value in os.environ.items()
            if key == "GLIBC_TUNABLES" or key.startswith(("MALLOC_", "Malloc"))
        }
        identity["child_usage_scope"] = "whole child lifetime; CPU seconds and event counts"
    if earlier:
        identity["code_evidence"] = {}
        identity["training_objects_before"] = (
            {mode: digest(training_object(build)) for mode, build in builds.items()}
            if sys.platform == "linux" else None)
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        temporary = manifest.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")
        temporary.replace(manifest)

    def verify_pair(results):
        for mode in modes[1:]:
            for key in ("workload_sha256", "result_sha256", "dataset_sha256", "validation"):
                if results["e6"].get(key) != results[mode].get(key):
                    raise RuntimeError(f"E6/{mode} numerical mismatch: {key}")

    def run_one(round_index, case, mode, position, case_position):
        build = builds[mode]
        name = f"r{round_index}-{case['id']}-{mode}"
        command = [build["executable"], "--concurrency", "0", "--seed", "42",
                   "--shape", case["shape"], "--batch-size", str(case["batch"]),
                   "--operation", case["operation"], "--hidden-activation", case["activation"],
                   "--samples", str(SAMPLES), "--warmups", str(WARMUPS),
                   "--phase-diagnostics" if instrumented else "--raw-samples", "--result-digest"]
        if case["path"]:
            command += ["--forward-path", case["path"]]
        if "epochs" in case:
            command += ["--epochs", str(case["epochs"]), "--dataset-size", str(case["dataset_size"])]
            if case["target_loss"]:
                command += ["--target-loss", str(case["target_loss"])]
        record = {"name": name, "round": round_index, "case": case["id"],
                  "mode": mode, "order_index": position, "case_order_index": case_position,
                  "command": command, "status": "started", "started_utc": timestamp()}
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        csv_path = output / (name + ".csv")
        stderr_path = output / (name + ".stderr.txt")
        try:
            with csv_path.open("w") as stdout, stderr_path.open("w") as stderr:
                before = resource.getrusage(resource.RUSAGE_CHILDREN) if observe_usage else None
                run = subprocess.run(command, cwd=build["root"], stdout=stdout, stderr=stderr)
                if observe_usage:
                    record["child_usage"] = child_usage_delta(
                        before, resource.getrusage(resource.RUSAGE_CHILDREN))
            record["returncode"] = run.returncode
            run.check_returncode()
            result = verify_trials(csv_path, stderr_path, case, instrumented)
            record["result"] = result
            record["status"] = "completed"
            return result
        except BaseException as error:
            record["status"] = "failed"
            record["error"] = repr(error)
            raise
        finally:
            record["ended_utc"] = timestamp()
            save()

    save()
    try:
        for mode in modes:
            identity["loader_before"][mode] = loader_probe(builds[mode], output, mode + "-before")
            save()
        verify_pair(identity["loader_before"])
        if len({probe["library"] for probe in identity["loader_before"].values()}) != len(modes):
            raise RuntimeError("Probes did not load distinct ANN library paths")
        fingerprints = {}
        for round_index, case_position, case, order in schedule:
            results = {mode: run_one(round_index, case, mode, position, case_position)
                       for position, mode in enumerate(order)}
            verify_pair(results)
            baseline, candidate = results["e6"], results[candidate_mode]
            signature = tuple(baseline.get(key) for key in
                              ("workload_sha256", "result_sha256", "dataset_sha256", "validation"))
            # For phase diagnostics, compare candidate and forced sample-major
            # fingerprints too, not only the three revisions within one path.
            key = case.get("workload_id", case["id"])
            if fingerprints.setdefault(key, signature) != signature:
                raise RuntimeError(f"Numerical result changed between rounds/paths: {case['id']}")
            paired = {
                "round": round_index, "case": case["id"],
                "median_ns": {mode: value["median_ns"] for mode, value in results.items()},
                "peak_rss_bytes": {mode: value["peak_rss_bytes"] for mode, value in results.items()},
                "result_sha256": baseline["result_sha256"],
            }
            if instrumented:
                phase_keys = (*PHASES, "residual_ns")
                medians = {
                    mode: {phase: statistics.median(sample[phase] for sample in value["phase_samples"])
                           for phase in phase_keys}
                    for mode, value in results.items()
                }
                paired["phase_median_ns"] = medians
                contrasts = tuple(itertools.combinations(modes, 2))
                for before, after in contrasts:
                    paired[f"instrumented_elapsed_ratio_{before}_over_{after}"] = (
                        results[before]["median_ns"] / results[after]["median_ns"])
                paired["phase_median_delta_ns"] = {
                    f"{after}_minus_{before}": {
                        phase: medians[after][phase] - medians[before][phase]
                        for phase in phase_keys}
                    for before, after in contrasts
                }
            elif reuse:
                for before, after in itertools.combinations(modes, 2):
                    paired[f"speedup_{before}_over_{after}"] = (
                        results[before]["median_ns"] / results[after]["median_ns"])
            else:
                paired["speedup_e6_over_e7"] = baseline["median_ns"] / candidate["median_ns"]
                if isolation:
                    paired["speedup_e6_over_e7c1"] = baseline["median_ns"] / results["e7c1"]["median_ns"]
                    paired["speedup_e7c1_over_e7c2"] = results["e7c1"]["median_ns"] / candidate["median_ns"]
                    paired["speedup_e6_over_e7c2"] = paired["speedup_e6_over_e7"]
            identity["paired"].append(paired)
            save()
        actual_schedule = [(record["round"], record["case_order_index"], record["case"],
                            record["mode"], record["order_index"])
                           for record in identity["runs"]]
        expected_schedule = [(round_index, case_position, case["id"], mode, position)
                             for round_index, case_position, case, order in schedule
                             for position, mode in enumerate(order)]
        if actual_schedule != expected_schedule:
            raise RuntimeError("Executed schedule differs from balanced plan")
        for mode in modes:
            identity["loader_after"][mode] = loader_probe(builds[mode], output, mode + "-after")
            if identity["loader_after"][mode] != identity["loader_before"][mode]:
                raise RuntimeError(f"Loaded library or numerical probe changed: {mode}")
            build = builds[mode]
            if inspect_build(Path(build["executable"]).parents[1], Path(build["root"]),
                             build["checkout"]) != build:
                raise RuntimeError(f"Build identity changed: {mode}")
            if earlier and sys.platform == "linux":
                evidence = code_evidence(build, identity["loader_after"][mode], output, mode)
                if evidence["training_object_sha256"] != identity["training_objects_before"][mode]:
                    raise RuntimeError(f"Training object changed: {mode}")
                identity["code_evidence"][mode] = evidence
                save()
        if earlier and sys.platform != "linux":
            identity["code_evidence"] = {"available": False, "reason": "Linux optimizer investigation"}
        if (len(identity["runs"]) != len(modes) * rounds * len(workload)
                or len(identity["paired"]) != rounds * len(workload)
                or capture(["git", "rev-parse", "HEAD"], root) != harness_checkout
                or capture(["git", "status", "--porcelain", "--untracked-files=no"], root)
                or digest(harness) != identity["harness_sha256"]
                or digest(hook) != identity["hook_sha256"]
                or digest(Path(__file__)) != identity["collector_sha256"]
                or any(digest(Path(__file__).with_name(name)) != value
                       for name, value in identity["helper_sha256"].items())):
            raise RuntimeError("Incomplete campaign or changed harness")
        identity["campaign_complete"] = True
    except BaseException as error:
        identity["error"] = repr(error)
        raise
    finally:
        identity["energy_after"] = energy(root)
        identity["ended_utc"] = timestamp()
        save()
    print(output)


if __name__ == "__main__":
    main()
