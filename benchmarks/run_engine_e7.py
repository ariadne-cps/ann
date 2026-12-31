#!/usr/bin/env python3
"""Matched E6/E7 FP64 engine qualification; run locally, never in CI."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess
import sys

from inspect_engine_libraries import find_loaded_library
from run_engine_baseline import capture, digest
from run_engine_dispatch import inspect_build, verify
from run_packed_affine import energy, hardware, timestamp

E6_SHA = "d1efd040864f9e58244a7da7ee3555ff975cd117"
E7_RUNTIME_SHA = "268a79da37e1b4a8f55961b03e0ba511098ebc8c"
MODES = ("e6", "e7")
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


def require_equal_mapping(label, old, new):
    # Report the exact differences without relaxing the matched-build gate.
    differences = [
        f"  {key}: E6={old[key]!r}; E7={new[key]!r}"
        if key in old and key in new else
        f"  {key}: E6={old[key]!r}; E7=<absent>" if key in old else
        f"  {key}: E6=<absent>; E7={new[key]!r}"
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


def verify_trials(csv_path, stderr_path, case):
    result = verify(csv_path, stderr_path, case, case["path"], SAMPLES, WARMUPS)
    lines = stderr_path.read_text(errors="replace").splitlines()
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
    if one(lines, "hidden_activation") != case["activation"]:
        raise RuntimeError("Hidden activation mismatch")
    operation, fingerprint = one(lines, "result_sha256").split(",")
    if operation != case["operation"]:
        raise RuntimeError("Result operation mismatch")
    result["raw_samples_ns"] = values
    result["workload_sha256"] = sha(one(lines, "workload_sha256"))
    result["result_sha256"] = sha(fingerprint)
    epoch = case["operation"] in ("train_epochs", "time_to_target")
    dataset = one(lines, "dataset_sha256", required=epoch)
    if epoch:
        result["dataset_sha256"] = sha(dataset)
        if case["operation"] == "train_epochs" and (
                result["validation"]["completed_epochs"] != case["epochs"]):
            raise RuntimeError("Fixed epoch workload incomplete")
    elif dataset is not None:
        raise RuntimeError("Unexpected epoch dataset digest")
    for stage in ("before", "after"):
        for key in ("process_affinity", "main_thread_migrations"):
            value = one(lines, f"{key}_{stage}")
            result[f"{key}_{stage}"] = None if value == "unavailable" else value
    return result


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--e6-build-dir", type=Path, default=Path("../ann-e6/build-release"))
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
    builds = {"e6": inspect_build(args.e6_build_dir, expected_sha=E6_SHA),
              "e7": inspect_build(args.build_dir, root)}
    old, new = builds["e6"], builds["e7"]
    if old["root"] == new["root"] or old["executable"] == new["executable"]:
        raise RuntimeError("Separate worktree/build directories required")
    if runtime_trees(root, "HEAD") != runtime_trees(root, E7_RUNTIME_SHA):
        raise RuntimeError("E7 runtime or dependency source differs from E7c2")
    if pins(old) != pins(new):
        raise RuntimeError("Dependency pins differ between builds")
    for key in ("compiler", "compiler_version", "cmake_version"):
        if old[key] != new[key]:
            raise RuntimeError(
                f"Build configuration differs: {key}: E6={old[key]!r}; E7={new[key]!r}")
    require_equal_mapping("CMake configuration", old["cmake_configuration"],
                          new["cmake_configuration"])
    require_equal_mapping("Normalized engine compile commands",
                          normalized_commands(old, harness),
                          normalized_commands(new, harness))
    for identity in builds.values():
        cache = Path(identity["executable"]).parents[1] / "CMakeCache.txt"
        entries = [line.split("=", 1)[1] for line in cache.read_text().splitlines()
                   if line.startswith("CMAKE_PROJECT_AriadneAnn_INCLUDE:")]
        if len(entries) != 1 or Path(entries[0]).resolve() != hook.resolve():
            raise RuntimeError("Both builds must use the same common CMake hook")
    output = args.output.resolve()
    workload = cases()
    identity = {
        "campaign": "E7d-matched-FP64-engine", "instrumented": False,
        "started_utc": timestamp(), "builds": builds,
        "runtime_trees": {"e6": runtime_trees(Path(old["root"]), "HEAD"),
                          "e7": runtime_trees(root, "HEAD")},
        "harness_sha256": digest(harness), "hook_sha256": digest(hook),
        "collector_sha256": digest(Path(__file__)),
        "helper_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                          ("inspect_engine_libraries.py", "run_engine_baseline.py",
                           "run_engine_dispatch.py", "run_packed_affine.py")},
        "hardware": host, "system": platform.system(), "release": platform.release(),
        "machine": machine, "conditions": args.conditions, "energy_before": energy(root),
        "rounds": ROUNDS, "samples": SAMPLES, "warmups": WARMUPS,
        "cases": workload, "modes": MODES, "loader_before": {}, "loader_after": {},
        "runs": [], "paired": [], "campaign_complete": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        temporary = manifest.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")
        temporary.replace(manifest)

    def verify_pair(results):
        for key in ("workload_sha256", "result_sha256", "dataset_sha256", "validation"):
            if results["e6"].get(key) != results["e7"].get(key):
                raise RuntimeError(f"E6/E7 numerical mismatch: {key}")

    def run_one(round_index, case, mode, position, case_position):
        build = builds[mode]
        name = f"r{round_index}-{case['id']}-{mode}"
        command = [build["executable"], "--concurrency", "0", "--seed", "42",
                   "--shape", case["shape"], "--batch-size", str(case["batch"]),
                   "--operation", case["operation"], "--hidden-activation", case["activation"],
                   "--samples", str(SAMPLES), "--warmups", str(WARMUPS),
                   "--raw-samples", "--result-digest"]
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
                run = subprocess.run(command, cwd=build["root"], stdout=stdout, stderr=stderr)
            record["returncode"] = run.returncode
            run.check_returncode()
            result = verify_trials(csv_path, stderr_path, case)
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
        for mode in MODES:
            identity["loader_before"][mode] = loader_probe(builds[mode], output, mode + "-before")
            save()
        verify_pair(identity["loader_before"])
        if identity["loader_before"]["e6"]["library"] == identity["loader_before"]["e7"]["library"]:
            raise RuntimeError("Both probes loaded the same ANN library path")
        fingerprints = {}
        for round_index in range(1, ROUNDS + 1):
            traversal = workload if round_index in (1, 4) else list(reversed(workload))
            for case_position, case in enumerate(traversal):
                # Each case sees both launch orders twice, with balanced
                # early/late case positions. No concurrent children.
                original = workload.index(case)
                order = MODES if (round_index + original) % 2 else tuple(reversed(MODES))
                results = {mode: run_one(round_index, case, mode, position, case_position)
                           for position, mode in enumerate(order)}
                verify_pair(results)
                baseline, candidate = results["e6"], results["e7"]
                signature = tuple(baseline.get(key) for key in
                                  ("workload_sha256", "result_sha256", "dataset_sha256", "validation"))
                if fingerprints.setdefault(case["id"], signature) != signature:
                    raise RuntimeError(f"Numerical result changed between rounds: {case['id']}")
                identity["paired"].append({
                    "round": round_index, "case": case["id"],
                    "speedup_e6_over_e7": baseline["median_ns"] / candidate["median_ns"],
                    "median_ns": {mode: value["median_ns"] for mode, value in results.items()},
                    "peak_rss_bytes": {mode: value["peak_rss_bytes"] for mode, value in results.items()},
                    "result_sha256": baseline["result_sha256"],
                })
                save()
        for case in workload:
            for mode in MODES:
                records = [r for r in identity["runs"] if r["case"] == case["id"] and r["mode"] == mode]
                if sorted(r["order_index"] for r in records) != [0, 0, 1, 1]:
                    raise RuntimeError("Unbalanced launch order")
        for mode in MODES:
            identity["loader_after"][mode] = loader_probe(builds[mode], output, mode + "-after")
            if identity["loader_after"][mode] != identity["loader_before"][mode]:
                raise RuntimeError(f"Loaded library or numerical probe changed: {mode}")
            build = builds[mode]
            if inspect_build(Path(build["executable"]).parents[1], Path(build["root"]),
                             build["checkout"]) != build:
                raise RuntimeError(f"Build identity changed: {mode}")
        if (len(identity["runs"]) != 2 * ROUNDS * len(workload)
                or len(identity["paired"]) != ROUNDS * len(workload)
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
