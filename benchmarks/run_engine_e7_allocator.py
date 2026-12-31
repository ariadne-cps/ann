#!/usr/bin/env python3
"""E7d6: local Xeon allocator intervention, not a production policy."""

import argparse
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import statistics
import subprocess
import sys

from run_engine_e7 import (
    E7B_SHA, E7C1_SHA, E7_RUNTIME_SHA, SAMPLES, WARMUPS,
    campaign_schedule, child_usage_delta, loader_probe, normalized_commands,
    phase_cases, pins, require_equal_mapping, runtime_trees, verify_trials,
)
from run_engine_baseline import capture, digest
from run_engine_dispatch import inspect_build
from run_engine_phase_diagnostics import PHASES
from run_packed_affine import energy, hardware, timestamp

MODES = ("e7b", "e7c1")
POLICIES = ("default", "fixed512")
ARMS = tuple(f"{mode}-{policy}" for mode in MODES for policy in POLICIES)
ROUNDS = 4
TUNABLE = "glibc.malloc.mmap_threshold=524288"


def signature(result):
    return {key: result.get(key) for key in
            ("workload_sha256", "result_sha256", "dataset_sha256", "validation")}


def allocator_environment(env):
    return {key: value for key, value in env.items()
            if key == "GLIBC_TUNABLES" or key.startswith(("MALLOC_", "Malloc"))}


def command_for(build, case, instrumented=True):
    command = [build["executable"], "--concurrency", "0", "--seed", "42",
               "--shape", case["shape"], "--batch-size", str(case["batch"]),
               "--operation", case["operation"], "--hidden-activation", case["activation"],
               "--forward-path", case["path"], "--samples", str(SAMPLES),
               "--warmups", str(WARMUPS),
               "--phase-diagnostics" if instrumented else "--raw-samples",
               "--result-digest"]
    if case["operation"] == "train_epochs":
        command += ["--epochs", str(case["epochs"]), "--dataset-size", str(case["dataset_size"])]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e7b-build-dir", type=Path, default=Path("../ann-e7b/build-release"))
    parser.add_argument("--e7c1-build-dir", type=Path, default=Path("../ann-e7c1/build-release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", default="")
    parser.add_argument("--skip-strace", action="store_true", help="Skip separate optional syscall traces")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        parser.error("Use Linux x86-64 on Xeon W-2155")
    libc = os.confstr("CS_GNU_LIBC_VERSION")
    if not libc or not libc.startswith("glibc "):
        parser.error("This experiment requires glibc")
    host = hardware(root)
    if "xeon(r) w-2155" not in json.dumps(host).lower():
        parser.error("Use the previously measured Xeon W-2155")
    if allocator_environment(os.environ) or any(os.environ.get(key) for key in (
            "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_DEBUG", "LD_AUDIT",
            "LD_PROFILE", "ARIADNE_ANN_PROFILE_WAIT")):
        parser.error("Unset allocator and loader/profiling overrides before running")
    if capture(["git", "status", "--porcelain", "--untracked-files=no"], root):
        raise RuntimeError("Tracked changes in the common harness checkout")
    head = capture(["git", "rev-parse", "HEAD"], root)
    if runtime_trees(root, "HEAD") != runtime_trees(root, E7_RUNTIME_SHA):
        raise RuntimeError("Unexpected current runtime tree")
    harness = root / "benchmarks" / "benchmark_engine.cpp"
    hook = root / "benchmarks" / "e7_common_harness.cmake"
    builds = {"e7b": inspect_build(args.e7b_build_dir, expected_sha=E7B_SHA),
              "e7c1": inspect_build(args.e7c1_build_dir, expected_sha=E7C1_SHA)}
    old, new = builds.values()
    if old["root"] == new["root"] or old["executable"] == new["executable"]:
        raise RuntimeError("Separate historical builds required")
    if pins(old) != pins(new):
        raise RuntimeError("Dependency pins differ")
    for key in ("compiler", "compiler_version", "cmake_version"):
        if old[key] != new[key]:
            raise RuntimeError(f"Different {key}")
    require_equal_mapping("CMake configuration (E7b vs E7c1)",
                          old["cmake_configuration"], new["cmake_configuration"], "E7c1")
    require_equal_mapping("Normalized compile commands (E7b vs E7c1)",
                          normalized_commands(old, harness), normalized_commands(new, harness), "E7c1")
    for mode, build in builds.items():
        pin = E7B_SHA if mode == "e7b" else E7C1_SHA
        if runtime_trees(Path(build["root"]), "HEAD") != runtime_trees(root, pin):
            raise RuntimeError(f"Wrong runtime trees for {mode}")
        cache = Path(build["executable"]).parents[1] / "CMakeCache.txt"
        entries = [line.split("=", 1)[1] for line in cache.read_text().splitlines()
                   if line.startswith("CMAKE_PROJECT_AriadneAnn_INCLUDE:")]
        if len(entries) != 1 or Path(entries[0]).resolve() != hook.resolve():
            raise RuntimeError(f"Wrong common harness hook for {mode}")

    # Six existing cases; the multidimensional single step did not show
    # the epoch fault discontinuity and is excluded from this focused run.
    cases = [case for case in phase_cases()
             if not (case["shape"] == "multidimensional" and case["operation"] == "train_step")]
    if len(cases) != 6:
        raise RuntimeError("Unexpected allocator case matrix")
    schedule = campaign_schedule(cases, ARMS, ROUNDS)
    envs = {policy: os.environ.copy() for policy in POLICIES}
    envs["fixed512"]["GLIBC_TUNABLES"] = TUNABLE
    helper_paths = [Path(__file__).with_name(name) for name in (
        "run_engine_e7.py", "run_engine_baseline.py", "run_engine_dispatch.py",
        "run_engine_phase_diagnostics.py", "run_packed_affine.py", "inspect_engine_libraries.py")]
    inputs = [Path(__file__), harness, hook, *helper_paths]
    hashes = {str(path): digest(path) for path in inputs}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"
    identity = {
        "campaign": "E7d6-glibc-allocation-intervention", "instrumented": True,
        "started_utc": timestamp(), "harness_checkout": head, "input_sha256": hashes,
        "builds": builds, "runtime_trees": {
            mode: runtime_trees(Path(build["root"]), "HEAD") for mode, build in builds.items()},
        "glibc": libc, "page_size": os.sysconf("SC_PAGE_SIZE"),
        "hardware": host, "system": platform.system(), "release": platform.release(),
        "machine": platform.machine(), "conditions": args.conditions,
        "energy_before": energy(root), "arms": ARMS, "rounds": ROUNDS,
        "samples": SAMPLES, "warmups": WARMUPS, "cases": cases,
        "allocator_environment": {key: allocator_environment(env) for key, env in envs.items()},
        "child_usage_scope": "whole child lifetime, not phase-local",
        "loader_before": {}, "loader_after": {}, "runs": [], "paired": [],
        "syscall_traces": [], "campaign_complete": False,
    }

    def save():
        temporary = manifest.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")
        temporary.replace(manifest)

    def verify_loader(stage):
        probes = identity["loader_" + stage]
        for mode, build in builds.items():
            probes[mode] = loader_probe(build, output, f"{mode}-{stage}")
            save()
        if len({probe["library"] for probe in probes.values()}) != len(MODES):
            raise RuntimeError("Distinct ANN library paths required")
        if signature(probes["e7b"]) != signature(probes["e7c1"]):
            raise RuntimeError("Loader probe numerical mismatch")

    def run_one(round_index, position, case_position, case, arm):
        mode, policy = arm.split("-")
        build = builds[mode]
        name = f"r{round_index}-{case['id']}-{arm}"
        command = command_for(build, case)
        record = {"name": name, "round": round_index, "case": case["id"],
                  "arm": arm, "mode": mode, "policy": policy, "order_index": position,
                  "case_order_index": case_position, "command": command,
                  "allocator_environment": allocator_environment(envs[policy]),
                  "started_utc": timestamp(), "status": "started"}
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        csv_path = output / (name + ".csv")
        stderr_path = output / (name + ".stderr.txt")
        try:
            with csv_path.open("w") as stdout, stderr_path.open("w") as stderr:
                before = resource.getrusage(resource.RUSAGE_CHILDREN)
                run = subprocess.run(command, cwd=build["root"], env=envs[policy],
                                     stdout=stdout, stderr=stderr)
                record["child_usage"] = child_usage_delta(
                    before, resource.getrusage(resource.RUSAGE_CHILDREN))
            record["returncode"] = run.returncode
            run.check_returncode()
            record["result"] = verify_trials(csv_path, stderr_path, case, True)
            record["status"] = "completed"
            return record
        except BaseException as error:
            record["status"] = "failed"
            record["error"] = repr(error)
            raise
        finally:
            record["ended_utc"] = timestamp()
            save()

    fingerprints = {}
    save()
    try:
        verify_loader("before")
        for round_index, case_position, case, order in schedule:
            records = {arm: run_one(round_index, position, case_position, case, arm)
                       for position, arm in enumerate(order)}
            results = {arm: record["result"] for arm, record in records.items()}
            key = case["workload_id"]
            expected = fingerprints.setdefault(key, signature(results[ARMS[0]]))
            if any(signature(result) != expected for result in results.values()):
                raise RuntimeError(f"Numerical mismatch across revision/policy/path: {case['id']}")
            phases = {arm: {phase: statistics.median(sample[phase] for sample in result["phase_samples"])
                            for phase in (*PHASES, "residual_ns")}
                      for arm, result in results.items()}
            medians = {arm: result["median_ns"] for arm, result in results.items()}
            faults = {arm: record["child_usage"]["ru_minflt"] for arm, record in records.items()}
            contrasts = {}
            for before, after in itertools.combinations(ARMS, 2):
                contrasts[f"{after}_minus_{before}"] = {
                    "instrumented_elapsed_ratio_before_over_after": medians[before] / medians[after],
                    "phase_median_delta_ns": {phase: phases[after][phase] - phases[before][phase]
                                              for phase in phases[before]},
                    "whole_child_minor_fault_delta": faults[after] - faults[before],
                }
            def interaction(values):
                return ((values["e7c1-fixed512"] - values["e7b-fixed512"])
                        - (values["e7c1-default"] - values["e7b-default"]))
            identity["paired"].append({
                "round": round_index, "case": case["id"],
                "median_ns": medians, "phase_median_ns": phases,
                "minor_faults": faults,
                "peak_rss_bytes": {arm: result["peak_rss_bytes"] for arm, result in results.items()},
                "contrasts": contrasts, "interaction_fixed_minus_default": {
                    "total_median_ns": interaction(medians), "whole_child_minor_faults": interaction(faults),
                    "phase_median_ns": {phase: interaction({arm: phases[arm][phase] for arm in ARMS})
                                        for phase in phases[ARMS[0]]}},
                "fingerprints": expected,
            })
            save()
        actual = [(r["round"], r["case_order_index"], r["case"], r["arm"], r["order_index"])
                  for r in identity["runs"]]
        expected = [(rnd, pos, case["id"], arm, index)
                    for rnd, pos, case, order in schedule for index, arm in enumerate(order)]
        if actual != expected or len(identity["paired"]) != ROUNDS * len(cases):
            raise RuntimeError("Incomplete or unbalanced execution")

        # Optional evidence in separate processes AFTER all timed runs.
        # strace itself inherits default settings. -E changes only the
        # inferior environment. Do not compare syscall-traced times.
        tracer = shutil.which("strace") if not args.skip_strace else None
        identity["strace"] = {"available": bool(tracer),
                              "reason": None if tracer else "skipped" if args.skip_strace else "not found"}
        if tracer:
            version = subprocess.run([tracer, "-V"], text=True, capture_output=True)
            identity["strace"]["version"] = version.stdout.splitlines()[:2]
            for case in cases:
                if case["path"] != "candidate":
                    continue
                for arm in ARMS:
                    mode, policy = arm.split("-")
                    build = builds[mode]
                    name = f"trace-{case['id']}-{arm}"
                    trace_path = output / (name + ".syscalls.txt")
                    csv_path = output / (name + ".csv")
                    stderr_path = output / (name + ".stderr.txt")
                    command = [tracer, "-f", "-qq", "-e", "trace=mmap,munmap,brk,mremap,madvise",
                               "-o", str(trace_path)]
                    if policy == "fixed512":
                        command += ["-E", "GLIBC_TUNABLES=" + TUNABLE]
                    command += ["--", *command_for(build, case)]
                    record = {"name": name, "case": case["id"], "arm": arm,
                              "command": command, "timings_usable": False,
                              "allocator_environment": allocator_environment(envs[policy])}
                    identity["syscall_traces"].append(record)
                    save()
                    print(name, flush=True)
                    try:
                        with csv_path.open("w") as stdout, stderr_path.open("w") as stderr:
                            run = subprocess.run(command, cwd=build["root"], stdout=stdout, stderr=stderr)
                        record["returncode"] = run.returncode
                        if run.returncode:
                            record["status"] = "unavailable_or_failed"
                        else:
                            result = verify_trials(csv_path, stderr_path, case, True)
                            if signature(result) != fingerprints[case["workload_id"]]:
                                raise RuntimeError(f"Traced workload/result mismatch: {name}")
                            record["status"] = "completed"
                            record["fingerprints"] = signature(result)
                        record["files_sha256"] = {p.name: digest(p) for p in
                                                  (trace_path, csv_path, stderr_path) if p.is_file()}
                    finally:
                        save()
        verify_loader("after")
        if identity["loader_after"] != identity["loader_before"]:
            raise RuntimeError("Loaded library or numerical probe changed")
        for build in builds.values():
            if inspect_build(Path(build["executable"]).parents[1], Path(build["root"]),
                             build["checkout"]) != build:
                raise RuntimeError("Build identity changed")
        if (capture(["git", "rev-parse", "HEAD"], root) != head
                or capture(["git", "status", "--porcelain", "--untracked-files=no"], root)
                or any(digest(Path(path)) != value for path, value in hashes.items())):
            raise RuntimeError("Harness identity changed")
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
