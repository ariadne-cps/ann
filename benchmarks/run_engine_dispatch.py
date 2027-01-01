#!/usr/bin/env python3
"""Collect matched E3/E5/automatic-dispatch engine evidence locally; never run in CI."""

import argparse
import csv
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys

from run_engine_baseline import capture, digest
from run_packed_affine import energy, hardware, timestamp

E3_SHA = "54140748c435c0c85250be990f59247a9e08d11d"
SHAPES = {
    "pendulum": (2, (32, 32), 1),
    "cartpole": (4, (64, 64), 1),
    "quadrotor": (12, (128, 128, 128), 4),
    "multidimensional": (32, (256, 256, 256), 8),
    "stress": (64, (512, 512, 512), 16),
}
FIXED_CASES = (
    ("pendulum", 16), ("pendulum", 7), ("cartpole", 4),
    ("cartpole", 64), ("quadrotor", 64),
    ("multidimensional", 64), ("stress", 64),
)
EPOCH_CASES = (
    ("pendulum", 16, 5, 1024),
    ("cartpole", 64, 5, 1024),
    ("quadrotor", 64, 5, 1024),
    ("multidimensional", 64, 5, 1024),
)
TARGET_CASES = (("pendulum", 64, 20, 1024, 0.001),)
MODES = ("e3", "e5", "candidate")


def parameter_count(shape):
    inputs, hidden, outputs = SHAPES[shape]
    widths = (inputs, *hidden, outputs)
    return sum((a + 1) * b for a, b in zip(widths, widths[1:]))


def candidate_panel(shape, batch):
    inputs, hidden, outputs = SHAPES[shape]
    if batch < 8 or batch > 256 or batch % 2:
        return 0
    if len(hidden) + 1 not in (3, 4) or not 2 <= inputs <= 64 or outputs > 16:
        return 0
    parity = [0, 0]
    for index, width in enumerate(hidden):
        if width < 32 or width > 512 or (width > 256 and batch > 64):
            return 0
        parity[index % 2] = max(parity[index % 2], width)
    if batch > (2 * 256 * 256) // sum(parity):
        return 0
    return 16


def inspect_build(build_dir, expected_root=None, expected_sha=None):
    build = build_dir.resolve()
    cache = build / "CMakeCache.txt"
    compilation = build / "compile_commands.json"
    if not cache.is_file() or not compilation.is_file():
        raise RuntimeError(f"Missing Release CMake cache or compile_commands.json: {build}")
    entries = dict(re.findall(r"^([^#/:\n][^:\n]*):[^=\n]*=(.*)$", cache.read_text(), re.M))
    if entries.get("CMAKE_BUILD_TYPE") != "Release":
        raise RuntimeError(f"Build is not a single-configuration Release build: {build}")
    if "CMAKE_HOME_DIRECTORY" not in entries:
        raise RuntimeError(f"Missing CMAKE_HOME_DIRECTORY: {build}")
    root = Path(entries["CMAKE_HOME_DIRECTORY"]).resolve()
    if expected_root is not None and root != expected_root.resolve():
        raise RuntimeError(f"Build belongs to {root}, expected {expected_root}")
    if capture(["git", "status", "--porcelain", "--untracked-files=no"], root):
        raise RuntimeError(f"Tracked changes in checkout: {root}")
    sha = capture(["git", "rev-parse", "HEAD"], root)
    if expected_sha is not None and sha != expected_sha:
        raise RuntimeError(f"Unexpected checkout {sha}; expected {expected_sha}")
    pins = capture(["git", "submodule", "status"], root)
    if any(line.startswith(("+", "U")) for line in pins.splitlines()):
        raise RuntimeError(f"Submodule pins do not match checkout: {root}")
    compiler = entries.get("CMAKE_CXX_COMPILER")
    if not compiler:
        raise RuntimeError(f"Missing CMAKE_CXX_COMPILER: {build}")
    commands = [entry for entry in json.loads(compilation.read_text())
                if Path(entry["file"]).name in
                ("benchmark_engine.cpp", "inference.cpp", "training.cpp")]
    if {Path(entry["file"]).name for entry in commands} != {
            "benchmark_engine.cpp", "inference.cpp", "training.cpp"}:
        raise RuntimeError(f"Missing engine compile commands: {build}")
    exe = build / "benchmarks" / "benchmark_engine"
    if not exe.is_file():
        raise RuntimeError(f"Missing benchmark_engine executable: {exe}")
    return {
        "root": str(root), "checkout": sha, "submodules": pins,
        "executable": str(exe), "executable_sha256": digest(exe),
        "cmake_cache_sha256": digest(cache),
        "compile_commands_sha256": digest(compilation),
        "engine_compile_commands": commands,
        "compiler": compiler, "compiler_version": capture([compiler, "--version"], root),
        "cmake_version": capture(["cmake", "--version"], root),
        "cmake_configuration": {
            key: value for key, value in entries.items()
            if key.startswith(("CMAKE_CXX_", "CMAKE_EXE_LINKER_FLAGS",
                               "CMAKE_SHARED_LINKER_FLAGS", "CMAKE_OSX_"))
            or key in ("CMAKE_BUILD_TYPE", "CMAKE_GENERATOR")
        },
    }


def parse_validation(lines, case):
    found = [line for line in lines if line.startswith("validation,")]
    if case["operation"] not in ("train_epochs", "time_to_target"):
        if found:
            raise RuntimeError("Unexpected validation record for fixed-work case")
        return None
    if len(found) != 1:
        raise RuntimeError(f"Expected one validation record, found {len(found)}")
    fields = next(csv.reader([found[0]]))
    if len(fields) != 11:
        raise RuntimeError(f"Malformed validation record: {found[0]}")
    _, shape, batch, seed, epochs, steps, initial, final, dataset, target, status = fields
    expected_steps = int(epochs) * ((case["dataset_size"] + case["batch"] - 1) // case["batch"])
    if (shape != case["shape"] or int(batch) != case["batch"] or int(seed) != 42
            or int(dataset) != case["dataset_size"] or int(steps) != expected_steps
            or int(epochs) > case["epochs"]):
        raise RuntimeError(f"Validation workload mismatch: {found[0]}")
    initial_value, final_value = float(initial), float(final)
    if not math.isfinite(initial_value) or not math.isfinite(final_value):
        raise RuntimeError(f"Nonfinite validation loss: {found[0]}")
    expected_status = "fixed" if case["operation"] == "train_epochs" else (
        "reached" if final_value <= case["target_loss"] else "censored")
    if status != expected_status:
        raise RuntimeError(f"Incorrect target status: {found[0]}")
    return {
        "completed_epochs": int(epochs), "steps": int(steps),
        "initial_loss": initial, "final_loss": final,
        "dataset_size": int(dataset), "target_loss": float(target),
        "status": status,
    }


def verify(csv_path, stderr_path, case, mode, samples, warmups, *, workers=1):
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise RuntimeError(f"Expected one benchmark result: {csv_path}")
    row = rows[0]
    expected = {
        "parameters": parameter_count(case["shape"]), "batch": case["batch"],
        "seed": 42, "samples": samples, "warmups": warmups, "workers": workers,
    }
    if (row["shape"] != case["shape"] or row["operation"] != case["operation"]
            or any(int(row[key]) != value for key, value in expected.items())):
        raise RuntimeError(f"Unexpected benchmark settings: {csv_path}")
    median, low, high, mad, p95 = (
        float(row[key]) for key in
        ("median_ns", "min_ns", "max_ns", "mad_ns", "p95_ns"))
    if (not all(math.isfinite(x) and x >= 0 for x in (median, low, high, mad, p95))
            or not 0 < low <= median <= high or not low <= p95 <= high):
        raise RuntimeError(f"Invalid timing distribution: {csv_path}")
    lines = stderr_path.read_text(errors="replace").splitlines()
    if mode in ("e3", None):
        if any(line.startswith(("forward_path,", "panel_rows,")) for line in lines):
            raise RuntimeError(f"Unexpected explicit forward path: {stderr_path}")
    else:
        for key, value in (("forward_path", mode), ("panel_rows", "16")):
            if [line.split(",", 1)[1] for line in lines
                    if line.startswith(key + ",")] != [value]:
                raise RuntimeError(f"Missing or mismatched {key}: {stderr_path}")
    panel = None
    if mode == "candidate":
        simd = [line.split(",", 1)[1] for line in lines
                if line.startswith("candidate_simd_available,")]
        if simd != ["1"]:
            raise RuntimeError(f"Candidate campaign requires SIMD, got {simd!r}")
        panels = [line.split(",", 1)[1] for line in lines
                  if line.startswith("candidate_panel_rows,")]
        expected_panel = candidate_panel(case["shape"], case["batch"])
        if panels != [str(expected_panel)]:
            raise RuntimeError(f"Candidate panel mismatch: {panels!r}, expected {expected_panel}")
        panel = expected_panel
        if case["operation"] in ("train_epochs", "time_to_target"):
            validation_panels = [line.split(",", 1)[1] for line in lines
                                 if line.startswith("candidate_validation_panel_rows,")]
            expected_validation = candidate_panel(case["shape"], 256)
            if validation_panels != [str(expected_validation)]:
                raise RuntimeError(
                    f"Candidate validation panel mismatch: {validation_panels!r}, "
                    f"expected {expected_validation}")
    rss = [line.split(",", 1)[1] for line in lines
           if line.startswith("process_peak_rss_bytes,")]
    if len(rss) != 1 or (rss[0] != "unavailable" and int(rss[0]) <= 0):
        raise RuntimeError(f"Missing process peak RSS: {stderr_path}")
    validation = parse_validation(lines, case)
    return {
        "median_ns": median, "min_ns": low, "max_ns": high,
        "mad_ns": mad, "p95_ns": p95,
        "peak_rss_bytes": None if rss[0] == "unavailable" else int(rss[0]),
        "candidate_panel_rows": panel, "validation": validation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--e3-build-dir", type=Path, default=Path("../ann-e3/build-release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=(3, 6), default=None)
    parser.add_argument("--focused-xeon", action="store_true",
                        help="Six-round retest of Xeon W-2155 training outliers only")
    parser.add_argument("--conditions", default="")
    args = parser.parse_args()
    rounds = args.rounds if args.rounds is not None else (6 if args.focused_xeon else 3)
    if args.focused_xeon and rounds != 6:
        parser.error("--focused-xeon requires exactly six balanced rounds")
    if sys.platform not in ("darwin", "linux"):
        parser.error("Use a macOS or Linux single-configuration Release build")
    root = Path(__file__).resolve().parents[1]
    host_hardware = hardware(root)
    if args.focused_xeon:
        if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
            parser.error("--focused-xeon is restricted to Linux x86-64 Xeon W-2155")
        if "xeon(r) w-2155" not in json.dumps(host_hardware).lower():
            parser.error("--focused-xeon requires an Intel Xeon W-2155 host")
    current = inspect_build(args.build_dir, root)
    e3 = inspect_build(args.e3_build_dir, expected_sha=E3_SHA)
    if Path(current["root"]) == Path(e3["root"]):
        parser.error("E3 and current builds must use separate worktrees and build directories")
    builds = {"e3": e3, "e5": current, "candidate": current}
    executables = {mode: Path(builds[mode]["executable"]) for mode in MODES}
    output = args.output.resolve()
    identity = {
        "campaign": ("E6d-Xeon-focused-regression-retest" if args.focused_xeon
                     else "E6d-matched-engine-dispatch"),
        "focused_xeon": args.focused_xeon,
        "started_utc": timestamp(),
        "builds": builds,
        "collector_sha256": digest(Path(__file__)),
        "system": platform.system(), "release": platform.release(),
        "machine": platform.machine(), "hardware": host_hardware,
        "energy_before": energy(root), "conditions": args.conditions,
        "rounds": rounds, "modes": MODES,
        "cases": [], "runs": [], "paired": [], "campaign_complete": False,
    }
    cases = []
    if args.focused_xeon:
        cases = [
            {"id": "multidimensional-b64-train_step",
             "shape": "multidimensional", "batch": 64,
             "operation": "train_step"},
            {"id": "cartpole-b64-epochs",
             "shape": "cartpole", "batch": 64,
             "operation": "train_epochs", "epochs": 5,
             "dataset_size": 1024, "target_loss": 0.0},
        ]
    else:
        for shape, batch in FIXED_CASES:
            for operation in ("infer_batch", "train_step"):
                cases.append({
                    "id": f"{shape}-b{batch}-{operation}", "shape": shape,
                    "batch": batch, "operation": operation,
                })
        for shape, batch, epochs, dataset_size in EPOCH_CASES:
            cases.append({
                "id": f"{shape}-b{batch}-epochs", "shape": shape, "batch": batch,
                "operation": "train_epochs", "epochs": epochs,
                "dataset_size": dataset_size, "target_loss": 0.0,
            })
        for shape, batch, epochs, dataset_size, target in TARGET_CASES:
            cases.append({
                "id": f"{shape}-b{batch}-target", "shape": shape, "batch": batch,
                "operation": "time_to_target", "epochs": epochs,
                "dataset_size": dataset_size, "target_loss": target,
            })
    identity["cases"] = cases
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        manifest.write_text(json.dumps(identity, indent=2) + "\n")

    def run_one(round_index, case, mode, order_index):
        fixed = case["operation"] in ("infer_batch", "train_step")
        samples, warmups = (7, 2) if fixed else (3, 1)
        exe = executables[mode]
        command = [
            str(exe), "--concurrency", "0", "--seed", "42",
            "--shape", case["shape"], "--batch-size", str(case["batch"]),
            "--operation", case["operation"],
            "--samples", str(samples), "--warmups", str(warmups),
        ]
        if mode != "e3":
            command += ["--forward-path", mode]
        if not fixed:
            if case["dataset_size"] % case["batch"] != 0:
                raise RuntimeError(f"Epoch dataset must be divisible by batch: {case}")
            command += ["--epochs", str(case["epochs"]),
                        "--dataset-size", str(case["dataset_size"])]
            if case["operation"] == "time_to_target":
                command += ["--target-loss", str(case["target_loss"])]
        name = f"r{round_index}-{case['id']}-{mode}"
        record = {
            "name": name, "round": round_index, "case": case,
            "mode": mode, "order_index": order_index, "command": command,
            "status": "started", "started_utc": timestamp(),
        }
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        csv_path = output / (name + ".csv")
        stderr_path = output / (name + ".stderr.txt")
        try:
            with csv_path.open("w") as stdout, stderr_path.open("w") as stderr:
                result = subprocess.run(command, cwd=root if mode != "e3" else Path(e3["root"]),
                                        stdout=stdout, stderr=stderr)
            record.update(returncode=result.returncode, ended_utc=timestamp())
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, command)
            record["result"] = verify(csv_path, stderr_path, case, mode, samples, warmups)
            record["status"] = "completed"
            save()
        except Exception as error:
            record["status"] = "failed"
            record["error"] = repr(error)
            record["ended_utc"] = timestamp()
            save()
            raise

    save()
    try:
        orders = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        for round_index in range(1, rounds + 1):
            order = orders[(round_index - 1) % 3]
            if round_index > 3:
                order = tuple(reversed(order))
            traversal = cases if round_index % 2 else reversed(cases)
            for case in traversal:
                for order_index, mode_index in enumerate(order):
                    mode = MODES[mode_index]
                    run_one(round_index, case, mode, order_index)
        by_key = {}
        for record in identity["runs"]:
            by_key.setdefault((record["round"], record["case"]["id"]), {})[
                record["mode"]] = record["result"]
        for (round_index, case_id), values in sorted(by_key.items()):
            if set(values) != set(MODES):
                raise RuntimeError(f"Incomplete paired block: {round_index} {case_id}")
            e3_result, e5_result, candidate_result = (
                values["e3"], values["e5"], values["candidate"])
            e5_validation = e5_result["validation"]
            candidate_validation = candidate_result["validation"]
            if e5_validation is not None:
                keys = ("completed_epochs", "steps", "initial_loss", "final_loss", "status")
                if any(e5_validation[key] != candidate_validation[key] for key in keys):
                    raise RuntimeError(
                        f"E5/candidate training trajectory mismatch: {round_index} {case_id}")
            is_target = case_id.endswith("-target")
            target_reached = (
                e5_validation is not None
                and e5_validation["status"] == "reached"
                and candidate_validation["status"] == "reached"
            ) if is_target else None
            e3_target_reached = (
                e3_result["validation"] is not None
                and e3_result["validation"]["status"] == "reached"
                and e5_validation is not None
                and e5_validation["status"] == "reached"
            ) if is_target else None
            paired = {
                "round": round_index, "case": case_id,
                "median_ns": {mode: values[mode]["median_ns"] for mode in MODES},
                "elapsed_ratio_e3_over_e5": (
                    e3_result["median_ns"] / e5_result["median_ns"]),
                "elapsed_ratio_e5_over_candidate": (
                    e5_result["median_ns"] / candidate_result["median_ns"]),
                "speedup_e3_over_e5": (
                    e3_result["median_ns"] / e5_result["median_ns"]
                    if e3_target_reached is not False else None),
                "speedup_e5_over_candidate": (
                    e5_result["median_ns"] / candidate_result["median_ns"]
                    if target_reached is not False else None),
                "peak_rss_bytes": {
                    mode: values[mode]["peak_rss_bytes"] for mode in MODES
                },
                "candidate_minus_e5_peak_rss_bytes": (
                    None if candidate_result["peak_rss_bytes"] is None
                    or e5_result["peak_rss_bytes"] is None else
                    candidate_result["peak_rss_bytes"] - e5_result["peak_rss_bytes"]),
                "validation": {
                    "e3": e3_result["validation"],
                    "e5": e5_validation,
                    "candidate": candidate_validation,
                },
                "time_to_target_comparable": target_reached,
            }
            identity["paired"].append(paired)
        if args.focused_xeon:
            for case in cases:
                positions = [
                    record["order_index"] for record in identity["runs"]
                    if record["case"]["id"] == case["id"]
                ]
                if len(positions) != 18 or any(positions.count(i) != 6 for i in range(3)):
                    raise RuntimeError(
                        f"Unbalanced six-round launch positions for {case['id']}: {positions}")
        for mode, build in builds.items():
            root_path = Path(build["root"])
            if (digest(Path(build["executable"])) != build["executable_sha256"]
                    or capture(["git", "rev-parse", "HEAD"], root_path) != build["checkout"]
                    or capture(["git", "submodule", "status"], root_path) != build["submodules"]
                    or capture(["git", "status", "--porcelain", "--untracked-files=no"], root_path)):
                raise RuntimeError(f"{mode} checkout, dependencies or executable changed")
        identity["campaign_complete"] = True
    finally:
        identity["energy_after"] = energy(root)
        identity["ended_utc"] = timestamp()
        save()
    print(output)


if __name__ == "__main__":
    main()
