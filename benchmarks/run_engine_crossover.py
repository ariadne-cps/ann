#!/usr/bin/env python3
"""Collect matched E6c engine inference/training crossover evidence locally."""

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

# Compare the unchanged E5 engine, layer-major direct, and two packed
# panel sizes. All four run in the same process-order block, with
# alternating traversal and cyclic order rotation across rounds.
SHAPES = {"pendulum": (2, 32, 2, 1), "cartpole": (4, 64, 2, 1),
          "manipulator": (12, 128, 2, 6), "quadrotor": (12, 128, 3, 4),
          "multidimensional": (32, 256, 3, 8), "stress": (64, 512, 3, 16)}
BATCHES = (1, 3, 4, 8, 12, 16, 32, 64, 128, 256)
OPERATIONS = ("infer_batch", "train_step")
MODES = (("e5", 16), ("direct", 16), ("packed-pair", 16), ("packed-pair", 64))


def parameter_count(shape):
    inputs, width, depth, outputs = SHAPES[shape]
    return (inputs + 1) * width + (depth - 1) * (width + 1) * width + (width + 1) * outputs


def verify(csv_path, stderr_path, shape, batch, operation, mode, panel, samples, warmups):
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise RuntimeError(f"Expected one result: {csv_path}")
    row = rows[0]
    expected = {"parameters": parameter_count(shape), "batch": batch, "seed": 42,
                "samples": samples, "warmups": warmups, "workers": 1}
    if (row["shape"] != shape or row["operation"] != operation
            or any(int(row[key]) != value for key, value in expected.items())):
        raise RuntimeError(f"Unexpected result settings: {csv_path}")
    median, low, high, mad, p95 = (float(row[key]) for key in
        ("median_ns", "min_ns", "max_ns", "mad_ns", "p95_ns"))
    if (not all(math.isfinite(x) and x >= 0 for x in (median, low, high, mad, p95))
            or not 0 < low <= median <= high or not low <= p95 <= high):
        raise RuntimeError(f"Invalid timing distribution: {csv_path}")
    lines = stderr_path.read_text(errors="replace").splitlines()
    for key, value in (("forward_path", mode), ("panel_rows", str(panel))):
        if [line.split(",", 1)[1] for line in lines if line.startswith(key + ",")] != [value]:
            raise RuntimeError(f"Missing or mismatched {key}: {stderr_path}")
    rss = [line.split(",", 1)[1] for line in lines if line.startswith("process_peak_rss_bytes,")]
    if len(rss) != 1 or (rss[0] != "unavailable" and int(rss[0]) <= 0):
        raise RuntimeError(f"Missing peak RSS: {stderr_path}")
    return {"median_ns": median, "mad_ns": mad, "p95_ns": p95,
            "peak_rss_bytes": None if rss[0] == "unavailable" else int(rss[0])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4, choices=(4, 8),
                        help="Balanced position of each mode in every four-round block")
    parser.add_argument("--conditions", default="")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    build = args.build_dir.resolve()
    output = args.output.resolve()
    if sys.platform not in ("darwin", "linux"):
        parser.error("Use a macOS or Linux single-configuration Release build")
    exe = build / "benchmarks" / "benchmark_engine"
    cache = build / "CMakeCache.txt"
    compilation = build / "compile_commands.json"
    if not all(p.is_file() for p in (exe, cache, compilation)):
        parser.error("Build benchmark_engine with Release and compile commands")
    entries = dict(re.findall(r"^([^#/:\n][^:\n]*):[^=\n]*=(.*)$", cache.read_text(), re.M))
    if (entries.get("CMAKE_BUILD_TYPE") != "Release"
            or Path(entries.get("CMAKE_HOME_DIRECTORY", "")).resolve() != root):
        parser.error("Use a Release build belonging to this checkout")
    clean = ["git", "status", "--porcelain", "--untracked-files=no"]
    if capture(clean, root):
        parser.error("Use a clean tracked checkout")
    pins = capture(["git", "submodule", "status"], root)
    if any(line.startswith(("+", "U")) for line in pins.splitlines()):
        parser.error("Initialized dependencies must match recorded pins")
    compiler = entries.get("CMAKE_CXX_COMPILER")
    if not compiler:
        parser.error("Missing compiler identity")
    commands = [entry for entry in json.loads(compilation.read_text())
                if Path(entry["file"]).name in
                ("benchmark_engine.cpp", "inference.cpp", "training.cpp")]
    if {Path(entry["file"]).name for entry in commands} != {
            "benchmark_engine.cpp", "inference.cpp", "training.cpp"}:
        parser.error("Missing engine compile commands")
    cases = [(shape, batch, operation) for shape in SHAPES
             for batch in BATCHES if shape != "stress" or batch <= 64
             for operation in OPERATIONS]
    identity = {
        "campaign": "E6c-engine-crossover", "started_utc": timestamp(),
        "checkout": capture(["git", "rev-parse", "HEAD"], root),
        "submodules": pins, "executable_sha256": digest(exe),
        "collector_sha256": digest(Path(__file__)),
        "cache_sha256": digest(cache), "compile_commands_sha256": digest(compilation),
        "engine_compile_commands": commands,
        "compiler_version": capture([compiler, "--version"], root),
        "cmake_version": capture(["cmake", "--version"], root),
        "system": platform.system(), "release": platform.release(),
        "machine": platform.machine(), "hardware": hardware(root),
        "energy_before": energy(root), "conditions": args.conditions,
        "rounds": args.rounds, "cases": cases, "modes": MODES,
        "runs": [], "campaign_complete": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        manifest.write_text(json.dumps(identity, indent=2) + "\n")

    def run(round_index, shape, batch, operation, mode, panel, preflight=False):
        samples, warmups = (3, 1) if preflight else (7, 2)
        name = f"r{round_index}-{shape}-b{batch}-{operation}-{mode}-p{panel}"
        command = [str(exe), "--concurrency", "0", "--seed", "42",
                   "--shape", shape, "--batch-size", str(batch), "--operation", operation,
                   "--forward-path", mode, "--panel-rows", str(panel),
                   "--samples", str(samples), "--warmups", str(warmups)]
        record = {"name": name, "round": round_index, "preflight": preflight,
                  "shape": shape, "batch": batch, "operation": operation,
                  "mode": mode, "panel_rows": panel, "command": command,
                  "status": "started", "started_utc": timestamp()}
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        csv_path = output / (name + ".csv")
        stderr_path = output / (name + ".stderr.txt")
        with csv_path.open("w") as stdout, stderr_path.open("w") as stderr:
            result = subprocess.run(command, cwd=root, stdout=stdout, stderr=stderr)
        record.update(returncode=result.returncode, status="failed", ended_utc=timestamp())
        save()
        result.check_returncode()
        record["result"] = verify(csv_path, stderr_path, shape, batch, operation,
                                  mode, panel, samples, warmups)
        record["status"] = "completed"
        save()

    save()
    try:
        for operation in OPERATIONS:
            for mode, panel in MODES:
                run(0, "cartpole", 3, operation, mode, panel, True)
        # Balanced Latin-square positions; the second block reverses the
        # first block's orders. Each comparison is host/case/round-local.
        orders = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
        for round_index in range(1, args.rounds + 1):
            order = orders[(round_index - 1) % 4]
            if round_index > 4:
                order = tuple(reversed(order))
            traversal = cases if round_index % 2 else reversed(cases)
            for shape, batch, operation in traversal:
                for index in order:
                    mode, panel = MODES[index]
                    run(round_index, shape, batch, operation, mode, panel)
        if (digest(exe) != identity["executable_sha256"]
                or digest(cache) != identity["cache_sha256"]
                or digest(compilation) != identity["compile_commands_sha256"]
                or capture(["git", "rev-parse", "HEAD"], root) != identity["checkout"]
                or capture(["git", "submodule", "status"], root) != pins
                or capture(clean, root)):
            raise RuntimeError("Build or checkout changed during campaign")
        identity["campaign_complete"] = True
    finally:
        identity["energy_after"] = energy(root)
        identity["ended_utc"] = timestamp()
        save()


if __name__ == "__main__":
    main()
