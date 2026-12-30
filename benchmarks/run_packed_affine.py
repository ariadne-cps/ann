#!/usr/bin/env python3
"""Collect matched local full-layer affine timings and first-panel diagnostics."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from run_engine_baseline import capture, digest, optional_capture


# Includes short, odd/fringe, common hidden-layer and stress dimensions.
SHAPES = ((2, 1), (4, 64), (7, 9), (127, 129), (128, 128),
          (256, 256), (512, 512))
BATCHES = (1, 3, 16, 64)
PANELS = (4, 16, 64)
MODES = ("direct", "packed", "packed-pair", "pack-only", "compute-only", "compute-pair")
# Full-layer triplets are measured together; diagnostics form a separate triplet.
FULL_MODES = MODES[:3]
DIAGNOSTIC_MODES = MODES[3:]


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def hardware(root):
    if sys.platform == "darwin":
        raw = optional_capture(["system_profiler", "-json", "SPHardwareDataType",
                                "SPDisplaysDataType"], root)
        # Keep hardware fields only, never serial numbers, UUIDs or display IDs.
        allowed = {"machine_name", "machine_model", "model_number", "chip_type",
                   "number_processors", "physical_memory", "sppci_model",
                   "sppci_cores", "sppci_bus", "sppci_vendor",
                   "spdisplays_metal", "spdisplays_metal_version",
                   "spdisplays_device_type", "spdisplays_vendor",
                   "spdisplays_metalfamily", "spdisplays_metal_family",
                   "spdisplays_metal_support", "sppci_metal", "sppci_metalfamily"}
        profile = {}
        if raw:
            for section, items in json.loads(raw).items():
                profile[section] = [{k: v for k, v in item.items()
                                     if k in allowed} for item in items]
        # The text presentation can expose the Metal version even when the JSON
        # schema differs between macOS versions. Retain only Metal Support lines.
        display_text = optional_capture(["system_profiler", "SPDisplaysDataType"], root)
        metal_support = [line.strip() for line in (display_text or "").splitlines()
                         if re.match(r"^\s*Metal(?:\s+Support|\s+Family|\s+Version)?\s*:",
                                     line, re.IGNORECASE)]
        return {
            "profile": profile,
            "metal_support": metal_support,
            "sysctl": {key: optional_capture(["sysctl", "-n", key], root)
                       for key in ("hw.model", "hw.memsize", "hw.physicalcpu",
                                   "hw.logicalcpu", "hw.perflevel0.physicalcpu",
                                   "hw.perflevel1.physicalcpu",
                                   "machdep.cpu.brand_string")},
            "macos_version": optional_capture(["sw_vers"], root),
        }
    return {"cpu": optional_capture(["lscpu"], root),
            "gpu": optional_capture(["lspci", "-nn"], root)}


def energy(root):
    if sys.platform == "darwin":
        return {key: optional_capture(["pmset", "-g", arg], root)
                for key, arg in (("power_source", "batt"), ("settings", "custom"),
                                 ("thermal", "therm"))}
    return {"governor": optional_capture(
                ["sh", "-c", "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"], root),
            "power_supply": optional_capture(
                ["sh", "-c", "for f in /sys/class/power_supply/*/online; do "
                 "[ ! -r \"$f\" ] || cat \"$f\"; done"], root)}


def verify_csv(path, width, rows, batch, panel, mode, iterations, samples, warmups):
    with path.open(newline="") as stream:
        result = list(csv.DictReader(stream))
    if len(result) != 1:
        raise RuntimeError(f"Expected exactly one result: {path}")
    row = result[0]
    panel = min(panel, rows)
    scope = "full-layer" if mode in FULL_MODES else "first-panel"
    expected = {"inputs": width, "outputs": rows, "batch": batch,
                "panel_rows": panel, "iterations": iterations,
                "scratch_bytes": 0 if mode == "direct" else width * panel * 8,
                "samples": samples, "warmups": warmups, "workers": 1}
    if (row["mode"] != mode or row["scope"] != scope
            or any(int(row[key]) != value for key, value in expected.items())):
        raise RuntimeError(f"Unexpected result settings: {path}")
    values = [float(row[key]) for key in
              ("median_ns", "min_ns", "max_ns", "mad_ns", "p95_ns")]
    if (any(not math.isfinite(v) or v < 0 for v in values)
            or not 0 < values[1] <= values[0] <= values[2]
            or not values[1] <= values[4] <= values[2]):
        raise RuntimeError(f"Invalid timing distribution: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6, choices=(2, 6),
                        help="Six rounds cover all three-mode orders; two are exploratory")
    parser.add_argument("--conditions", default="",
                        help="Optional maintainer note about power and environment")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    build = args.build_dir.resolve()
    output = args.output.resolve()
    if sys.platform not in ("darwin", "linux"):
        parser.error("macOS or Linux single-configuration Release required")
    exe = build / "benchmarks" / "benchmark_packed_affine"
    cache = build / "CMakeCache.txt"
    compilation = build / "compile_commands.json"
    if not all(p.is_file() for p in (exe, cache, compilation)):
        parser.error("Build benchmark_packed_affine with Release and compile commands")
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
                if Path(entry["file"]).name == "benchmark_packed_affine.cpp"]
    if len(commands) != 1:
        parser.error("Missing or ambiguous benchmark compile command")

    candidates = []
    if sys.platform == "darwin":
        tool = optional_capture(["xcrun", "--find", "llvm-objdump"], root)
        if tool:
            candidates.append(tool)
    for name in ("llvm-objdump", "objdump"):
        tool = shutil.which(name)
        if tool and tool not in candidates:
            candidates.append(tool)
    if not candidates:
        parser.error("llvm-objdump or objdump required")
    identity = {
        "started_utc": timestamp(), "checkout": capture(["git", "rev-parse", "HEAD"], root),
        "submodules": pins, "executable_sha256": digest(exe),
        "collector_sha256": digest(Path(__file__)),
        "cache_sha256": digest(cache), "compile_commands_sha256": digest(compilation),
        "benchmark_compile_command": commands[0],
        "compiler_version": capture([compiler, "--version"], root),
        "cmake_version": capture(["cmake", "--version"], root),
        "system": platform.system(), "release": platform.release(),
        "machine": platform.machine(), "hardware": hardware(root),
        "energy_before": energy(root), "conditions": args.conditions,
        "rounds": args.rounds, "shapes": SHAPES, "batches": BATCHES,
        "panels": PANELS, "modes": MODES, "campaign": "E6a3b2",
        "runs": [], "disassembly_attempts": [],
        "campaign_complete": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        manifest.write_text(json.dumps(identity, indent=2) + "\n")

    def run(round_index, width, rows, batch, panel, mode, preflight=False):
        panel = min(rows, panel)
        # Equal repetition counts within direct/packed comparisons.
        # Target sufficient work without imposing a fixed runtime.
        iterations = max(1, min(8192, 262144 // (width * rows * batch)))
        if mode == "pack-only":
            iterations = max(1, min(8192, 262144 // (width * panel)))
        if mode in ("compute-only", "compute-pair"):
            iterations = max(1, min(8192, 262144 // (width * panel * batch)))
        samples, warmups = 7, 3
        if preflight:
            iterations, samples, warmups = 2, 3, 1
        name = f"r{round_index}-{width}x{rows}-b{batch}-p{panel}-{mode}"
        command = [str(exe), "--concurrency", "0", "--inputs", str(width),
                   "--outputs", str(rows), "--batch-size", str(batch),
                   "--panel-rows", str(panel), "--mode", mode,
                   "--iterations", str(iterations), "--samples", str(samples),
                   "--warmups", str(warmups)]
        record = {"name": name, "round": round_index, "preflight": preflight,
                  "command": command, "status": "started", "started_utc": timestamp()}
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
        verify_csv(csv_path, width, rows, batch, panel, mode, iterations, samples, warmups)
        markers = [line.split(",", 1)[1] for line in stderr_path.read_text(
            errors="replace").splitlines() if line.startswith("packed_candidate,")]
        if len(markers) != 1 or markers[0] not in ("neon", "avx-fma", "portable"):
            raise RuntimeError(f"Missing candidate identity: {stderr_path}")
        if identity.get("candidate", markers[0]) != markers[0]:
            raise RuntimeError("Candidate changed during campaign")
        identity["candidate"] = markers[0]
        record["status"] = "completed"
        save()

    save()
    try:
        for mode in MODES:
            run(0, 7, 9, 3, 9, mode, True)
        disassembly = output / "disassembly.txt"
        for tool in candidates:
            command = [tool, "-d", "-C", str(exe)]
            with disassembly.open("w") as stdout:
                result = subprocess.run(command, cwd=root, stdout=stdout,
                                        stderr=subprocess.PIPE, text=True)
            identity["disassembly_attempts"].append(
                {"command": command, "returncode": result.returncode, "stderr": result.stderr})
            save()
            if result.returncode == 0 and disassembly.stat().st_size:
                identity["disassembly_sha256"] = digest(disassembly)
                identity["disassembly_tool_version"] = optional_capture([tool, "--version"], root)
                break
        else:
            raise RuntimeError("Disassembly failed")
        cases = [(w, r, b, p) for w, r in SHAPES for b in BATCHES
                 for p in sorted({min(r, p) for p in PANELS})]
        # All six permutations within each triplet, alternating case traversal
        # and which triplet goes first. The same case and round remain paired.
        permutations = ((0, 1, 2), (2, 1, 0), (1, 2, 0),
                        (0, 2, 1), (2, 0, 1), (1, 0, 2))
        for round_index in range(1, args.rounds + 1):
            order = cases if round_index % 2 else list(reversed(cases))
            permutation = permutations[round_index - 1]
            groups = (FULL_MODES, DIAGNOSTIC_MODES)
            if round_index % 2 == 0:
                groups = tuple(reversed(groups))
            for w, r, b, p in order:
                for group in groups:
                    for index in permutation:
                        run(round_index, w, r, b, p, group[index])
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
