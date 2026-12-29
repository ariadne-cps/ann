#!/usr/bin/env python3
"""Collect matched local dense-kernel candidate timings and disassembly (E5)."""

import argparse
import csv
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from run_engine_baseline import capture, digest, optional_capture


WIDTHS = (1, 2, 3, 4, 7, 8, 12, 16, 31, 32, 63, 64, 127, 128,
          255, 256, 511, 512, 1024)
SHORT_WIDTHS = (1, 3, 8, 16, 31, 64)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def verify_csv(path, mode, widths, iterations, warmups, samples):
    operations = ("affine_group4",) if mode == "forward-group" else (
        "affine_row", "reverse_write", "reverse_accumulate")
    expected = {(width, operation) for width in widths for operation in operations}
    row_calls = iterations * (4 if mode == "forward-group" else 1)
    seen = set()
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["width"]), row["operation"])
            if key not in expected or key in seen:
                raise RuntimeError(f"unexpected or duplicate case {key}: {path}")
            seen.add(key)
            if (int(row["iterations"]) != row_calls
                    or int(row["warmups"]) != warmups
                    or int(row["samples"]) != samples
                    or int(row["workers"]) != 1):
                raise RuntimeError(f"unexpected measurement settings: {path}")
            values = [float(row[column]) for column in (
                "median_ns_per_row", "min_ns_per_row", "max_ns_per_row",
                "mad_ns_per_row", "p95_ns_per_row")]
            if (any(not math.isfinite(value) or value < 0 for value in values)
                    or values[0] <= 0):
                raise RuntimeError(f"invalid timing distribution: {path}")
    if seen != expected:
        raise RuntimeError(f"incomplete case set: {path}")
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--isa", choices=("neon", "avx-fma", "none"), required=True,
                        help="Explicit native candidate, or none for scalar/portable only")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    build = args.build_dir.resolve()
    output = args.output.resolve()
    if sys.platform not in ("darwin", "linux"):
        parser.error("this collector currently supports macOS and Linux single-config builds")
    exe = build / "benchmarks" / "benchmark_dense_kernels"
    cache = build / "CMakeCache.txt"
    compilation = build / "compile_commands.json"
    if not all(path.is_file() for path in (exe, cache, compilation)):
        parser.error("build benchmark_dense_kernels in Release with CMAKE_EXPORT_COMPILE_COMMANDS=ON")
    entries = dict(re.findall(r"^([^#/:\n][^:\n]*):[^=\n]*=(.*)$", cache.read_text(), re.M))
    if entries.get("CMAKE_BUILD_TYPE") != "Release":
        parser.error("a single-configuration Release build is required")
    if Path(entries.get("CMAKE_HOME_DIRECTORY", "")).resolve() != root:
        parser.error("build directory must belong to this checkout")
    clean_command = ["git", "status", "--porcelain", "--untracked-files=no"]
    if capture(clean_command, root):
        parser.error("use a clean tracked checkout and dependency state")
    compiler = entries.get("CMAKE_CXX_COMPILER")
    if not compiler:
        parser.error("compiler identity missing from CMake cache")
    commands = [entry for entry in json.loads(compilation.read_text())
                if Path(entry["file"]).resolve().parent in (root / "src", root / "benchmarks")]
    if not any(Path(entry["file"]).name == "benchmark_dense_kernels.cpp" for entry in commands):
        parser.error("benchmark compile command missing")

    variants = ["scalar", "portable"]
    if args.isa != "none":
        variants.append(args.isa)
    orders = list(itertools.permutations(variants))
    if len(variants) == 2:
        orders *= 3

    tools = []
    if sys.platform == "darwin":
        tool = optional_capture(["xcrun", "--find", "llvm-objdump"], root)
        if tool:
            tools.append(tool)
    for name in ("llvm-objdump", "objdump"):
        tool = shutil.which(name)
        if tool and tool not in tools:
            tools.append(tool)
    if not tools:
        parser.error("llvm-objdump or objdump is required for executable disassembly")

    identity = {
        "started_utc": timestamp(),
        "checkout": capture(["git", "rev-parse", "HEAD"], root),
        "submodules": capture(["git", "submodule", "status"], root),
        "executable_sha256": digest(exe),
        "collector_sha256": digest(Path(__file__)),
        "cmake_cache_sha256": digest(cache),
        "compile_commands_sha256": digest(compilation),
        "ann_compile_commands": commands,
        "cmake_version": capture(["cmake", "--version"], root),
        "cmake_configuration": {
            k: v for k, v in entries.items()
            if k.startswith(("CMAKE_CXX_", "CMAKE_EXE_LINKER_FLAGS",
                             "CMAKE_SHARED_LINKER_FLAGS", "CMAKE_OSX_"))
            or k in ("CMAKE_BUILD_TYPE", "CMAKE_GENERATOR")},
        "compiler_version": capture([compiler, "--version"], root),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "hardware": (optional_capture(["sysctl", "-n", "machdep.cpu.brand_string",
                                        "hw.physicalcpu", "hw.logicalcpu", "hw.memsize"], root)
                     if sys.platform == "darwin" else optional_capture(["lscpu"], root)),
        "variants": variants,
        "launch_orders": orders,
        "sweep_widths": WIDTHS,
        "isolated_widths": SHORT_WIDTHS,
        "runs": [],
        "disassembly_attempts": [],
        "campaign_complete": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        manifest.write_text(json.dumps(identity, indent=2) + "\n")

    def run(trial, mode, variant, width=None, preflight=False):
        isolated = width is not None
        iterations = (131072 if width <= 16 else 32768) if isolated else 8192
        warmups = 20 if isolated else 5
        samples = 21 if isolated else 11
        if preflight:
            iterations, warmups, samples = 16, 1, 3
        case = f"w{width}" if isolated else "sweep"
        name = f"t{trial:02d}-{case}-{mode}-{variant}"
        command = [str(exe), "--concurrency", "0", "--" + mode, variant,
                   "--iterations", str(iterations), "--warmups", str(warmups),
                   "--samples", str(samples)]
        if isolated:
            command += ["--width", str(width)]
        record = {"name": name, "trial": trial, "mode": mode, "variant": variant,
                  "width": width, "preflight": preflight, "command": command,
                  "started_utc": timestamp(), "status": "started"}
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        csv_path = output / (name + ".csv")
        stderr_path = output / (name + ".stderr.txt")
        with csv_path.open("w") as stdout, stderr_path.open("w") as stderr:
            result = subprocess.run(command, cwd=root, stdout=stdout, stderr=stderr)
        record["returncode"] = result.returncode
        record["ended_utc"] = timestamp()
        record["status"] = "failed"
        save()
        result.check_returncode()
        marker = mode.replace("-", "_") + "," + variant
        if marker not in stderr_path.read_text(errors="replace").splitlines():
            raise RuntimeError(f"requested implementation not identified: {stderr_path}")
        record["rows"] = verify_csv(csv_path, mode, (width,) if isolated else WIDTHS,
                                    iterations, warmups, samples)
        record["status"] = "completed"
        save()

    save()
    try:
        # Fail before a long campaign if an explicit candidate is unavailable.
        for mode in ("reverse-kernel", "forward-group"):
            for variant in variants:
                run(0, mode, variant, 9, preflight=True)

        # Disassemble the actual measured executable, not a separately
        # compiled probe. LLVM/GNU objdump both support -d -C.
        for index, tool in enumerate(tools, 1):
            name = f"disassembly-{index}.txt"
            command = [tool, "-d", "-C", str(exe)]
            record = {"command": command, "file": name,
                      "tool_version": optional_capture([tool, "--version"], root)}
            identity["disassembly_attempts"].append(record)
            save()
            with (output / name).open("w") as stdout, (output / (name + ".stderr")).open("w") as stderr:
                result = subprocess.run(command, cwd=root, stdout=stdout, stderr=stderr)
            record["returncode"] = result.returncode
            save()
            if result.returncode == 0 and (output / name).stat().st_size:
                identity["disassembly_file"] = name
                identity["disassembly_sha256"] = digest(output / name)
                break
        else:
            raise RuntimeError("no successful executable disassembly; retain the partial evidence")

        # Each candidate occupies each launch position equally often.
        # Rotate isolated widths and alternate mode order across trials.
        for trial, order in enumerate(orders, 1):
            modes = ("reverse-kernel", "forward-group")
            if trial % 2 == 0:
                modes = modes[::-1]
            shift = (trial - 1) % len(SHORT_WIDTHS)
            widths = SHORT_WIDTHS[shift:] + SHORT_WIDTHS[:shift]
            for width in (None, *widths):
                for mode in modes:
                    for variant in order:
                        run(trial, mode, variant, width)

        if (digest(exe) != identity["executable_sha256"]
                or digest(cache) != identity["cmake_cache_sha256"]
                or digest(compilation) != identity["compile_commands_sha256"]
                or digest(Path(__file__)) != identity["collector_sha256"]
                or capture(["git", "rev-parse", "HEAD"], root) != identity["checkout"]
                or capture(["git", "submodule", "status"], root) != identity["submodules"]
                or capture(clean_command, root)):
            raise RuntimeError("checkout, dependencies, configuration or executable changed")
        identity["campaign_complete"] = True
    finally:
        identity["ended_utc"] = timestamp()
        save()
    print(output)


if __name__ == "__main__":
    main()
