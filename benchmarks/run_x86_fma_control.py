#!/usr/bin/env python3
"""Collect matched x86 scalar-FMA and AVX+FMA controls (E5e3c)."""

import argparse
import csv
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from run_engine_baseline import capture, digest, optional_capture


WIDTHS = (1, 3, 8, 16, 31, 64, 127)
VARIANTS = ("scalar", "scalar-fma", "avx-fma")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def read_cmake_cache(path):
    """Parse CMakeCache entries without interpreting type names as escapes."""
    entries = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith(("#", "//")):
            continue
        declaration, separator, value = line.partition("=")
        if not separator:
            continue
        key, type_separator, _cache_type = declaration.partition(":")
        if type_separator and key:
            entries[key] = value
    return entries


def read_cmake_compiler_id(build, compiler):
    """Use CMake's generated compiler record, not the driver's banner."""
    compiler_path = Path(compiler).resolve()
    identities = set()
    for record in (build / "CMakeFiles").glob("*/CMakeCXXCompiler.cmake"):
        values = {}
        for line in record.read_text(errors="replace").splitlines():
            line = line.strip()
            for key in ("CMAKE_CXX_COMPILER", "CMAKE_CXX_COMPILER_ID"):
                prefix = 'set(' + key + ' "'
                if line.startswith(prefix) and line.endswith('")'):
                    values[key] = line[len(prefix):-2]
        if (values.get("CMAKE_CXX_COMPILER")
                and Path(values["CMAKE_CXX_COMPILER"]).resolve() == compiler_path
                and values.get("CMAKE_CXX_COMPILER_ID")):
            identities.add(values["CMAKE_CXX_COMPILER_ID"])
    return next(iter(identities)) if len(identities) == 1 else ""


def verify_csv(path, mode, width, outputs, iterations, warmups, samples):
    if mode == "forward-group":
        operations = (f"affine_group{outputs}",)
        row_calls = iterations * outputs
    else:
        operations = ("affine_row", "reverse_write", "reverse_accumulate")
        row_calls = iterations
    expected = {(width, operation) for operation in operations}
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
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--widths", default="1,3,8,16,31,64,127",
                        help="Comma-separated feature widths (default: full E5e3c set)")
    args = parser.parse_args()
    if not 3 <= args.samples <= 51 or not 1 <= args.warmups <= 100:
        parser.error("samples must be 3..51 and warmups 1..100")
    try:
        widths = tuple(int(value) for value in args.widths.split(","))
    except ValueError:
        parser.error("--widths must be comma-separated integers")
    if (not widths or len(set(widths)) != len(widths)
            or any(width < 1 or width > 127 for width in widths)):
        parser.error("--widths must contain unique widths in 1..127")
    if sys.platform not in ("linux", "darwin") or platform.machine().lower() not in ("x86_64", "amd64"):
        parser.error("native x86-64 Linux/macOS GCC or Clang is required")

    root = Path(__file__).resolve().parents[1]
    build = args.build_dir.resolve()
    output = args.output.resolve()
    exe = build / "benchmarks" / "benchmark_dense_kernels"
    cache = build / "CMakeCache.txt"
    compilation = build / "compile_commands.json"
    if not all(path.is_file() for path in (exe, cache, compilation)):
        parser.error("build benchmark_dense_kernels in Release with compile_commands.json")
    entries = read_cmake_cache(cache)
    if entries.get("CMAKE_BUILD_TYPE") != "Release":
        parser.error("a single-configuration Release build is required")
    if Path(entries.get("CMAKE_HOME_DIRECTORY", "")).resolve() != root:
        parser.error("build directory must belong to this checkout")
    clean = ["git", "status", "--porcelain", "--untracked-files=no"]
    if capture(clean, root):
        parser.error("use a clean tracked checkout and dependency state")
    compiler = entries.get("CMAKE_CXX_COMPILER")
    if not compiler:
        parser.error("compiler identity missing from CMake cache")
    compiler_id = read_cmake_compiler_id(build, compiler)
    if compiler_id not in ("GNU", "Clang", "AppleClang"):
        parser.error("GCC or Clang required; CMake compiler ID: "
                     + (compiler_id or "missing or ambiguous"))
    compiler_version = capture([compiler, "--version"], root)
    commands = [entry for entry in json.loads(compilation.read_text())
                if Path(entry["file"]).resolve().parent in (root / "src", root / "benchmarks")]
    if not any(Path(entry["file"]).name == "benchmark_dense_kernels.cpp" for entry in commands):
        parser.error("benchmark compile command missing")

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
        parser.error("llvm-objdump or objdump is required")

    orders = list(itertools.permutations(VARIANTS))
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
        "compiler_id": compiler_id,
        "compiler_version": compiler_version,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "hardware": (optional_capture(["sysctl", "-n", "machdep.cpu.brand_string",
                                        "hw.physicalcpu", "hw.logicalcpu", "hw.memsize"], root)
                     if sys.platform == "darwin" else optional_capture(["lscpu"], root)),
        "variants": VARIANTS,
        "balanced_launch_orders": orders,
        "feature_widths": widths,
        "forward_output_counts": (1, 2, 3, 4),
        "samples": args.samples,
        "warmups": args.warmups,
        "runs": [],
        "disassembly_attempts": [],
        "campaign_complete": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        manifest.write_text(json.dumps(identity, indent=2) + "\n")

    def run(trial, mode, variant, width, outputs=4, preflight=False):
        iterations = 16 if preflight else (8192 if width <= 16 else 4096)
        warmups = 1 if preflight else args.warmups
        samples = 3 if preflight else args.samples
        name = f"t{trial:02d}-{mode}-w{width}-o{outputs}-{variant}"
        command = [str(exe), "--concurrency", "0", "--" + mode, variant,
                   "--width", str(width), "--iterations", str(iterations),
                   "--warmups", str(warmups), "--samples", str(samples)]
        if mode == "forward-group":
            command += ["--forward-outputs", str(outputs)]
        record = {"name": name, "trial": trial, "mode": mode, "variant": variant,
                  "width": width, "outputs": outputs if mode == "forward-group" else None,
                  "preflight": preflight, "command": command,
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
        record["rows"] = verify_csv(csv_path, mode, width, outputs,
                                    iterations, warmups, samples)
        record["status"] = "completed"
        save()

    save()
    try:
        # Preflight every candidate in both arithmetic paths before the
        # longer campaign; explicit ISA unavailability is a hard failure.
        for variant in VARIANTS:
            run(0, "reverse-kernel", variant, 9, preflight=True)
            for outputs in (1, 4):
                run(0, "forward-group", variant, 9, outputs, preflight=True)

        # Disassemble the exact measured executable before timing.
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
            raise RuntimeError("no successful executable disassembly; partial evidence retained")

        # Six permutations balance each candidate's launch position.
        # Alternate forward/reverse ordering and rotate feature widths.
        for trial, order in enumerate(orders, 1):
            rotated_widths = widths[(trial - 1) % len(widths):] + widths[:(trial - 1) % len(widths)]
            modes = ("forward-group", "reverse-kernel")
            if trial % 2 == 0:
                modes = modes[::-1]
            for width in rotated_widths:
                for mode in modes:
                    if mode == "forward-group":
                        for outputs in (1, 2, 3, 4):
                            for variant in order:
                                run(trial, mode, variant, width, outputs)
                    else:
                        for variant in order:
                            run(trial, mode, variant, width)
        if (digest(exe) != identity["executable_sha256"]
                or digest(cache) != identity["cmake_cache_sha256"]
                or digest(compilation) != identity["compile_commands_sha256"]
                or digest(Path(__file__)) != identity["collector_sha256"]
                or capture(["git", "rev-parse", "HEAD"], root) != identity["checkout"]
                or capture(["git", "submodule", "status"], root) != identity["submodules"]
                or capture(clean, root)):
            raise RuntimeError("checkout, dependencies, configuration or executable changed")
        identity["campaign_complete"] = True
    finally:
        identity["ended_utc"] = timestamp()
        save()
    print(output)


if __name__ == "__main__":
    main()
