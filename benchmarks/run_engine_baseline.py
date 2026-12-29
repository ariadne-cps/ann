#!/usr/bin/env python3
"""Collect local ANN engine and optional dense-kernel evidence; never invoke from CI."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys


def capture(command, cwd):
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def optional_capture(command, cwd):
    try:
        return capture(command, cwd)
    except (OSError, subprocess.CalledProcessError):
        return None


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed-work", action="store_true", help="Also repeat the initial fixed-work sweep")
    parser.add_argument("--dense-kernels", action="store_true", help="Also collect the native hot-row kernel sweep")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    build = args.build_dir.resolve()
    output = args.output.resolve()
    exe = build / "benchmarks" / ("benchmark_engine.exe" if sys.platform == "win32" else "benchmark_engine")
    kernel_exe = build / "benchmarks" / ("benchmark_dense_kernels.exe" if sys.platform == "win32" else "benchmark_dense_kernels")
    if args.dense_kernels and not kernel_exe.is_file():
        parser.error("build benchmark_dense_kernels first")
    cache = build / "CMakeCache.txt"
    if not exe.is_file() or not cache.is_file():
        parser.error("configure and build benchmark_engine first")
    entries = dict(re.findall(r"^([^#/:\n][^:\n]*):[^=\n]*=(.*)$", cache.read_text(), re.M))
    if entries.get("CMAKE_BUILD_TYPE") != "Release":
        parser.error("a single-configuration Release build is required")
    if "CMAKE_HOME_DIRECTORY" not in entries or Path(entries["CMAKE_HOME_DIRECTORY"]).resolve() != root:
        parser.error("the build directory must belong to this checkout")
    if capture(["git", "status", "--porcelain", "--untracked-files=no"], root):
        parser.error("tracked changes or modified submodules: use a clean checkout")
    compiler = entries.get("CMAKE_CXX_COMPILER")
    identity = {
        "checkout": capture(["git", "rev-parse", "HEAD"], root),
        "submodules": capture(["git", "submodule", "status"], root),
        "executable_sha256": digest(exe),
        "cmake_version": capture(["cmake", "--version"], root),
        "cmake_cache_sha256": digest(cache),
        "cmake_configuration": {k: v for k, v in entries.items() if k.startswith(("CMAKE_CXX_", "CMAKE_EXE_LINKER_FLAGS", "CMAKE_SHARED_LINKER_FLAGS", "CMAKE_OSX_")) or k in ("CMAKE_BUILD_TYPE", "CMAKE_GENERATOR")},
        "compiler_version": optional_capture([compiler, "--version"], root) if compiler else None,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "hardware": (optional_capture(["sysctl", "-n", "machdep.cpu.brand_string", "hw.physicalcpu", "hw.logicalcpu", "hw.memsize"], root) if sys.platform == "darwin" else optional_capture(["lscpu"], root)),
        "runs": [],
    }
    if args.dense_kernels:
        identity["dense_kernels_executable_sha256"] = digest(kernel_exe)
    compilation = build / "compile_commands.json"
    if compilation.is_file():
        identity["compile_commands_sha256"] = digest(compilation)
        identity["ann_compile_commands"] = [entry for entry in json.loads(compilation.read_text())
                                            if Path(entry["file"]).resolve().parent in (root / "src", root / "benchmarks")]
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        manifest.write_text(json.dumps(identity, indent=2) + "\n")

    def run(name, options, executable=exe):
        command = [str(executable), "--concurrency", "0"]
        if executable == exe:
            command += ["--seed", "42"]
        command += options
        record = {"name": name, "command": command, "status": "started"}
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        with (output / (name + ".csv")).open("w") as stdout, (output / (name + ".stderr.txt")).open("w") as stderr:
            result = subprocess.run(command, cwd=root, stdout=stdout, stderr=stderr)
        record["returncode"] = result.returncode
        record["status"] = "completed" if result.returncode == 0 else "failed"
        save()
        result.check_returncode()

    save()
    if args.fixed_work:
        run("fixed-work", ["--warmups", "2", "--samples", "7"])
    for shape, batch in (("pendulum", "16"), ("cartpole", "64"), ("quadrotor", "64")):
        run(shape + "-epochs", ["--shape", shape, "--batch-size", batch, "--operation", "train_epochs", "--epochs", "5", "--dataset-size", "1024", "--warmups", "1", "--samples", "3"])
    run("pendulum-target", ["--shape", "pendulum", "--batch-size", "64", "--operation", "time_to_target", "--epochs", "20", "--dataset-size", "1024", "--target-loss", "0.001", "--warmups", "1", "--samples", "3"])
    if args.dense_kernels:
        run("dense-kernels", ["--iterations", "4096", "--warmups", "3", "--samples", "11"], kernel_exe)
    if (digest(exe) != identity["executable_sha256"]
            or (args.dense_kernels and digest(kernel_exe) != identity["dense_kernels_executable_sha256"])
            or capture(["git", "rev-parse", "HEAD"], root) != identity["checkout"]
            or capture(["git", "submodule", "status"], root) != identity["submodules"]
            or capture(["git", "status", "--porcelain", "--untracked-files=no"], root)):
        raise RuntimeError("checkout, dependencies or executable changed during the campaign")
    identity["campaign_complete"] = True
    save()
    print(output)


if __name__ == "__main__":
    main()
