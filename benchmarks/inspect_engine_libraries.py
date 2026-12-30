#!/usr/bin/env python3
"""Identify and disassemble the ANN shared library actually loaded by benchmark_engine."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def run(command, cwd, env=None, check=True):
    result = subprocess.run(command, cwd=cwd, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}\n{result.stderr}")
    return result


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_loaded_library(text, loader):
    """Return actual loaded ANN libraries, not paths merely tried by the loader."""
    matches = set()
    if loader == "glibc":
        # LD_DEBUG=libs prints many "trying file=" candidates, including
        # glibc-hwcaps fallbacks. Only "calling init:" identifies the DSO
        # that the dynamic loader actually mapped and initialized.
        for line in text.splitlines():
            marker = "calling init:"
            if marker not in line:
                continue
            value = line.split(marker, 1)[1].strip().rstrip("),;")
            if "libariadne-ann" in value and (value.endswith(".so") or ".so." in value):
                matches.add(str(Path(value).resolve()))
    elif loader == "dyld":
        # DYLD_PRINT_LIBRARIES reports libraries actually loaded by dyld.
        for line in text.splitlines():
            if "ariadne-ann" not in line:
                continue
            for value in re.findall(r"(/[^\\s:]+libariadne-ann[^\\s:]*)", line):
                value = value.rstrip("),;")
                if value.endswith(".dylib"):
                    matches.add(str(Path(value).resolve()))
    else:
        raise ValueError(f"unsupported loader kind: {loader}")
    return sorted(matches)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("."))
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-simd", action="store_true")
    args = parser.parse_args()

    if sys.platform not in ("darwin", "linux"):
        parser.error("shared-library inspection currently supports macOS and Linux")
    source = args.source_dir.resolve()
    build = args.build_dir.resolve()
    output = args.output.resolve()
    exe = build / "benchmarks" / "benchmark_engine"
    cache = build / "CMakeCache.txt"
    if not exe.is_file() or not cache.is_file():
        parser.error("build benchmark_engine in the selected build directory")
    if output.exists():
        parser.error("output directory already exists; choose a fresh directory")
    cache_entries = {}
    for line in cache.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.startswith("CMAKE_HOME_DIRECTORY:"):
            cache_entries["CMAKE_HOME_DIRECTORY"] = value
    if Path(cache_entries.get("CMAKE_HOME_DIRECTORY", "")).resolve() != source:
        parser.error("selected build directory does not belong to source-dir")

    source_head = run(["git", "rev-parse", "HEAD"], source, check=False)
    source_status = run(["git", "status", "--porcelain", "--untracked-files=no"],
                        source, check=False)
    source_submodules = run(["git", "submodule", "status"], source, check=False)
    if source_head.returncode or source_status.returncode or source_submodules.returncode:
        raise RuntimeError("could not identify source Git revision and submodule state")
    if source_status.stdout.strip():
        raise RuntimeError("source checkout has tracked modifications; use a clean checkout")
    # CMake may fetch dependencies into the build tree without initializing
    # Git submodules. A leading '-' records the exact superproject gitlink
    # pin but means no submodule worktree is present; this is acceptable.
    # Reject only initialized submodules at a different revision ('+') or
    # with merge conflicts ('U').
    if any(line and line[0] in "+U" for line in source_submodules.stdout.splitlines()):
        raise RuntimeError("initialized source submodule checkouts differ from the superproject pins")

    env = os.environ.copy()
    if sys.platform == "darwin":
        loader_kind = "dyld"
        env["DYLD_PRINT_LIBRARIES"] = "1"
        loader_command = ["otool", "-L", str(exe)]
        tool = shutil.which("llvm-objdump")
        if not tool:
            try:
                tool = subprocess.run(["xcrun", "--find", "llvm-objdump"],
                                      check=True, text=True, capture_output=True).stdout.strip()
            except (OSError, subprocess.CalledProcessError):
                tool = None
    else:
        loader_kind = "glibc"
        env["LD_DEBUG"] = "libs"
        loader_command = ["ldd", str(exe)]
        tool = shutil.which("llvm-objdump") or shutil.which("objdump")
    if not tool:
        parser.error("llvm-objdump or objdump is required")

    linked = run(loader_command, source, check=False)
    # benchmark_engine requires at least three measured samples; the
    # loader probe is not a timing campaign, so use the minimum valid count.
    command = [str(exe), "--shape", "pendulum", "--batch-size", "1",
               "--operation", "infer_batch", "--concurrency", "0",
               "--warmups", "0", "--samples", "3"]
    execution = run(command, source, env=env, check=False)
    output.mkdir(parents=True)
    (output / "linked-libraries.txt").write_text(linked.stdout + linked.stderr)
    (output / "loader-diagnostics.txt").write_text(execution.stderr)
    (output / "probe-stdout.txt").write_text(execution.stdout)
    if execution.returncode:
        raise RuntimeError(f"loader probe failed ({execution.returncode}); see {output}")

    loaded = find_loaded_library(execution.stderr, loader_kind)
    if len(loaded) != 1:
        raise RuntimeError("expected exactly one actually loaded libariadne-ann path; found: "
                           + repr(loaded) + f"; see {output}")
    library = Path(loaded[0])
    try:
        library.relative_to(build)
    except ValueError:
        raise RuntimeError(f"loaded ANN library is outside the selected build tree: {library}")
    if not library.is_file():
        raise RuntimeError(f"loaded ANN library does not exist: {library}")

    disassembly_command = [tool, "-d", "-C", str(library)]
    disassembly = run(disassembly_command, source, check=False)
    if disassembly.returncode:
        raise RuntimeError(f"disassembly failed; see {output}: {disassembly.stderr}")
    text = disassembly.stdout
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        instruction_checks = {
            "neon_fmla": "fmla.2d" in text,
            "neon_fmul": "fmul.2d" in text,
            "neon_finite_check": "facge.2d" in text or "facge" in text,
        }
    elif machine in ("x86_64", "amd64"):
        instruction_checks = {
            "avx_fma": "vfmadd" in text,
            "avx_packed_multiply": "vmulpd" in text,
            "avx_mask_check": "vmovmskpd" in text,
        }
    else:
        instruction_checks = {}
    if args.expect_simd and instruction_checks and not all(instruction_checks.values()):
        raise RuntimeError("expected SIMD instructions missing from loaded ANN library: "
                           + repr(instruction_checks) + f"; see {output}")
    (output / "ann-library-disassembly.txt").write_text(text)
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source),
        "source_git_head": source_head.stdout.strip(),
        "source_git_status": source_status.stdout.strip(),
        "source_submodules": source_submodules.stdout.strip(),
        "build_dir": str(build),
        "benchmark_executable": str(exe),
        "benchmark_executable_sha256": digest(exe),
        "probe_command": command,
        "probe_returncode": execution.returncode,
        "linked_library_probe": loader_command,
        "loaded_library_detection": ("glibc LD_DEBUG calling init event"
                                      if loader_kind == "glibc" else "DYLD_PRINT_LIBRARIES"),
        "loaded_ann_library": str(library),
        "ann_library_sha256": digest(library),
        "disassembly_command": disassembly_command,
        "disassembly_tool_version": run([tool, "--version"], source, check=False).stdout.splitlines()[:2],
        "disassembly_sha256": digest(output / "ann-library-disassembly.txt"),
        "machine": machine,
        "instruction_checks": instruction_checks,
        "expect_simd": args.expect_simd,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
