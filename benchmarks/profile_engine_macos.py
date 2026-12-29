#!/usr/bin/env python3
"""Collect native macOS ANN profiling evidence without Xcode or Instruments."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_engine_baseline import capture, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("this collector requires macOS")
    root = Path(__file__).resolve().parents[1]
    build = args.build_dir.resolve()
    exe = build / "benchmarks" / "benchmark_engine"
    cache = build / "CMakeCache.txt"
    output = args.output.resolve()
    if not exe.is_file() or not cache.is_file():
        parser.error("build benchmark_engine first")
    for tool in ("/usr/bin/sample", "/usr/bin/malloc_history"):
        if not Path(tool).is_file():
            parser.error("missing native tool: " + tool)
    if capture(["git", "status", "--porcelain", "--untracked-files=no"], root):
        parser.error("use a clean tracked checkout")
    output.mkdir(parents=True, exist_ok=False)
    identity = {
        "checkout": capture(["git", "rev-parse", "HEAD"], root),
        "submodules": capture(["git", "submodule", "status"], root),
        "executable_sha256": digest(exe),
        "cmake_cache_sha256": digest(cache),
        "system": capture(["sw_vers"], root),
        "runs": [],
    }
    manifest = output / "manifest.json"

    def save():
        manifest.write_text(json.dumps(identity, indent=2) + "\n")

    # Do not inherit unrelated allocator/debug settings from the invoking shell.
    normal_env = {k: v for k, v in os.environ.items()
                  if not k.startswith(("Malloc", "DYLD_INSERT_LIBRARIES"))
                  and k != "ARIADNE_ANN_PROFILE_WAIT"}
    common = [str(exe), "--shape", "quadrotor", "--batch-size", "64",
              "--concurrency", "0", "--seed", "42"]

    def profile(name, options, allocation):
        command = common + options
        record = {"name": name, "command": command, "status": "started",
                  "allocation_logging": allocation}
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        env = normal_env.copy()
        if allocation:
            env.update(MallocStackLoggingNoCompact="1", ARIADNE_ANN_PROFILE_WAIT="1")
        diagnostic = output / (name + ".stderr.txt")
        with (output / (name + ".csv")).open("w") as stdout, diagnostic.open("w") as stderr:
            child = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE,
                                     stdout=stdout, stderr=stderr)
            try:
                if allocation:
                    deadline = time.monotonic() + 180
                    while "ann_profile_ready\n" not in diagnostic.read_text(errors="replace"):
                        if child.poll() is not None:
                            raise RuntimeError("benchmark exited before profiling handshake")
                        if time.monotonic() >= deadline:
                            raise TimeoutError("benchmark profiling handshake timed out")
                        time.sleep(0.1)
                    # Full event history includes freed temporary allocations.
                    # High-water report includes only allocations live at the peak.
                    calls = [
                        ("events", ["/usr/bin/malloc_history", str(child.pid), "-allEvents"]),
                        ("peak", ["/usr/bin/malloc_history", str(child.pid), "-allBySize", "-highWaterMark"]),
                    ]
                else:
                    calls = [("sample", ["/usr/bin/sample", str(child.pid), "5", "1",
                                         "-file", str(output / (name + ".sample.txt"))])]
                for suffix, invocation in calls:
                    record.setdefault("profiler_commands", []).append(invocation)
                    save()
                    with (output / (name + "." + suffix + ".stdout.txt")).open("w") as log, \
                            (output / (name + "." + suffix + ".stderr.txt")).open("w") as errors:
                        subprocess.run(invocation, cwd=root, env=normal_env,
                                       stdout=log, stderr=errors, check=True, timeout=180)
                child.stdin.close()
                record["returncode"] = child.wait(timeout=180)
                if record["returncode"] != 0:
                    raise RuntimeError("benchmark failed")
                record["status"] = "completed"
            except BaseException:
                record["status"] = "failed"
                raise
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
                save()

    save()
    # Long enough on the baseline M2 Ultra to sample actual computation.
    profile("cpu-train-epochs", ["--operation", "train_epochs", "--epochs", "80",
                                 "--dataset-size", "1024", "--samples", "3",
                                 "--warmups", "0"], False)
    for operation in ("infer_batch", "batch_vjp", "train_step"):
        profile("alloc-" + operation, ["--operation", operation, "--samples", "3",
                                       "--warmups", "0"], True)
    if (digest(exe) != identity["executable_sha256"]
            or capture(["git", "rev-parse", "HEAD"], root) != identity["checkout"]
            or capture(["git", "submodule", "status"], root) != identity["submodules"]
            or capture(["git", "status", "--porcelain", "--untracked-files=no"], root)):
        raise RuntimeError("checkout, dependencies or executable changed during profiling")
    identity["campaign_complete"] = True
    save()
    print(output)


if __name__ == "__main__":
    main()
