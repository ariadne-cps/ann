#!/usr/bin/env python3
"""Collect instrumented E5/candidate training phases locally on Xeon W-2155."""

import argparse
import csv
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess

from run_engine_baseline import capture, digest
from run_engine_dispatch import inspect_build, verify
from run_packed_affine import energy, hardware, timestamp

MODES = ("e5", "candidate")
ROUNDS = 6
SAMPLES = 7
WARMUPS = 2
PHASES = ("traced_forward_packing_ns", "loss_cotangent_ns", "reverse_sweep_ns",
          "optimizer_update_commit_ns", "validation_ns")
CASES = (
    {"id": "multidimensional-b64-train_step", "shape": "multidimensional",
     "batch": 64, "operation": "train_step", "training_calls": 1},
    {"id": "cartpole-b64-epochs", "shape": "cartpole", "batch": 64,
     "operation": "train_epochs", "epochs": 5, "dataset_size": 1024,
     "target_loss": 0.0, "training_calls": 80},
)


def parse_phase_samples(lines, case, summary):
    rows = list(csv.reader(line for line in lines if line.startswith("phase_sample,")))
    if len(rows) != SAMPLES:
        raise RuntimeError(f"Expected {SAMPLES} measured phase rows, got {len(rows)}")
    result = []
    for index, row in enumerate(rows):
        if len(row) != 10 or row[1] != case["operation"] or int(row[2]) != index:
            raise RuntimeError(f"Unexpected phase sample identity: {row}")
        total = float(row[3])
        phases = dict(zip(PHASES, (int(value) for value in row[4:9])))
        calls = int(row[9])
        if (not math.isfinite(total) or total <= 0 or calls != case["training_calls"]
                or any(value < 0 for value in phases.values())
                or (case["operation"] == "train_step" and phases["validation_ns"] != 0)):
            raise RuntimeError(f"Invalid phase sample: {row}")
        residual = total - sum(phases.values())
        # Both outer and inner timers use steady_clock. Allow only floating
        # conversion roundoff, not overlapping or inconsistent phase totals.
        if residual < -max(1e-6, total * 1e-12):
            raise RuntimeError(f"Phase sum exceeds measured trial time: {row}")
        result.append({"index": index, "total_ns": total, **phases,
                       "residual_ns": residual, "training_calls": calls})
    totals = sorted(sample["total_ns"] for sample in result)
    median = statistics.median(totals)
    expected = {
        "median_ns": median, "min_ns": totals[0], "max_ns": totals[-1],
        "mad_ns": statistics.median(abs(value - median) for value in totals),
        "p95_ns": totals[math.ceil(0.95 * len(totals)) - 1],
    }
    for key, value in expected.items():
        if not math.isclose(value, summary[key], rel_tol=1e-12, abs_tol=1e-6):
            raise RuntimeError(f"Raw samples do not reproduce {key}: {value} vs {summary[key]}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", default="")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        parser.error("Use Linux x86-64 on the Xeon W-2155")
    host = hardware(root)
    if "xeon(r) w-2155" not in json.dumps(host).lower():
        parser.error("This campaign requires an Intel Xeon W-2155")
    build = inspect_build(args.build_dir, root)
    exe = Path(build["executable"])
    output = args.output.resolve()
    identity = {
        "campaign": "E6d4-Xeon-training-phase-diagnostics",
        "instrumented": True, "started_utc": timestamp(), "build": build,
        "collector_sha256": digest(Path(__file__)),
        "shared_collector_sha256": digest(Path(__file__).with_name("run_engine_dispatch.py")),
        "system": platform.system(), "release": platform.release(),
        "machine": platform.machine(), "hardware": host,
        "energy_before": energy(root), "conditions": args.conditions,
        "rounds": ROUNDS, "samples": SAMPLES, "warmups": WARMUPS,
        "modes": MODES, "cases": CASES, "runs": [], "paired": [],
        "campaign_complete": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        temporary = manifest.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")
        temporary.replace(manifest)

    def run_one(round_index, case, mode, position):
        name = f"r{round_index}-{case['id']}-{mode}"
        command = [
            str(exe), "--concurrency", "0", "--seed", "42",
            "--shape", case["shape"], "--batch-size", str(case["batch"]),
            "--operation", case["operation"], "--forward-path", mode,
            "--samples", str(SAMPLES), "--warmups", str(WARMUPS),
            "--phase-diagnostics",
        ]
        if case["operation"] == "train_epochs":
            command += ["--epochs", str(case["epochs"]), "--dataset-size", str(case["dataset_size"])]
        record = {"name": name, "round": round_index, "case": case["id"],
                  "mode": mode, "order_index": position, "command": command,
                  "status": "started", "started_utc": timestamp()}
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        csv_path = output / (name + ".csv")
        stderr_path = output / (name + ".stderr.txt")
        try:
            with csv_path.open("w") as stdout, stderr_path.open("w") as stderr:
                completed = subprocess.run(command, cwd=root, stdout=stdout, stderr=stderr)
            record["returncode"] = completed.returncode
            completed.check_returncode()
            result = verify(csv_path, stderr_path, case, mode, SAMPLES, WARMUPS)
            lines = stderr_path.read_text(errors="replace").splitlines()
            result["phase_samples"] = parse_phase_samples(lines, case, result)
            if case["operation"] == "train_epochs":
                validation = result["validation"]
                if (validation["completed_epochs"] != case["epochs"]
                        or validation["steps"] != case["training_calls"]):
                    raise RuntimeError("Fixed epoch workload was not completed")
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
        # Cross case and mode order rather than coupling them: each case
        # occupies each case position three times, each mode each launch
        # position three times. No concurrency and no discarded trials.
        for round_index in range(1, ROUNDS + 1):
            order = MODES if round_index in (1, 4, 5) else tuple(reversed(MODES))
            traversal = CASES if round_index % 2 else tuple(reversed(CASES))
            for case in traversal:
                results = {mode: run_one(round_index, case, mode, position)
                           for position, mode in enumerate(order)}
                baseline, candidate = results["e5"], results["candidate"]
                if baseline["validation"] != candidate["validation"]:
                    raise RuntimeError(f"E5/candidate validation mismatch: {case['id']}")
                identity["paired"].append({
                    "round": round_index, "case": case["id"],
                    "instrumented_elapsed_ratio_e5_over_candidate":
                        baseline["median_ns"] / candidate["median_ns"],
                    "median_ns": {mode: result["median_ns"] for mode, result in results.items()},
                    "phase_median_ns": {
                        mode: {key: statistics.median(s[key] for s in result["phase_samples"])
                               for key in (*PHASES, "residual_ns")}
                        for mode, result in results.items()
                    },
                })
                save()
        for case in CASES:
            for mode in MODES:
                positions = [record["order_index"] for record in identity["runs"]
                             if record["case"] == case["id"] and record["mode"] == mode]
                if sorted(positions) != [0, 0, 0, 1, 1, 1]:
                    raise RuntimeError("Unbalanced process order")
        if (len(identity["runs"]) != 24 or len(identity["paired"]) != 12
                or digest(exe) != build["executable_sha256"]
                or capture(["git", "rev-parse", "HEAD"], root) != build["checkout"]
                or capture(["git", "submodule", "status"], root) != build["submodules"]
                or capture(["git", "status", "--porcelain", "--untracked-files=no"], root)):
            raise RuntimeError("Incomplete campaign or changed checkout/build identity")
        identity["campaign_complete"] = True
    finally:
        identity["energy_after"] = energy(root)
        identity["ended_utc"] = timestamp()
        save()
    print(output)


if __name__ == "__main__":
    main()
