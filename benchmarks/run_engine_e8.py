#!/usr/bin/env python3
"""Local E8 matched native CPU scaling screen; no benchmark execution in CI."""

import argparse
import csv
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys

from run_engine_baseline import capture, digest
from run_engine_dispatch import inspect_build, parameter_count, verify
from run_engine_e7 import (SAMPLES, WARMUPS, loader_probe, one, sha,
                           verify_uninstrumented_samples)
from run_engine_phase_diagnostics import PHASES, parse_phase_samples
from run_packed_affine import energy, hardware, timestamp

REVERSE_MODES = ("forward", "sample-waves", "parameter-waves")
IDENTITY_KEYS = ("workload_sha256", "result_sha256", "dataset_sha256", "validation")
WAVE_FIELDS = ("setup_ns", "produce_join_ns", "reduce_join_ns",
               "waves", "samples", "batches")


def parse_reverse_waves(lines, case, mode, lanes, phase_samples):
    records = list(csv.reader(line for line in lines if line.startswith("reverse_wave_sample,")))
    if len(records) != len(phase_samples):
        raise RuntimeError("Missing or duplicate reverse wave samples")
    result = []
    for index, (row, phase) in enumerate(zip(records, phase_samples)):
        if len(row) != 9 or row[1] != case["operation"] or int(row[2]) != index:
            raise RuntimeError(f"Invalid reverse wave sample: {row}")
        values = dict(zip(WAVE_FIELDS, map(int, row[3:])))
        nested = sum(values[key] for key in WAVE_FIELDS[:3])
        if min(values.values()) < 0 or nested > phase["reverse_sweep_ns"]:
            raise RuntimeError(f"Inconsistent reverse wave phase totals: {row}")
        if mode in ("serial", "forward") or lanes == 1:
            if any(values.values()):
                raise RuntimeError(f"Unexpected wave work on serial reverse: {row}")
        elif values["batches"]:
            if (values["batches"] != case["training_calls"] or
                    values["samples"] != case["batch"] * values["batches"] or
                    not values["batches"] <= values["waves"] <= values["samples"] or
                    values["waves"] * lanes < values["samples"]):
                raise RuntimeError(f"Unexpected wave workload: {row}")
        elif any(values.values()):
            raise RuntimeError(f"Unexpected nonzero wave fields without admitted batches: {row}")
        result.append(dict(values, reverse_other_ns=phase["reverse_sweep_ns"] - nested))
    return result


def workload(profile):
    cases = []

    def add(shape, batch, operation, **extra):
        cases.append(dict(id=f"{shape}-b{batch}-{operation}", shape=shape,
                          batch=batch, operation=operation, activation="tanh",
                          training_calls=1, **extra))

    if profile == "dispatch":
        for shape, batch in (("pendulum", 1), ("cartpole", 64),
                             ("quadrotor", 64), ("multidimensional", 65),
                             ("multidimensional", 256), ("stress", 64)):
            add(shape, batch, "infer_batch")
        for shape, batch in (("cartpole", 16), ("multidimensional", 65),
                             ("multidimensional", 256), ("stress", 64)):
            add(shape, batch, "train_step")
        for shape, batch in (("cartpole", 64), ("multidimensional", 64),
                             ("multidimensional", 65), ("multidimensional", 256)):
            add(shape, batch, "train_epochs", epochs=5, dataset_size=1024, target_loss=0.0)
            cases[-1]["training_calls"] = 5 * ((1024 + batch - 1) // batch)
        return cases
    if profile == "screen":
        # Include serial-sized work, an odd fallback, eligible packed
        # shapes, larger batches and the largest existing stress model.
        for shape, batch in (("pendulum", 1), ("pendulum", 7),
                             ("cartpole", 16), ("cartpole", 64),
                             ("quadrotor", 64), ("multidimensional", 64),
                             ("multidimensional", 256), ("stress", 64)):
            for operation in ("infer_batch", "train_step"):
                add(shape, batch, operation)
    else:
        # The M3 screen identified large-batch scaling and stress-model
        # reverse costs as distinct questions; retain both in diagnostics.
        for shape, batch in (("quadrotor", 64), ("multidimensional", 64),
                             ("multidimensional", 256), ("stress", 64)):
            add(shape, batch, "train_step")
    for shape in ("cartpole", "multidimensional"):
        add(shape, 64, "train_epochs", epochs=5, dataset_size=1024, target_loss=0.0)
        cases[-1]["training_calls"] = 80
    return cases


def probe_workers(build, root, output):
    command = [build["executable"], "--concurrency", "0", "--seed", "42",
               "--shape", "pendulum", "--batch-size", "1",
               "--operation", "infer_batch", "--forward-path", "e5",
               "--managed-reverse", "forward", "--lane-limit", "1",
               "--block-rows", "1", "--samples", "3", "--warmups", "0",
               "--result-digest"]
    run = subprocess.run(command, cwd=root, text=True, capture_output=True)
    (output / "worker-probe.csv").write_text(run.stdout)
    (output / "worker-probe.stderr.txt").write_text(run.stderr)
    run.check_returncode()
    lines = run.stderr.splitlines()
    if one(lines, "configured_workers") != "0" or one(lines, "spawn_budget") != "0":
        raise RuntimeError("Zero-worker probe did not run with a serial budget")
    maximum = int(one(lines, "maximum_workers"))
    if maximum < 0:
        raise RuntimeError("Invalid maximum worker count")
    return maximum


def lane_budgets(requested, maximum):
    # The benchmark CLI accepts up to 4096 caller-inclusive lanes.
    supported = min(maximum + 1, 4096)
    result = set()
    for item in requested.split(","):
        value = supported if item == "max" else int(item)
        if value <= 0:
            raise ValueError("Lane budgets must be positive")
        if value <= supported:
            result.add(value)
    if not result:
        raise ValueError("No requested lane budget is supported")
    return sorted(result)


def modes_for(case, budgets, calibration=None):
    if calibration:
        modes = ("forward",) if case["operation"] == "infer_batch" else ("forward", "parameter-waves")
        return ([("serial", 1)] +
                [(f"calibrated-{calibration}", lanes) for lanes in budgets] +
                [(mode, lanes) for lanes in budgets if lanes in (4, 8) for mode in modes])
    modes = ("forward",) if case["operation"] == "infer_batch" else REVERSE_MODES
    return [("serial", 1)] + [(mode, lanes) for lanes in budgets for mode in modes]


def mode_key(mode, lanes):
    return mode if mode == "serial" else f"{mode}-l{lanes}"


def expected_dispatch(calibration, training, rows, parameters, lanes):
    # Independent verifier of the provisional E8f1 calibration contract.
    if calibration == "m3":
        selected = 4 if rows >= 64 and parameters >= 100000 and lanes >= 4 else 1
    elif training:
        selected = 8 if rows >= 256 and parameters >= 100000 and lanes >= 8 else 1
    elif rows >= 64 and parameters >= 100000 and lanes >= 8:
        selected = 8
    elif rows >= 64 and parameters >= 4000 and lanes >= 4:
        selected = 4
    else:
        selected = 1
    return selected, "parameter-waves" if training and selected > 1 else "serial"


def verify_dispatch_choices(lines, case, mode, lanes):
    records = list(csv.reader(line for line in lines if line.startswith("dispatch_choice,")))
    if not mode.startswith("calibrated-"):
        if records:
            raise RuntimeError("Unexpected calibration records in explicit control")
        return None
    calibration = mode.removeprefix("calibrated-")
    training = case["operation"] != "infer_batch"
    batch = case["batch"]
    roles = {"work": (batch, training)}
    if case["operation"] == "train_epochs":
        if case["dataset_size"] < batch:
            roles.pop("work")
        tail = case["dataset_size"] % batch
        if tail:
            roles["tail"] = (tail, True)
        roles["validation"] = (256, False)
    expected = {}
    parameters = parameter_count(case["shape"])
    for role, (rows, is_training) in roles.items():
        selected, reverse = expected_dispatch(calibration, is_training, rows, parameters, lanes)
        expected[role] = {"rows": rows, "lanes": selected, "reverse": reverse}
    actual = {}
    for row in records:
        if len(row) != 5 or row[1] in actual:
            raise RuntimeError(f"Invalid or duplicate dispatch choice: {row}")
        actual[row[1]] = {"rows": int(row[2]), "lanes": int(row[3]), "reverse": row[4]}
    if actual != expected:
        raise RuntimeError(f"Dispatch choice mismatch: {actual!r}, expected {expected!r}")
    return actual


def validate_run(csv_path, stderr_path, case, path, mode, lanes, maximum, grain, instrumented,
                 split_reverse=False):
    result = verify(csv_path, stderr_path, case, path, SAMPLES, WARMUPS, workers=lanes)
    lines = stderr_path.read_text(errors="replace").splitlines()
    if mode == "serial":
        if one(lines, "managed_reverse", required=False) is not None:
            raise RuntimeError("Unexpected managed execution in serial control")
    else:
        expected = {"managed_reverse": mode, "configured_workers": lanes - 1,
                    "maximum_workers": maximum, "lane_limit": lanes,
                    "block_rows": grain, "spawn_budget": lanes - 1}
        for key, value in expected.items():
            if one(lines, key) != str(value):
                raise RuntimeError(f"Managed identity mismatch: {key}")
    choices = verify_dispatch_choices(lines, case, mode, lanes)
    if choices is not None:
        result["dispatch_choices"] = choices
    if one(lines, "hidden_activation") != case["activation"]:
        raise RuntimeError("Hidden activation mismatch")
    operation, fingerprint = one(lines, "result_sha256").split(",")
    if operation != case["operation"]:
        raise RuntimeError("Result operation mismatch")
    result["workload_sha256"] = sha(one(lines, "workload_sha256"))
    result["result_sha256"] = sha(fingerprint)
    epoch = case["operation"] == "train_epochs"
    dataset = one(lines, "dataset_sha256", required=epoch)
    if epoch:
        result["dataset_sha256"] = sha(dataset)
        if (result["validation"]["completed_epochs"] != case["epochs"] or
                result["validation"]["steps"] != case["training_calls"]):
            raise RuntimeError("Fixed epoch workload incomplete")
    elif dataset is not None:
        raise RuntimeError("Unexpected dataset digest")
    if instrumented:
        if one(lines, "raw_sample", required=False) is not None:
            raise RuntimeError("Unexpected raw trials in phase campaign")
        result["phase_samples"] = parse_phase_samples(lines, case, result)
        result["phase_median_ns"] = {
            key: statistics.median(row[key] for row in result["phase_samples"])
            for key in (*PHASES, "residual_ns")
        }
        if split_reverse:
            result["reverse_wave_samples"] = parse_reverse_waves(
                lines, case, mode, lanes, result["phase_samples"])
            result["reverse_wave_median"] = {
                key: statistics.median(row[key] for row in result["reverse_wave_samples"])
                for key in (*WAVE_FIELDS, "reverse_other_ns")
            }
    else:
        verify_uninstrumented_samples(lines, case, result)
        for stage in ("before", "after"):
            for key in ("process_affinity", "main_thread_migrations"):
                value = one(lines, f"{key}_{stage}")
                result[f"{key}_{stage}"] = None if value == "unavailable" else value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", choices=("screen", "phases", "dispatch"), default="screen")
    parser.add_argument("--calibration", choices=("m3", "xeon"),
                        help="Explicit reference calibration for dispatch profile")
    parser.add_argument("--reverse-wave-diagnostics", action="store_true",
                        help="Split reverse wave intervals in the phases profile only")
    parser.add_argument("--forward-path", choices=("candidate", "e5"), default="candidate")
    parser.add_argument("--lanes", default="1,2,4,8,16,max",
                        help="Caller-inclusive budgets; unsupported values omitted")
    parser.add_argument("--block-rows", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--case", action="append", default=[],
                        help="Repeat to restrict the named workloads")
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument("--conditions", default="")
    args = parser.parse_args()
    cases = workload(args.profile)
    if args.list_cases:
        for case in cases:
            print(case["id"])
        return
    if args.output is None:
        parser.error("--output is required unless listing cases")
    if args.case:
        selected = set(args.case)
        if not selected <= {case["id"] for case in cases}:
            parser.error("Unknown case; use --list-cases")
        cases = [case for case in cases if case["id"] in selected]
    if sys.platform not in ("darwin", "linux"):
        parser.error("Use a local macOS or Linux Release build")
    if (args.profile == "dispatch") != (args.calibration is not None):
        parser.error("--calibration is required only for --profile dispatch")
    if args.calibration and (args.forward_path != "candidate" or args.block_rows != 1):
        parser.error("dispatch profile requires candidate forward path and grain 1")
    if args.reverse_wave_diagnostics and args.profile != "phases":
        parser.error("--reverse-wave-diagnostics requires --profile phases")
    if args.rounds < 1 or not 1 <= args.block_rows <= 4096:
        parser.error("Invalid rounds or block grain")
    root = Path(__file__).resolve().parents[1]
    build = inspect_build(args.build_dir, root)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    helper_names = ("run_engine_baseline.py", "run_engine_dispatch.py",
                    "run_engine_e7.py", "run_engine_phase_diagnostics.py",
                    "run_packed_affine.py", "inspect_engine_libraries.py")
    identity = {
        "campaign": ("E8f2-local-calibrated-dispatch" if args.calibration
                     else "E8e2-local-managed-scaling"), "profile": args.profile,
        "calibration": args.calibration,
        "instrumented": args.profile == "phases", "started_utc": timestamp(),
        "split_reverse_waves": args.reverse_wave_diagnostics,
        "build": build, "collector_sha256": digest(Path(__file__)),
        "helpers": {name: digest(Path(__file__).with_name(name)) for name in helper_names},
        "system": platform.system(), "release": platform.release(),
        "machine": platform.machine(), "hardware": hardware(root),
        "energy_before": energy(root), "conditions": args.conditions,
        "rounds": args.rounds, "samples": SAMPLES, "warmups": WARMUPS,
        "forward_path": args.forward_path, "requested_lanes": args.lanes,
        "block_rows": args.block_rows, "cases": cases, "runs": [],
        "paired": [], "campaign_complete": False,
        "baseline": "unchanged E7 serial production on same executable for candidate; "
                    "forced sample-major for e5",
        "worker_semantics": "caller-inclusive budget ceiling, not actual utilization",
        "memory_semantics": "fresh process peak RSS; not per-operation allocation",
        "order_semantics": "deterministic rotating/reversing order; not fully counterbalanced "
                           "unless enough rounds are collected",
    }

    def save():
        temporary = output / "manifest.json.tmp"
        temporary.write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")
        temporary.replace(output / "manifest.json")

    def run_one(round_index, case, mode, lanes, position):
        key = mode_key(mode, lanes)
        name = f"r{round_index}-{case['id']}-{key}"
        command = [build["executable"], "--concurrency", str(lanes - 1),
                   "--seed", "42", "--shape", case["shape"],
                   "--batch-size", str(case["batch"]), "--operation", case["operation"],
                   "--hidden-activation", case["activation"], "--forward-path", args.forward_path,
                   "--samples", str(SAMPLES), "--warmups", str(WARMUPS), "--result-digest",
                   "--phase-diagnostics" if identity["instrumented"] else "--raw-samples"]
        if args.reverse_wave_diagnostics:
            command.append("--reverse-wave-diagnostics")
        if mode != "serial":
            command += ["--managed-reverse", mode, "--lane-limit", str(lanes),
                        "--block-rows", str(args.block_rows)]
        if case["operation"] == "train_epochs":
            command += ["--epochs", str(case["epochs"]), "--dataset-size", str(case["dataset_size"])]
        record = {"name": name, "round": round_index, "case": case["id"], "mode": key,
                  "lanes": lanes, "order_index": position, "command": command,
                  "status": "started", "started_utc": timestamp()}
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        csv_path = output / (name + ".csv")
        stderr_path = output / (name + ".stderr.txt")
        try:
            with csv_path.open("w") as stdout, stderr_path.open("w") as stderr:
                run = subprocess.run(command, cwd=root, stdout=stdout, stderr=stderr)
            record["returncode"] = run.returncode
            run.check_returncode()
            result = validate_run(csv_path, stderr_path, case, args.forward_path,
                                  mode, lanes, identity["maximum_workers"], args.block_rows,
                                  identity["instrumented"], args.reverse_wave_diagnostics)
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
        identity["loader_before"] = loader_probe(build, output, "before")
        maximum = probe_workers(build, root, output)
        budgets = lane_budgets(args.lanes, maximum)
        identity["maximum_workers"] = maximum
        identity["lane_budgets"] = budgets
        identity["planned_runs"] = args.rounds * sum(len(modes_for(c, budgets, args.calibration)) for c in cases)
        save()
        print(f"Planned benchmark processes: {identity['planned_runs']}; lane budgets: {budgets}",
              flush=True)
        fingerprints = {}
        for round_index in range(1, args.rounds + 1):
            traversal = cases if round_index % 2 else list(reversed(cases))
            for case_index, case in enumerate(traversal):
                modes = modes_for(case, budgets, args.calibration)
                shift = (round_index - 1 + case_index) % len(modes)
                order = modes[shift:] + modes[:shift]
                if round_index % 2 == 0:
                    order.reverse()
                results = {mode_key(mode, lanes): run_one(round_index, case, mode, lanes, pos)
                           for pos, (mode, lanes) in enumerate(order)}
                baseline = results["serial"]
                signature = tuple(baseline.get(key) for key in IDENTITY_KEYS)
                if fingerprints.setdefault(case["id"], signature) != signature:
                    raise RuntimeError(f"Serial result changed between rounds: {case['id']}")
                work = (case["epochs"] * case["dataset_size"]
                        if case["operation"] == "train_epochs" else case["batch"])
                for mode, lanes in modes:
                    key = mode_key(mode, lanes)
                    result = results[key]
                    if tuple(result.get(k) for k in IDENTITY_KEYS) != signature:
                        raise RuntimeError(f"Numerical mismatch: {case['id']} {key}")
                    speedup = baseline["median_ns"] / result["median_ns"]
                    own_one_lane = results.get(mode_key(mode, 1))
                    scaling = (own_one_lane["median_ns"] / result["median_ns"]
                               if own_one_lane is not None else None)
                    identity["paired"].append({
                        "round": round_index, "case": case["id"], "mode": key,
                        "lane_ceiling": lanes, "median_ns": result["median_ns"],
                        "p95_ns": result["p95_ns"], "mad_ns": result["mad_ns"],
                        "speedup_vs_serial": speedup,
                        "same_mode_scaling_vs_one_lane": scaling,
                        "same_mode_scaling_per_budget_lane": (
                            scaling / lanes if scaling is not None else None),
                        "work_samples_per_second": work * 1e9 / result["median_ns"],
                        "peak_rss_bytes": result["peak_rss_bytes"],
                        "extra_gradient_bytes_upper_bound": (
                            8 * max((entry["lanes"] for entry in result["dispatch_choices"].values()
                                     if entry["reverse"] == "parameter-waves"), default=0)
                                * parameter_count(case["shape"])
                            if "dispatch_choices" in result else
                            8 * lanes * parameter_count(case["shape"])
                            if mode in REVERSE_MODES[1:] and lanes > 1 else 0),
                        "dispatch_choices": json.dumps(result.get("dispatch_choices"), sort_keys=True),
                        "result_sha256": result["result_sha256"],
                    })
                save()
        if len(identity["runs"]) != identity["planned_runs"] or len(identity["paired"]) != len(identity["runs"]):
            raise RuntimeError("Incomplete campaign")
        identity["loader_after"] = loader_probe(build, output, "after")
        if identity["loader_after"] != identity["loader_before"]:
            raise RuntimeError("Loaded library identity changed")
        if inspect_build(args.build_dir, root) != build:
            raise RuntimeError("Checkout/build identity changed")
        if (capture(["git", "rev-parse", "HEAD"], root) != build["checkout"] or
                digest(Path(__file__)) != identity["collector_sha256"] or
                any(digest(Path(__file__).with_name(name)) != value
                    for name, value in identity["helpers"].items())):
            raise RuntimeError("Collector or checkout changed")
        paired = identity["paired"]
        with (output / "paired.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)
        summary = []
        for case in cases:
            for mode, lanes in modes_for(case, budgets, args.calibration):
                key = mode_key(mode, lanes)
                rows = [r for r in paired if r["case"] == case["id"] and r["mode"] == key]
                summary.append({
                    "case": case["id"], "mode": key, "lane_ceiling": lanes,
                    "rounds": len(rows),
                    "median_trial_ns": statistics.median(r["median_ns"] for r in rows),
                    "median_paired_speedup": statistics.median(r["speedup_vs_serial"] for r in rows),
                    "min_paired_speedup": min(r["speedup_vs_serial"] for r in rows),
                    "max_paired_speedup": max(r["speedup_vs_serial"] for r in rows),
                    "median_work_samples_per_second": statistics.median(
                        r["work_samples_per_second"] for r in rows),
                    "median_peak_rss_bytes": statistics.median(
                        r["peak_rss_bytes"] for r in rows) if all(
                            r["peak_rss_bytes"] is not None for r in rows) else None,
                })
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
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
