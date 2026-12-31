#!/usr/bin/env python3
"""Final uninstrumented E6d Xeon comparison with two affinity strata."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess

from run_engine_baseline import capture, digest
from run_engine_dispatch import inspect_build, verify
from run_engine_phase_diagnostics import CASES, MODES, ROUNDS, SAMPLES, WARMUPS
from run_packed_affine import energy, hardware, timestamp

STRATA = ("unpinned", "pinned")
CPU_ROOT = Path("/sys/devices/system/cpu")


def read_optional(path):
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def parse_cpu_list(raw):
    result = set()
    for part in raw.split(","):
        bounds = part.split("-")
        if len(bounds) == 1:
            result.add(int(bounds[0]))
        elif len(bounds) == 2:
            first, last = map(int, bounds)
            if first > last:
                raise ValueError(f"Invalid CPU range: {part}")
            result.update(range(first, last + 1))
        else:
            raise ValueError(f"Invalid CPU list: {raw}")
    return sorted(result)


def topology(cpu):
    base = CPU_ROOT / f"cpu{cpu}" / "topology"
    return {key: read_optional(base / key) for key in
            ("physical_package_id", "core_id", "thread_siblings_list")}


def frequency_snapshot(cpus):
    return {
        str(cpu): {key: read_optional(CPU_ROOT / f"cpu{cpu}" / "cpufreq" / key)
                   for key in ("scaling_cur_freq", "cpuinfo_cur_freq", "scaling_governor")}
        for cpu in cpus
    }


def one_field(lines, key):
    values = [line.split(",", 1)[1] for line in lines if line.startswith(key + ",")]
    if len(values) != 1:
        raise RuntimeError(f"Missing or duplicated process field: {key}")
    return None if values[0] == "unavailable" else values[0]


def verify_raw(lines, case, summary, expected_affinity):
    if any(line.startswith("phase_sample,") for line in lines):
        raise RuntimeError("Instrumented samples in uninstrumented campaign")
    rows = list(csv.reader(line for line in lines if line.startswith("raw_sample,")))
    if len(rows) != SAMPLES:
        raise RuntimeError(f"Expected {SAMPLES} raw trials, found {len(rows)}")
    values = []
    for index, row in enumerate(rows):
        if len(row) != 4 or row[1] != case["operation"] or int(row[2]) != index:
            raise RuntimeError(f"Invalid raw trial identity: {row}")
        value = float(row[3])
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"Invalid raw duration: {row}")
        values.append(value)
    ordered = sorted(values)
    med = statistics.median(values)
    expected = {
        "median_ns": med, "min_ns": ordered[0], "max_ns": ordered[-1],
        "mad_ns": statistics.median(abs(value - med) for value in values),
        "p95_ns": ordered[math.ceil(0.95 * len(values)) - 1],
    }
    for key, value in expected.items():
        if not math.isclose(value, summary[key], rel_tol=1e-12, abs_tol=1e-6):
            raise RuntimeError(f"Raw samples do not reproduce {key}")
    process = {}
    for stage in ("before", "after"):
        raw = one_field(lines, f"process_affinity_{stage}")
        if raw is None or parse_cpu_list(raw) != expected_affinity:
            raise RuntimeError(f"Unexpected effective affinity {stage}: {raw}")
        process[f"affinity_{stage}"] = parse_cpu_list(raw)
        raw_migrations = one_field(lines, f"main_thread_migrations_{stage}")
        count = None if raw_migrations is None else int(raw_migrations)
        if count is not None and count < 0:
            raise RuntimeError("Negative migration counter")
        process[f"main_thread_migrations_{stage}"] = count
    start, end = (process[f"main_thread_migrations_{stage}"] for stage in ("before", "after"))
    if start is not None and end is not None and end < start:
        raise RuntimeError("Nonmonotonic migration counter")
    process["main_thread_migrations_delta"] = None if start is None or end is None else end - start
    return values, process


def usage_delta(before, after):
    # The collector launches just one child during this interval.
    # Includes startup, warmups, preparation, verification and teardown,
    # not just the timed operations. ru_maxrss is not additive.
    return {
        key: getattr(after, field) - getattr(before, field)
        for key, field in (
            ("user_cpu_seconds", "ru_utime"), ("system_cpu_seconds", "ru_stime"),
            ("voluntary_context_switches", "ru_nvcsw"),
            ("involuntary_context_switches", "ru_nivcsw"),
            ("minor_page_faults", "ru_minflt"), ("major_page_faults", "ru_majflt"),
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-release"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, help="Pinned logical CPU; default lowest allowed CPU with topology")
    parser.add_argument("--conditions", default="")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        parser.error("Use Linux x86-64 on Xeon W-2155")
    host = hardware(root)
    if "xeon(r) w-2155" not in json.dumps(host).lower():
        parser.error("This campaign requires Intel Xeon W-2155")
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        parser.error("The unpinned stratum requires at least two inherited allowed CPUs")
    topologies = {str(cpu): topology(cpu) for cpu in allowed}
    eligible = [cpu for cpu in allowed if all(topologies[str(cpu)].values())]
    cpu = args.cpu if args.cpu is not None else (eligible[0] if eligible else None)
    if cpu not in eligible:
        parser.error("Pinned CPU must be allowed and have readable SMT/core topology")
    build = inspect_build(args.build_dir, root)
    exe = Path(build["executable"])
    output = args.output.resolve()
    identity = {
        "campaign": "E6d5-Xeon-final-uninstrumented",
        "instrumented": False, "started_utc": timestamp(), "build": build,
        "collector_sha256": digest(Path(__file__)),
        "helper_sha256": {
            name: digest(Path(__file__).with_name(name))
            for name in ("run_engine_dispatch.py", "run_engine_phase_diagnostics.py",
                         "run_engine_baseline.py", "run_packed_affine.py")
        },
        "system": platform.system(), "release": platform.release(),
        "machine": platform.machine(), "hardware": host,
        "energy_before": energy(root), "conditions": args.conditions,
        "inherited_allowed_cpus": allowed, "pinned_cpu": cpu,
        "allowed_cpu_topologies": topologies,
        "pinned_smt_siblings": parse_cpu_list(topologies[str(cpu)]["thread_siblings_list"]),
        "smt_sibling_isolation_enforced": False,
        "frequency_units": "kHz for *_freq; endpoint snapshots, not trial traces",
        "rounds": ROUNDS, "samples": SAMPLES, "warmups": WARMUPS,
        "modes": MODES, "strata": STRATA, "cases": CASES,
        "runs": [], "paired": [], "campaign_complete": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "manifest.json"

    def save():
        temporary = manifest.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(identity, indent=2, allow_nan=False) + "\n")
        temporary.replace(manifest)

    def run_one(round_index, stratum, case, mode, stratum_position, case_position, position):
        name = f"r{round_index}-{stratum}-{case['id']}-{mode}"
        command = [
            str(exe), "--concurrency", "0", "--seed", "42",
            "--shape", case["shape"], "--batch-size", str(case["batch"]),
            "--operation", case["operation"], "--forward-path", mode,
            "--samples", str(SAMPLES), "--warmups", str(WARMUPS), "--raw-samples",
        ]
        if case["operation"] == "train_epochs":
            command += ["--epochs", str(case["epochs"]), "--dataset-size", str(case["dataset_size"])]
        mask = [cpu] if stratum == "pinned" else allowed
        record = {"name": name, "round": round_index, "stratum": stratum,
                  "stratum_order_index": stratum_position, "case": case["id"],
                  "case_order_index": case_position, "mode": mode,
                  "order_index": position, "command": command, "expected_affinity": mask,
                  "status": "started", "started_utc": timestamp()}
        identity["runs"].append(record)
        save()
        print(name, flush=True)
        csv_path = output / (name + ".csv")
        stderr_path = output / (name + ".stderr.txt")
        try:
            if sorted(os.sched_getaffinity(0)) != allowed:
                raise RuntimeError("Collector inherited affinity changed")
            record["frequency_before"] = frequency_snapshot(mask)
            with csv_path.open("w") as stdout, stderr_path.open("w") as stderr:
                before = resource.getrusage(resource.RUSAGE_CHILDREN)
                # The single-threaded collector sets only the child mask,
                # before exec. The parent and system settings are unchanged.
                completed = subprocess.run(
                    command, cwd=root, stdout=stdout, stderr=stderr,
                    preexec_fn=(lambda: os.sched_setaffinity(0, {cpu}))
                    if stratum == "pinned" else None)
                after = resource.getrusage(resource.RUSAGE_CHILDREN)
            record["child_usage"] = usage_delta(before, after)
            record["frequency_after"] = frequency_snapshot(mask)
            record["returncode"] = completed.returncode
            completed.check_returncode()
            result = verify(csv_path, stderr_path, case, mode, SAMPLES, WARMUPS)
            lines = stderr_path.read_text(errors="replace").splitlines()
            result["raw_samples_ns"], result["process_environment"] = verify_raw(
                lines, case, result, mask)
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
        for round_index in range(1, ROUNDS + 1):
            strata = STRATA if round_index % 2 else tuple(reversed(STRATA))
            for stratum_position, stratum in enumerate(strata):
                forward_cases = round_index in (1, 4, 5)
                if stratum == "pinned":
                    forward_cases = not forward_cases
                traversal = CASES if forward_cases else tuple(reversed(CASES))
                for case_position, case in enumerate(traversal):
                    forward_modes = round_index in (1, 2, 6)
                    if (stratum == "pinned") != (case["id"] == CASES[1]["id"]):
                        forward_modes = not forward_modes
                    order = MODES if forward_modes else tuple(reversed(MODES))
                    results = {
                        mode: run_one(round_index, stratum, case, mode,
                                      stratum_position, case_position, position)
                        for position, mode in enumerate(order)
                    }
                    baseline, candidate = results["e5"], results["candidate"]
                    if baseline["validation"] != candidate["validation"]:
                        raise RuntimeError(f"E5/candidate validation mismatch: {case['id']}")
                    identity["paired"].append({
                        "round": round_index, "stratum": stratum, "case": case["id"],
                        "speedup_e5_over_candidate": baseline["median_ns"] / candidate["median_ns"],
                        "median_ns": {mode: result["median_ns"] for mode, result in results.items()},
                        "peak_rss_bytes": {mode: result["peak_rss_bytes"] for mode, result in results.items()},
                        "validation": baseline["validation"],
                    })
                    save()
        for stratum in STRATA:
            for case in CASES:
                for mode in MODES:
                    records = [r for r in identity["runs"] if r["stratum"] == stratum
                               and r["case"] == case["id"] and r["mode"] == mode]
                    for key in ("order_index", "stratum_order_index", "case_order_index"):
                        if sorted(r[key] for r in records) != [0, 0, 0, 1, 1, 1]:
                            raise RuntimeError(f"Unbalanced {key}")
        if (len(identity["runs"]) != 48 or len(identity["paired"]) != 24
                or digest(exe) != build["executable_sha256"]
                or capture(["git", "rev-parse", "HEAD"], root) != build["checkout"]
                or capture(["git", "submodule", "status"], root) != build["submodules"]
                or capture(["git", "status", "--porcelain", "--untracked-files=no"], root)
                or sorted(os.sched_getaffinity(0)) != allowed):
            raise RuntimeError("Incomplete campaign or changed checkout/build/affinity")
        identity["campaign_complete"] = True
    finally:
        identity["energy_after"] = energy(root)
        identity["ended_utc"] = timestamp()
        save()
    print(output)


if __name__ == "__main__":
    main()
