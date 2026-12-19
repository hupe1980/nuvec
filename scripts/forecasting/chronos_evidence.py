"""Local forecast process records. Hashes check consistency, not authenticity."""

import hashlib
import json
import math
import platform
import re
import resource
import subprocess
import sys
import uuid
from pathlib import Path

CUDA = "wheel-cuda"
ROLES = {"official", "cpu", "metal", "wheel-cpu", "wheel-metal", CUDA}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, limit=1 << 20):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"invalid or missing {path.name}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"oversized {path.name}")
    return data


def parse(data):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    def number(x):
        if not math.isfinite(float(x)):
            raise ValueError("nonfinite JSON value")
        return float(x)

    obj = json.loads(
        data, object_pairs_hook=unique, parse_constant=number, parse_float=number
    )
    if type(obj) != dict:
        raise ValueError("expected JSON object")
    return obj


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def workload_id(workload):
    return digest(json.dumps(workload, sort_keys=True).encode())


def names(role):
    if role not in ROLES:
        raise ValueError("invalid role")
    if role == "official":
        return ["official-" + c + ".npy" for c in ("baseline", "group", "weather")]
    return [role + s + ".npy" for s in ("", ".group", ".weather")]


def identity(role, binary, versions):
    files = ["chronos2.py", "chronos_evidence.py"]
    if role.startswith("wheel-"):
        files += ["chronos_forecast.py", "chronos_patch.py"]
    else:
        if role != "official":
            files += ["../../crates/nuvec-nn/examples/chronos2.rs"]
    root = Path(__file__).parent
    source = digest("".join(file_digest(root / f) for f in files).encode())
    hardware = platform.machine()
    if sys.platform == "darwin":
        hardware = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    elif Path("/proc/cpuinfo").exists():
        hardware = next(
            (
                x.split(":", 1)[1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            hardware,
        )
    return {
        "role": role,
        "run_id": uuid.uuid4().hex,
        "platform": platform.platform(),
        "hardware": hardware,
        "binary_sha256": file_digest(binary),
        "source_sha256": source,
        "versions": versions,
        "boundary": "prepared" if role == "official" else "prepare-through-export",
    }


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def finish(out, record, iterations, elapsed_ns, peak_rss_bytes, setup_ns, workload):
    role = record["role"]
    record.update(
        iterations=iterations,
        elapsed_ns=elapsed_ns,
        peak_rss_bytes=peak_rss_bytes,
        setup_ns=setup_ns,
        workload_sha256=workload_id(workload),
        outputs={name: digest(read(out / name, 32768)) for name in names(role)},
    )
    if role == CUDA:
        record["stats_sha256"] = digest(read(out / "wheel-cuda.stats.json"))
    save(out / f"{role}.process.json", record)


def counters(out, record):
    raw = read(out / "wheel-cuda.stats.json")
    if digest(raw) != record["stats_sha256"]:
        raise ValueError("wheel-cuda.stats.json digest differs")
    data = parse(raw)
    n = record["iterations"]
    if (
        data["run_id"] != record["run_id"]
        or type(data["iterations"]) != int
        or data["iterations"] != n
    ):
        raise ValueError("CUDA stats identity or iterations differ")
    a, b = data["before"], data["after"]
    keys = {
        "active_bytes",
        "peak_bytes",
        "system_allocations",
        "kernel_launches",
        "cached_bytes",
    }
    for x in (a, b):
        if (
            set(x) != keys
            or any(type(v) != int or not 0 <= v < 2**64 for v in x.values())
            or x["active_bytes"] > x["peak_bytes"]
        ):
            raise ValueError("invalid CUDA counters")
    if any(
        b[k] < a[k] for k in ("peak_bytes", "system_allocations", "kernel_launches")
    ):
        raise ValueError("CUDA counters went backwards")
    launches = b["kernel_launches"] - a["kernel_launches"]
    return {
        "launches": launches,
        "launches_per_batch": launches / n,
        "allocations": b["system_allocations"] - a["system_allocations"],
        "peak_bytes": b["peak_bytes"],
    }


def records(out, labels, iterations, hashes):
    manifest = {}
    timing = {}
    ids = set()
    for role in ["official", *labels]:
        if role not in ROLES:
            raise ValueError("invalid role")
        raw = read(out / f"{role}.process.json")
        p = parse(raw)

        def require(ok, key, role=role):
            if not ok:
                raise ValueError(f"{role}: invalid {key}")

        require(p.get("role") == role, "role")
        rid = p.get("run_id")
        require(
            isinstance(rid, str)
            and re.fullmatch("[0-9a-f]{32}", rid)
            and rid not in ids,
            "run_id",
        )
        ids.add(rid)
        for key in (
            "binary_sha256",
            "source_sha256",
            "workload_sha256",
            *(["wheel_sha256"] if "wheel_sha256" in p else []),
        ):
            require(
                isinstance(p.get(key), str) and re.fullmatch("[0-9a-f]{64}", p[key]),
                key,
            )
        require(p["workload_sha256"] == workload_id(hashes["workload"]), "workload")
        if "control_sha256" in p:
            require(
                role == CUDA
                and p.get("boundary") == "diagnostic"
                and iterations == 1
                and re.fullmatch("[0-9a-f]{64}", p["control_sha256"]),
                "diagnostic boundary",
            )
        else:
            require(
                p.get("boundary")
                == ("prepared" if role == "official" else "prepare-through-export"),
                "boundary",
            )
        for key in ["hardware", "platform"] + (["driver"] if role == CUDA else []):
            require(isinstance(p.get(key), str) and p[key].strip(), key)
        versions = p.get("versions")
        require(
            isinstance(versions, dict)
            and versions
            and all(isinstance(v, str) and v for v in versions.values()),
            "versions",
        )
        for key in ("elapsed_ns", "peak_rss_bytes", "setup_ns", "iterations"):
            require(type(p.get(key)) == int and 0 < p[key] < 2**63, key)
        n = p["iterations"]
        require(n <= 1000 and (role == "official" or n == iterations), "iterations")
        require(
            p.get("outputs") == {k: hashes["raw_sha256"][k] for k in names(role)},
            "outputs",
        )
        manifest[role] = {"run_id": rid, "sha256": digest(raw)}
        if role == CUDA:
            manifest[role]["cuda"] = counters(out, p)
            if p["boundary"] == "diagnostic":
                manifest[role]["timeline_sha256"] = digest(
                    read(out / "timeline.json", 8 << 20)
                )
        ms = p["elapsed_ns"] / 1e6 / n
        timing[role] = {
            "ms_per_batch": ms,
            "series_per_second": 2000 / ms,
            "peak_rss_mb": p["peak_rss_bytes"] / 1e6,
        }
    return manifest, timing
