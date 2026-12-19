"""Collect signed candidate results or verify Linux CUDA FP32 evidence offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

from release_evidence import ROOT, commit, digest

NAMESPACE = "cuda-release@nuvec"
BUILD_NAMESPACE = "cuda-candidate@nuvec"
LIMIT = 1 << 20
TIMINGS = ("cold", "resident", "median", "p95", "readback")
FULL = [
    "differential",
    "hidden-device",
    "ordinal",
    "mixed-device",
    "invalid-extent",
    "completion",
    "allocation",
    "recovery",
    "restart",
    "two-callers",
    "memcheck",
    "initcheck",
    "racecheck",
    "synccheck",
]
DRIVER = [
    "cold-jit",
    "warm-jit",
    "readback",
    "second-graph",
    "hidden-device",
    "missing-tools",
]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def integer(value, minimum=0):
    require(type(value) is int and value >= minimum, "invalid count or limit")
    return value


def matrix(policy):
    require(policy["tier"] == "stable", "unknown CUDA tier")
    for key in ["max_seconds", "max_cents"]:
        integer(policy[key], 1)
    return proposed_cells(policy)


def proposed_cells(policy):
    for key in ["drivers", "toolkits"]:
        pair = policy[key]
        require(isinstance(pair, list) and len(pair) == 2, f"need two {key}")
        pattern = r"\d{3}\.\d{1,3}\.\d{1,3}" if key == "drivers" else r"13\.\d{1,2}"
        require(
            all(
                isinstance(v, str) and re.fullmatch(pattern, v, re.ASCII) for v in pair
            ),
            f"invalid {key}",
        )
        lo, hi = (tuple(map(int, v.split("."))) for v in pair)
        require(
            lo < hi and (lo[0] >= 580 if key == "drivers" else lo == (13, 2)),
            f"invalid {key} range",
        )
    plan = {}
    for toolkit in policy["toolkits"]:
        plan[f"{toolkit}/cpu/none/no-driver"] = ["driver-error", "cpu-recovery"]
        for gpu in ("A40", "L4"):
            for driver in policy["drivers"]:
                for role, cases in [("full", FULL), ("driver-only", DRIVER)]:
                    plan[f"{toolkit}/{gpu}/{driver}/{role}"] = cases
    return plan


def inventory(path):
    """Report scheduling gaps without generating or accepting release evidence."""
    limit = 64 * 1024
    with regular(path, limit).open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, "inventory exceeds 64 KiB")
    draft = parse(raw)
    require(
        set(draft) == {"drivers", "toolkits", "assignments"}, "invalid draft fields"
    )
    cells = proposed_cells(draft)
    assigned = draft["assignments"]
    require(isinstance(assigned, dict), "expected assignments object")
    for cell, alias in assigned.items():
        require(cell in cells, "unknown inventory cell")
        require(
            isinstance(alias, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", alias),
            "expected a short lab alias",
        )
    return {
        "purpose": "planning-only",
        "required": len(cells),
        "assigned": len(assigned),
        "missing": sorted(cells.keys() - assigned.keys()),
    }


def fingerprint(plan):
    return hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def parse(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate manifest key")
        return obj

    def invalid(_):
        raise ValueError("non-integer JSON number")

    require(len(raw) <= LIMIT, "manifest exceeds 1 MiB")
    try:
        record = json.loads(
            raw.decode("utf8"),
            object_pairs_hook=unique,
            parse_constant=invalid,
            parse_float=invalid,
        )
    except RecursionError as exc:
        raise ValueError("manifest too deeply nested") from exc
    require(isinstance(record, dict), "expected manifest object")
    return record


def regular(path, limit):
    require(
        not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= limit,
        "missing, empty or oversized evidence file",
    )
    return path


def signed_record(root, signer, filename, namespace):
    require(
        re.fullmatch(r"[a-zA-Z0-9._-]{1,64} ssh-ed25519 [A-Za-z0-9+/]{68}", signer),
        "expected pinned Ed25519 signer",
    )
    owner = signer.split()[0]
    with regular(root / filename, LIMIT).open("rb") as f:
        raw = f.read(LIMIT + 1)
    sig = regular(root / (filename + ".sig"), 8192)
    with tempfile.TemporaryDirectory() as tmp:
        allowed = Path(tmp) / "allowed"
        allowed.write_text(signer + "\n")
        result = subprocess.run(
            [
                "ssh-keygen",
                "-Y",
                "verify",
                "-f",
                allowed,
                "-I",
                owner,
                "-n",
                namespace,
                "-s",
                sig,
            ],
            input=raw,
            check=False,
            capture_output=True,
            timeout=10,
        )
        require(result.returncode == 0, "invalid CUDA release signature")
    record = parse(raw)
    require(record["owner"] == owner, "wrong reviewer")
    require(integer(record["schema"]) == 5, "unsupported schema")
    return record, hashlib.sha256(raw).hexdigest()


def artifact(root, sha, limit):
    require(
        isinstance(sha, str) and re.fullmatch("[0-9a-f]{64}", sha), "invalid SHA-256"
    )
    return regular(root / sha, limit)


def stage_binary(root, builds, toolkit, dest):
    require(toolkit in builds, "toolkit outside the signed matrix")
    sha = builds[toolkit]
    path = artifact(root, sha, 512 * LIMIT)
    # Copy once. Only publish the verified inode and never replace a prior run.
    with path.open("rb") as src, tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        size = 0
        while chunk := src.read(LIMIT):
            size += len(chunk)
            require(size <= 512 * LIMIT, "oversized binary")
            tmp.write(chunk)
        tmp.flush()
        tmp.seek(0)
        require(
            hashlib.file_digest(tmp, "sha256").hexdigest() == sha,
            "changed candidate binary",
        )
        os.fchmod(tmp.fileno(), 0o500)
        os.link(tmp.name, dest)


WORKERS = ("--stress", "hidden", "--kernels")
SANITIZERS = ("memcheck", "initcheck", "racecheck", "synccheck")
PHASES = ("sanitizer version", *WORKERS, "completion", *SANITIZERS)


def observed_gpu(raw, expected):
    require(len(raw) <= LIMIT, "oversized GPU identity section")
    markers = [line for line in raw.splitlines() if line.startswith(b"nuvec gpu ")]
    require(
        len(markers) == 1 and re.fullmatch(rb"nuvec gpu [0-9a-f]{64}", markers[0]),
        "missing or duplicate GPU identity",
    )
    actual = markers[0][10:].decode("ascii")
    require(expected is None or expected == actual, "mixed physical GPU identities")
    return actual


def driver_gpu(body):
    phases = (b"\n" + body).split(b"\nCUDA phase ", 4)[1:]
    require(len(phases) == 3, "missing or duplicate driver replay phase")
    gpu = None
    for phase, block in zip((b"cold", b"warm", b"hidden"), phases, strict=True):
        name, _, raw = block.partition(b"\n")
        require(name == phase, "wrong driver replay order")
        if phase == b"hidden":
            require(
                raw.strip() == b"CUDA probe NoDevice", "expected hidden GPU refusal"
            )
        else:
            gpu = observed_gpu(raw, gpu)
    return gpu


def check_phase(name, raw, version):
    require(len(raw) <= LIMIT, f"oversized {name} phase")
    if name == "completion":
        # A filtered libtest command can succeed without executing any tests.
        require(
            re.fullmatch(
                rb"running 1 test\nnuvec gpu [0-9a-f]{64}\nnuvec completion faults=8 recovery=ok\n[.]\n"
                rb"test result: ok[.] 1 passed; 0 failed; 0 ignored; 0 measured; "
                rb"[0-9]+ filtered out; finished in [0-9]+[.][0-9]+s",
                raw.strip(),
            ),
            "invalid completion test result",
        )
        return
    lines = raw.decode("utf8").splitlines()
    if name == "sanitizer version":
        releases = [v.strip() for v in lines if v.strip().startswith("Version ")]
        require(
            len(releases) == 1
            and re.fullmatch(
                rf"Version {re.escape(version)}(?: [(]build [0-9]+[)](?: [(]public-release[)])?)?",
                releases[0],
            ),
            "wrong sanitizer version",
        )
    elif name in WORKERS:
        require(lines.count(f"nuvec {name} complete") == 1, f"incomplete {name}")
        if name == "--stress":
            records = [line for line in lines if line.startswith("nuvec stress ")]
            require(records == ["nuvec stress 1000 0 0"], "invalid stress evidence")
            requests, live, launches = map(int, records[0].split()[2:])
            return {
                "requests": requests,
                "live_delta": live,
                "rejected_launches": launches,
            }
    else:
        require(
            name in SANITIZERS and lines.count("nuvec --kernels complete") == 1,
            f"missing {name} workload",
        )
        expected = (
            "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
            if name == "racecheck"
            else "========= ERROR SUMMARY: 0 errors"
        )
        reports = [
            line.strip() for line in lines if line.lstrip().startswith("=========")
        ]
        require(
            reports == ["========= COMPUTE-SANITIZER", expected],
            f"unclean or missing {name} summary",
        )


def check_safety(body, version, expected_gpu=None):
    sections = body.split(b"\n== ", len(PHASES) + 1)[1:]
    require(len(sections) == len(PHASES), "missing or duplicate safety phase")
    stress = {}
    for name, section in zip(PHASES, sections, strict=True):
        title, _, raw = section.partition(b"\n")
        require(title == name.encode(), f"expected {name} phase")
        result = check_phase(name, raw, version)
        if name not in ("sanitizer version", "hidden"):
            expected_gpu = observed_gpu(raw, expected_gpu)
        if name == "--stress":
            stress = result
    return stress


ENGINES = ("baseline", "candidate", "mlx")
ORDER = ENGINES + ENGINES[::-1]


def bench_label(engine, receipt):
    sha = {
        "baseline": receipt["baseline"],
        "candidate": receipt["binary"],
        "mlx": receipt["tools"]["mlx_digest"],
    }[engine]
    return f"bench {engine} {sha}".encode()


def measurements(body, receipt):
    # Recompute the signed summary from both process orders during offline review.
    blocks = body.partition(b"\n== ")[0].split(b"\nbench ", len(ORDER) + 1)[1:]
    require(len(blocks) == len(ORDER), "incomplete benchmark order")
    gpu = None
    samples = {name: [] for name in ENGINES}
    for engine, block in zip(ORDER, blocks, strict=True):
        label, _, data = block.partition(b"\n")
        require(
            b"bench " + label == bench_label(engine, receipt),
            "benchmark identity mismatch",
        )
        gpu = observed_gpu(data, gpu)
        sample = parse(data.rstrip().rpartition(b"\n")[2])
        require(
            set(sample) == {"inclusive", "resident", "readback", "peak_bytes"},
            "wrong benchmark fields",
        )
        integer(sample["peak_bytes"], 1)
        for key in ("inclusive", "resident", "readback"):
            seq = sample[key]
            require(
                isinstance(seq, list) and len(seq) == 36,
                "expected 36 benchmark samples",
            )
            for ns in seq:
                integer(ns, 1)
        require(
            all(
                r < t
                for r, t in zip(sample["readback"], sample["inclusive"], strict=True)
            ),
            "impossible readback",
        )
        samples[engine].append(sample)

    def median(values):
        n = len(values) // 2
        return (values[n - 1] + values[n] + 1) // 2

    timings = {k: [] for k in TIMINGS}
    peaks = []
    for pair in samples.values():

        def warm(key, pair=pair):
            return sorted(v for run in pair for v in run[key][6:])

        totals = warm("inclusive")
        timings["cold"].append(median([run["inclusive"][0] for run in pair]))
        timings["median"].append(median(totals))
        timings["p95"].append(totals[56])
        for key in ("resident", "readback"):
            timings[key].append(median(warm(key)))
        peaks.append(max(run["peak_bytes"] for run in pair))
    return {"timings": timings, "peak_bytes": peaks, "gpu_digest": gpu}


def capture(root, row):
    sha = row["log"]
    with artifact(root, sha, 16 * LIMIT).open("rb") as stream:
        raw = stream.read(16 * LIMIT + 1)
    require(
        len(raw) <= 16 * LIMIT and hashlib.sha256(raw).hexdigest() == sha,
        "changed capture",
    )
    parts = raw.split(b"\n", 2)
    require(
        len(parts) == 3 and len(parts[0]) <= 8192 and parts[2].strip(),
        "missing capture body or invalid header",
    )
    expected = {key: value for key, value in row.items() if key != "log"}
    require(
        fingerprint(parse(parts[1])) == fingerprint(expected),
        "capture summary mismatch",
    )
    header = parse(parts[0])
    if row["cell"].endswith("/driver-only"):
        require(row.get("gpu_digest") == driver_gpu(parts[2]), "GPU identity mismatch")
    if row["cell"].endswith("/full"):
        stress = check_safety(
            parts[2], header["tools"]["sanitizer"], row.get("gpu_digest")
        )
        if row["status"] == "pass":
            metrics = {**stress, **measurements(b"\n" + parts[2], header)}
            require(
                metrics["gpu_digest"] == row.get("gpu_digest"), "GPU identity mismatch"
            )
            require(
                all(
                    fingerprint(row[key]) == fingerprint(value)
                    for key, value in metrics.items()
                ),
                "benchmark summary mismatch",
            )
    return header


def check_metric(triple, metric, name):
    require(
        isinstance(triple, list) and len(triple) == 3,
        f"missing matched {metric} in {name}",
    )
    baseline, current, _peer = (integer(t, 1) for t in triple)
    require(current * 100 <= baseline * 103, f"{metric} regression in {name}")


def check_row(row, name, cases, binary):
    require(
        row["tests"] == cases and row["skipped"] == [],
        f"incomplete tests in {name}",
    )
    require(row["binary"] == binary, f"mixed artifact in {name}")
    require(
        row["status"] == "pass"
        and integer(row["errors"]) == integer(row["warnings"]) == 0,
        f"failed {name}",
    )
    if name.endswith("/full"):
        require(
            integer(row["requests"]) >= 1000
            and integer(row["live_delta"]) == integer(row["rejected_launches"]) == 0,
            "stress or refusal failed",
        )
        check_metric(row["peak_bytes"], "peak memory", name)
        timings = row["timings"]
        require(
            isinstance(timings, dict) and set(timings) == set(TIMINGS),
            f"wrong timing set in {name}",
        )
        for metric in TIMINGS:
            check_metric(timings[metric], metric, name)
        require(
            all(m <= p for m, p in zip(timings["median"], timings["p95"], strict=True)),
            f"p95 below median in {name}",
        )


def verify(root, signer, policy, source, lock, rollback, rust, *, stage=None):
    plan = matrix(policy)
    report, candidate = signed_record(root, signer, "candidate.json", BUILD_NAMESPACE)
    require(source != rollback, "rollback must precede candidate")
    expected = {
        "commit": source,
        "lock": lock,
        "rollback": rollback,
        "rust": rust,
        "platform": "linux-x86_64",
        "matrix": fingerprint(plan),
    }
    for key, value in expected.items():
        require(report[key] == value, f"wrong {key}")
    builds = report["builds"]
    require(
        isinstance(builds, dict) and set(builds) == set(policy["toolkits"]),
        "wrong build set",
    )
    tests = report["completion_tests"]
    require(
        isinstance(tests, dict) and tests.keys() == builds.keys(),
        "wrong completion test set",
    )
    for sha in tests.values():
        require(
            isinstance(sha, str)
            and re.fullmatch("[0-9a-f]{64}", sha)
            and sha not in builds.values(),
            "invalid completion test digest",
        )
    baselines = report["baselines"]
    require(
        isinstance(baselines, dict) and baselines.keys() == builds.keys(),
        "wrong baseline set",
    )
    for sha in baselines.values():
        require(
            isinstance(sha, str)
            and re.fullmatch("[0-9a-f]{64}", sha)
            and sha not in builds.values()
            and sha not in tests.values(),
            "invalid baseline digest",
        )
    tools = report["tools"]
    require(
        isinstance(tools, dict) and tools.keys() == builds.keys(),
        "missing toolkit identity",
    )
    for versions in tools.values():
        require(
            isinstance(versions, dict) and versions.get("mlx") == "0.33.0",
            "wrong MLX peer",
        )
        require(
            isinstance(versions.get("mlx_digest"), str)
            and re.fullmatch("[0-9a-f]{64}", versions["mlx_digest"]),
            "missing MLX digest",
        )
        for key in ("libclang", "ptx", "sanitizer"):
            value = versions.get(key)
            require(
                isinstance(value, str)
                and re.fullmatch(r"[0-9]+(?:[.][0-9]+){1,3}", value, re.ASCII),
                f"missing {key} version",
            )

    def receipt(toolkit):
        return {
            "candidate": candidate,
            "commit": source,
            "lock": lock,
            "rust": rust,
            "toolkit": toolkit,
            "tools": tools[toolkit],
            "binary": builds[toolkit],
            "completion_test": tests[toolkit],
            "baseline": baselines[toolkit],
            "rollback": rollback,
        }

    if stage is not None:
        toolkit, dest = stage
        stage_binary(root, builds, toolkit, Path(dest))
        return receipt(toolkit)
    final, _ = signed_record(root, signer, "manifest.json", NAMESPACE)
    require(final["candidate"] == candidate, "candidate digest mismatch")
    for sha in (*builds.values(), *tests.values(), *baselines.values()):
        require(
            digest(artifact(root, sha, 512 * LIMIT)) == sha, "changed evidence file"
        )
    runs = final["runs"]
    require(isinstance(runs, list) and len(runs) == 2, "need two rehearsals")
    ids = set()
    logs = set()
    for run in runs:
        rid = run["id"]
        require(
            isinstance(rid, str) and rid.strip() and rid not in ids,
            "missing or repeated rehearsal",
        )
        ids.add(rid)
        require(
            run["teardown"] is True and integer(run["cents"]) <= policy["max_cents"],
            "teardown or cost check failed",
        )
        rows = run["rows"]
        require(
            isinstance(rows, list) and len(rows) == len(plan), "incorrect cell count"
        )
        pending = plan.copy()
        elapsed = 0
        for row in rows:
            name = row["cell"]
            require(name in pending, "unexpected or repeated cell")
            toolkit = name.split("/")[0]
            check_row(row, name, pending.pop(name), builds[toolkit])
            elapsed += integer(row["seconds"], 1)
            require(elapsed <= policy["max_seconds"], "time budget exceeded")
            sha = row["log"]
            header = capture(root, row)
            require(
                header == {**receipt(toolkit), "cell": name, "run": rid},
                "capture identity mismatch",
            )
            require(sha not in logs, "reused capture")
            logs.add(sha)


def runner_env(path):
    cache = path.parent / "jit-cache"
    cache.mkdir(mode=0o700)
    env = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
        if k in os.environ
    }
    env["CUDA_CACHE_PATH"] = str(cache)
    return env


def execute(command, env, deadline, output):
    # Bound even unterminated lines and children that hold the pipe open.
    require(time.monotonic() < deadline, "deadline exceeded")
    with (
        subprocess.Popen(
            command,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        ) as proc,
        selectors.DefaultSelector() as selector,
    ):
        try:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while True:
                left = deadline - time.monotonic()
                require(left > 0 and selector.select(left), "deadline exceeded")
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                output.extend(chunk)
                require(len(output) <= 15 * LIMIT, "output limit exceeded")
            code = proc.wait(timeout=max(0, deadline - time.monotonic()))
            require(code == 0, f"runner exit {code}")
        except subprocess.TimeoutExpired:
            raise ValueError("deadline exceeded") from None
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def safety_checks(path, cell, version, env, deadline, output):
    def phase(command, name, environment=env):
        output.extend(f"\n== {name}\n".encode())
        offset = len(output)
        execute(command, environment, deadline, output)
        check_phase(name, output[offset:], version)

    tool = "compute-sanitizer"
    phase([tool, "--version"], "sanitizer version")
    for mode in WORKERS:
        child = {**env, "CUDA_VISIBLE_DEVICES": ""} if mode == "hidden" else env
        phase([path, mode, cell], mode, child)

    phase(
        [
            path.with_name("completion"),
            "--exact",
            "cuda::tests::projection_and_failed_completion",
            "--no-capture",
            "--format",
            "terse",
            "--test-threads=1",
        ],
        "completion",
        {**env, "NUVEC_REQUIRE_GPU": "1"},
    )

    for name in SANITIZERS:
        phase(
            [tool, "--tool", name, "--error-exitcode", "42", path, "--kernels", cell],
            name,
        )


def store_capture(root, header, row, body):
    data = (
        json.dumps(header, sort_keys=True).encode()
        + b"\n"
        + json.dumps(row, sort_keys=True).encode()
        + b"\n"
        + body
    )
    require(len(data) <= 16 * LIMIT, "oversized capture")
    sha = hashlib.sha256(data).hexdigest()
    with tempfile.NamedTemporaryFile(dir=root) as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            os.link(tmp.name, root / sha)
        except FileExistsError:
            require(digest(artifact(root, sha, 16 * LIMIT)) == sha, "changed capture")
    return sha


def benchmark(path, cell, receipt, env, deadline, output):
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", "scripts/cuda_peer.py"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    for i, engine in enumerate(ORDER):
        cache = path.parent / f"cache-{i}"
        cache.mkdir(mode=0o700)
        child = {
            **env,
            "CUDA_CACHE_PATH": str(cache),
            "MLX_ENABLE_TF32": "0",
            "NUVEC_CUDA_TF32": "0",
            "OPENBLAS_NUM_THREADS": "1",
        }
        if engine == "mlx":
            command = [
                sys.executable,
                "-I",
                ROOT / "scripts/cuda_peer.py",
                cell,
                receipt["tools"]["mlx_digest"],
            ]
        else:
            binary = path if engine == "candidate" else path.with_name("baseline")
            command = [binary, "--bench", cell]
        output.extend(b"\n" + bench_label(engine, receipt) + b"\n")
        execute(command, child, deadline, output)
    return measurements(output, receipt)


def collect(root, path, receipt, cell, rid, seconds, cases, *, safety=False):
    header = {**receipt, "cell": cell, "run": rid}
    require(len(json.dumps(header)) <= 8192, "oversized header")
    output = bytearray()
    start = time.monotonic()
    try:
        if cell.endswith("/full"):
            toolkit = receipt["toolkit"]
            stage_binary(
                root,
                {toolkit: receipt["completion_test"]},
                toolkit,
                path.with_name("completion"),
            )
        env = runner_env(path)

        def run_safety():
            safety_checks(
                path, cell, receipt["tools"]["sanitizer"], env, start + seconds, output
            )
            require(time.monotonic() <= start + seconds, "deadline exceeded")

        if safety:
            run_safety()
            check_safety(output, receipt["tools"]["sanitizer"])
            row = {"status": "diagnostic", "cell": cell, "binary": receipt["binary"]}
            row["log"] = store_capture(root, header, row, output)
            return row
        if cell.endswith("/full"):
            stage_binary(
                root,
                {toolkit: receipt["baseline"]},
                toolkit,
                path.with_name("baseline"),
            )
            metrics = benchmark(path, cell, receipt, env, start + seconds, output)
            run_safety()
            stress = check_safety(
                output, receipt["tools"]["sanitizer"], metrics["gpu_digest"]
            )
            body = output
            row = {
                "cell": cell,
                "status": "pass",
                "tests": cases,
                "skipped": [],
                "errors": 0,
                "warnings": 0,
                **stress,
                **metrics,
            }
        else:
            execute([path, "--cell", cell], env, start + seconds, output)
            body, _, line = output.rstrip(b"\r\n").rpartition(b"\n")
            require(body.strip(), "empty runner output")
            require(len(line) <= 8192, "oversized result row")
            row = parse(line)
            require(
                row.get("cell") == cell
                and not {"binary", "seconds", "log", "gpu_digest"}.intersection(row),
                "invalid runner identity",
            )
            if cell.endswith("/driver-only"):
                row["gpu_digest"] = driver_gpu(body)
        elapsed = time.monotonic() - start
        require(elapsed <= seconds, "deadline exceeded")
        row.update(binary=receipt["binary"], seconds=max(1, math.ceil(elapsed)))
        check_row(row, cell, cases, receipt["binary"])
        row["log"] = store_capture(root, header, row, body + b"\n")
        return row
    except (ValueError, TypeError, KeyError, OSError) as exc:
        failure = {"status": "fail", "reason": str(exc)[:512]}
        sha = store_capture(root, header, failure, output)
        raise ValueError(f"{failure['reason']}. Failure capture {sha}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bundle", type=Path, nargs="?", help="signed evidence directory"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--inventory",
        type=Path,
        metavar="DRAFT",
        help="list missing host assignments offline (exit 2 for gaps, no release evidence)",
    )
    mode.add_argument(
        "--plan", action="store_true", help="print stable matrix and digest as JSON"
    )
    mode.add_argument(
        "--tier", action="store_true", help="print the configured support tier"
    )
    mode.add_argument(
        "--stage",
        nargs=2,
        metavar=("TOOLKIT", "DEST"),
        help="stage the signed binary at a new path and print its JSON identity",
    )
    mode.add_argument(
        "--collect",
        nargs=3,
        metavar=("CELL", "RUN", "SECONDS"),
        help="stage and run one signed cell with a deadline, then print its row",
    )
    mode.add_argument(
        "--safety",
        nargs=3,
        metavar=("CELL", "RUN", "SECONDS"),
        help="run signed full-host safety diagnostics without issuing a release row",
    )
    args = parser.parse_args()
    if args.inventory is not None:
        require(args.bundle is None, "choose --inventory or a bundle")
        report = inventory(args.inventory)
        print(json.dumps(report, indent=2))
        if report["missing"]:
            raise SystemExit(2)
        return
    policy = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["metadata"][
        "cuda"
    ]
    if args.tier:
        require(
            args.bundle is None and policy["tier"] in ("experimental", "stable"),
            "invalid CUDA tier",
        )
        print(policy["tier"])
        return
    if policy["tier"] == "experimental":
        require(
            not args.bundle
            and not args.plan
            and not args.stage
            and not args.collect
            and not args.safety,
            "no approved support matrix for experimental CUDA",
        )
        print("experimental")
        return
    plan = matrix(policy)
    if args.plan:
        require(args.bundle is None, "choose --plan or a bundle")
        print(json.dumps({"cells": plan, "matrix": fingerprint(plan)}, indent=2))
        return
    require(args.bundle is not None, "stable CUDA requires signed evidence")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=ROOT, check=True)
    source = commit("HEAD")
    rollback = commit(policy["rollback"])
    require(
        policy["rollback"] == rollback and rollback != source,
        "expected full rollback commit",
    )
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", rollback, source], cwd=ROOT, check=True
    )
    rust = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"][
        "channel"
    ]
    inputs = (
        args.bundle,
        os.environ.get("CUDA_RELEASE_SIGNER", ""),
        policy,
        source,
        digest(ROOT / "Cargo.lock"),
        rollback,
        rust,
    )
    if args.collect or args.safety:
        cell, rid, limit = args.collect or args.safety
        require(
            not args.safety or cell.endswith("/full"), "safety requires a full cell"
        )
        require(cell in plan and rid.strip(), "unknown cell or empty run")
        seconds = integer(int(limit), 1)
        require(seconds <= policy["max_seconds"], "deadline exceeds rehearsal budget")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runner"
            receipt = verify(*inputs, stage=(cell.split("/")[0], path))
            print(
                json.dumps(
                    collect(
                        args.bundle,
                        path,
                        receipt,
                        cell,
                        rid,
                        seconds,
                        plan[cell],
                        safety=bool(args.safety),
                    ),
                    sort_keys=True,
                )
            )
        return
    staged = verify(*inputs, stage=args.stage)
    if staged is not None:
        print(json.dumps(staged, sort_keys=True))
    else:
        print("verified two signed CUDA rehearsals")


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        subprocess.SubprocessError,
    ) as error:
        raise SystemExit(f"CUDA release blocked: {error}") from None
