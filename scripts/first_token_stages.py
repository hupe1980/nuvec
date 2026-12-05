"""Attribute the archived 30B first-token observation with isolated, source-checked probes."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "scripts/fixtures/qualification/first_token"
ARCHIVE = ROOT / "site/static/experiments/working-warm-load-order-m4-pro.json"
STAGES = ("setup", "prefix_graph", "prefix_eval", "prefix_clear", "last_graph", "last_submit", "readback", "finish")
ENGINES = ("baseline", "candidate")
ORDERS = (ENGINES, ENGINES[::-1]) * 3
PROBE = "first_token_stages"
TAG = "v0.16.0"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def native_digest(tree):
    files = [tree / name for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml")]
    files.extend((tree / "crates").rglob("*"))
    aggregate = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(tree).as_posix()):
        relative = path.relative_to(tree)
        if (not path.is_file() or path.suffix == ".md" or {"tests", "benches"} & set(relative.parts)
                or ("examples" in relative.parts and path.name != "bench.rs")):
            continue
        aggregate.update(os.fsencode(relative) + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return aggregate.hexdigest()


def build(destination, candidate):
    destination.mkdir(parents=True, exist_ok=True)
    tag = subprocess.check_output(["git", "rev-parse", TAG + "^{commit}"], cwd=ROOT, text=True).strip()
    for engine in ENGINES:
        tree = destination / engine
        tree.mkdir()  # Never rewrite an existing source tree.
        if engine == "baseline" or candidate is None:
            with tempfile.TemporaryFile() as tar:
                subprocess.run(["git", "archive", tag, "crates", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml"],
                               cwd=ROOT, stdout=tar, check=True)
                tar.seek(0)
                subprocess.run(["tar", "-xf", "-", "-C", tree], stdin=tar, check=True)
            if engine == "candidate":
                patch = gzip.decompress((FIXTURES / "candidate-v016.patch.gz").read_bytes())
                subprocess.run(["patch", "-s", "-p1"], cwd=tree, input=patch, check=True)
        else:
            shutil.copytree(candidate / "crates", tree / "crates")
            for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
                shutil.copyfile(candidate / name, tree / name)
        native = native_digest(tree)
        require(native == NATIVE[engine], f"{engine} source differs from the original measured runtime")
        lib = tree / "crates/nuvec-lm"
        source = lib / "src/generate.rs"
        code = source.read_text()
        # Insert a clock read after each existing operation, with zero new synchronization.
        anchors = (
            ("let (rest, last) = prompt.split_at(prompt.len() - 1);", "setup"),
            ("let _ = model.forward(&chunk, cache).check()?;", "prefix_graph"),
            ("eval(&cache.iter().flat_map(KvCache::state).collect::<Vec<_>>())?;", "prefix_eval"),
            ("nuvec::memory::clear_cache();\n        start += n;", "prefix_clear"),
            ("let first = g.step(&Array::from_slice(last, [1]))?;", "last_graph"),
            ("async_eval(std::slice::from_ref(&first))?;", "last_submit"),
            ("let (emit, reason) = judge(&self.options, eos, &mut self.stops, token, self.produced);", "readback"),
        )
        for anchor, name in anchors:
            require(code.count(anchor) == 1, f"{engine}: missing/ambiguous stage {name}")
            code = code.replace(anchor, f'{anchor}\n        crate::stage_mark("{name}");')
        source.write_text(code)
        shutil.copyfile(FIXTURES / "marks.rs", lib / "src/stage_marks.rs")
        with (lib / "src/lib.rs").open("a") as out:
            out.write("\nmod stage_marks;\npub use stage_marks::{stage_mark, stage_report};\n")
        shutil.copyfile(FIXTURES / "probe.rs", lib / f"examples/{PROBE}.rs")
        subprocess.run(["cargo", "build", "--release", "--locked", "-p", "nuvec-lm", "--example", PROBE],
                       cwd=tree, env={**os.environ, "CARGO_TARGET_DIR": str(tree / "target")}, check=True)
        identity = {"native_sha256": native, "binary_sha256": sha(binary(tree)), "base_commit": tag}
        (tree / "identity.json").write_text(json.dumps(identity))


def binary(tree):
    return tree / f"target/release/examples/{PROBE}"


def workload():
    archive = json.loads(ARCHIVE.read_bytes())
    row, = (m for m in archive["models"] if m["model"] == "mlx-community/Qwen3-30B-A3B-4bit")
    return {k: row[k] for k in ("model", "snapshot", "first_token_prompt_ids")}


def sample(executable, model, ids):
    child = subprocess.run([executable, model, ",".join(map(str, ids))], capture_output=True,
                           check=True, timeout=180, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    ready, fresh, reuse = child.stdout.splitlines()
    result = {"model_ready_ns": int(ready)}
    for state, line in (("fresh", fresh), ("reuse", reuse)):
        token, *parts = line.split()
        values = [(key, int(value)) for key, value in (part.split("=") for part in parts)]
        require(tuple(key for key, _ in values) == STAGES, "missing or reordered stage marker")
        stages = dict(values)
        result[state] = {"token": int(token), "stage_ns": stages, "total_ns": sum(stages.values())}
    return result


# Identical inputs to the two uninstrumented binaries compared in the preceding campaign.
NATIVE = {
    "baseline": "99be6e39479638daf0b410924e1c48463800ab033935a18279f6b9efab43f923",
    "candidate": "f5716203e3c90df01a9b9272560fd8260bd98d1b9d9706113b3d675cb1605213",
}


def summarize(trials):
    require(len(trials) == len(ORDERS), "expected six paired rounds")
    tokens = set()
    for trial, expected in zip(trials, ORDERS, strict=True):
        require(tuple(row["engine"] for row in trial) == expected, "unbalanced trial order")
        for row in trial:
            require(type(row["model_ready_ns"]) is int and row["model_ready_ns"] > 0, "invalid load time")
            for state in ("fresh", "reuse"):
                request = row[state]
                stages = request["stage_ns"]
                require(set(stages) == set(STAGES), "missing or extra stage")
                require(all(type(v) is int and v >= 0 for v in stages.values()), "invalid stage duration")
                require(type(request["total_ns"]) is int and request["total_ns"] == sum(stages.values()) > 0,
                        "inconsistent total")
                require(type(request["token"]) is int and 0 <= request["token"] < 151936, "invalid token")
                tokens.add(request["token"])
    require(len(tokens) == 1, "output tokens disagree")
    summary = {}
    for state in ("fresh", "reuse"):
        summary[state] = {}
        for stage in (*STAGES, "total"):
            values = {}
            for engine in ENGINES:
                requests = [r[state] for trial in trials for r in trial if r["engine"] == engine]
                values[engine] = [r["total_ns"] if stage == "total" else r["stage_ns"][stage] for r in requests]
            deltas = [c - b for b, c in zip(values["baseline"], values["candidate"], strict=True)]
            summary[state][stage] = {
                "median_ns": {engine: statistics.median(v) for engine, v in values.items()},
                "paired_delta_median_ns": statistics.median(deltas),
                "candidate_slower_pairs": sum(d > 0 for d in deltas),
            }
    return summary


def verify(report):
    archive = json.loads(ARCHIVE.read_bytes())
    require(report["protocol"] == "nuvec-first-token-stages-v1" and report["parent_sha256"] == sha(ARCHIVE),
            "wrong source observation")
    require(report["workload"] == workload(), "checkpoint or prompt differs")
    require(report["priming_order"] == list(ENGINES), "priming order differs")
    require(set(report["builds"]) == set(ENGINES), "missing peer")
    for engine, native in NATIVE.items():
        identity = report["builds"][engine]
        require(identity["native_sha256"] == native and identity["base_commit"] == archive["baseline"]["commit"],
                f"{engine} native source mismatch")
        digest = identity["binary_sha256"]
        require(isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
                "invalid executable digest")
    require(report["builds"]["baseline"]["binary_sha256"] != report["builds"]["candidate"]["binary_sha256"],
            "peers share a binary")
    require(report["probe_sha256"] == {p.name: sha(p) for p in (FIXTURES / "probe.rs", FIXTURES / "marks.rs")},
            "different Rust probe")
    require(report["summary"] == summarize(report["trials"]), "derived summary differs")


def collect(destination, output):
    from bench_parity import snapshot

    work = workload()
    model = snapshot(work["model"], work["snapshot"])
    require(model is not None, f'missing cached checkpoint {work["snapshot"]}')
    builds = {}
    for engine in ENGINES:
        tree = destination / engine
        identity = json.loads((tree / "identity.json").read_bytes())
        require(identity["binary_sha256"] == sha(binary(tree)) and identity["native_sha256"] == NATIVE[engine],
                f"{engine} executable or frozen source differs")
        builds[engine] = identity
    def run(engine):
        return {"engine": engine, **sample(binary(destination / engine), model, work["first_token_prompt_ids"])}
    power = subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]
    host = {"chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
            "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)),
            "macos": platform.mac_ver()[0], "rust": subprocess.check_output(["rustc", "-V"], text=True).strip(),
            "power_at_start": power, "load_average_at_start": os.getloadavg(),
            "swap_at_start": subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()}
    for engine in ENGINES:
        run(engine)
    trials = []
    for order in ORDERS:
        print(" → ".join(order), flush=True)
        trials.append([run(engine) for engine in order])
    report = {
        "protocol": "nuvec-first-token-stages-v1", "parent_sha256": sha(ARCHIVE),
        "probe_sha256": {p.name: sha(p) for p in (FIXTURES / "probe.rs", FIXTURES / "marks.rs")},
        "driver_sha256": sha(Path(__file__)), "builds": builds, "workload": work,
        "host": host,
        "priming_order": list(ENGINES), "trials": trials, "summary": summarize(trials),
    }
    verify(report)
    output.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    b = commands.add_parser("build", help="create two new isolated workspaces and compile the probes")
    b.add_argument("directory", type=Path)
    b.add_argument("--candidate-tree", type=Path, help="override the archived candidate with its frozen source tree")
    c = commands.add_parser("collect", help="time the two probes against the locally cached snapshot")
    c.add_argument("directory", type=Path)
    c.add_argument("output", type=Path)
    v = commands.add_parser("check", help="recompute an archived report offline")
    v.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(args.directory.resolve(), args.candidate_tree.resolve() if args.candidate_tree else None)
    elif args.action == "collect":
        collect(args.directory.resolve(), args.output)
    else:
        require(args.report.stat().st_size <= 1024 * 1024, "oversize timing report")
        verify(json.loads(args.report.read_bytes()))
        print("Verified six paired rounds, both request states, and all eight stage intervals.")


if __name__ == "__main__":
    main()
