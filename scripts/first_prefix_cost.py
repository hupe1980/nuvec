"""Measure the first 15-token prefix with ordinary batched Metal command buffers."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

import first_token_stages as stages

ROOT = stages.ROOT
FIXTURES = ROOT / "scripts/fixtures/qualification/first_prefix"
PARENT = ROOT / "site/static/experiments/qwen30b-first-token-stages-m4-pro.json"
PROBE = "first_prefix_cost"
KINDS = ("library", "pipeline", "encode", "submit", "wait_result", "backpressure")
MEMORY = ("pageins", "disk_read_bytes", "footprint_bytes", "pressure_level")
MODES = ("clock", "detail")
STATES = ("fresh", "reuse")
require = stages.require


def edit(path, old, new):
    text = path.read_text()
    require(text.count(old) == 1, f"ambiguous or missing instrumentation anchor in {path.name}: {old[:60]}")
    path.write_text(text.replace(old, new))


def overlay(tree):
    gpu = tree / "crates/nuvec-gpu/src"
    metal = gpu / "metal/mod.rs"
    cmd = gpu / "metal/command.rs"
    lm = tree / "crates/nuvec-lm"
    shutil.copyfile(FIXTURES / "cost.rs", gpu / "prefix_cost.rs")
    with (gpu / "lib.rs").open("a") as out:
        out.write('\n#[cfg(target_os = "macos")]\npub mod prefix_cost;\n')
    with (tree / "crates/nuvec/src/metal.rs").open("a") as out:
        out.write('\n#[cfg(target_os = "macos")]\npub use nuvec_gpu::prefix_cost;\n')
    timer = lambda k: f"let _cost = crate::prefix_cost::Timer::new({k});"
    for library in ("load_library", "load_nax_library"):
        call = f"autoreleasepool(|_| {library}(&self.inner.device))"
        edit(metal, call, "{ " + timer(0) + " " + call + " }")
    edit(
        metal,
        "let pipeline = autoreleasepool(|_| compile())?;",
        "let pipeline = { " + timer(1) + " autoreleasepool(|_| compile())? };",
    )
    edit(cmd, "self.check(args)?;", timer(2) + "\n        self.check(args)?;")
    old = "gate: Option<Arc<Gate>>,\n    ) -> Pending {"
    edit(cmd, old, old + "\n        " + timer(3))
    edit(cmd, "struct Completion {", "struct Completion {\n    cost_epoch: u64,")
    edit(
        cmd,
        "Some(Completion {",
        "Some(Completion {\n                cost_epoch: crate::prefix_cost::epoch(),",
    )
    old = "super::profile::record(&c.kernels,"
    edit(
        cmd,
        old,
        "if c.cost_epoch != 0 { crate::prefix_cost::completed(c.cost_epoch, raw.GPUStartTime(), raw.GPUEndTime()); }\n    "
        + old,
    )
    old = "fn result(&self) -> Result<()> {"
    edit(cmd, old, old + "\n        " + timer(4))
    old = "fn wait_below(&self, max: usize) {"
    edit(metal, old, old + "\n        " + timer(5))
    source = lm / "src/generate.rs"
    old = "eval(&cache.iter().flat_map(KvCache::state).collect::<Vec<_>>())?;"
    edit(
        source,
        old,
        "let measured_prefix = nuvec::metal::prefix_cost::begin();\n        "
        + old
        + "\n        nuvec::metal::prefix_cost::end(measured_prefix);",
    )
    shutil.copyfile(FIXTURES / "probe.rs", lm / f"examples/{PROBE}.rs")


def executable(tree):
    return tree / f"target/release/examples/{PROBE}"


def build(dest, engine):
    dest.mkdir(parents=True, exist_ok=True)
    tree = dest / engine
    tree.mkdir()  # Preserve earlier evidence; use a fresh destination for a rebuild.
    tag = subprocess.check_output(["git", "rev-parse", stages.TAG + "^{commit}"], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryFile() as tar:
        subprocess.run(
            ["git", "archive", tag, "crates", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml"],
            cwd=ROOT,
            stdout=tar,
            check=True,
        )
        tar.seek(0)
        subprocess.run(["tar", "-xf", "-", "-C", tree], stdin=tar, check=True)
    if engine == "candidate":
        patch = gzip.decompress((stages.FIXTURES / "candidate-v016.patch.gz").read_bytes())
        subprocess.run(["patch", "-s", "-p1"], cwd=tree, input=patch, check=True)
    native = stages.native_digest(tree)
    require(native == stages.NATIVE[engine], "frozen source identity differs")
    overlay(tree)
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "-j", "2", "-p", "nuvec-lm", "--example", PROBE],
        cwd=tree,
        env={**os.environ, "CARGO_TARGET_DIR": str(tree / "target")},
        check=True,
    )
    libs = list((tree / "target/release/build").glob("nuvec-kernels-*/out/nuvec.metallib"))
    require(len(libs) == 1, "expected one precompiled default Metal library")
    identity = {
        "native_sha256": native,
        "binary_sha256": stages.sha(executable(tree)),
        "base_commit": tag,
        "metallib_sha256": stages.sha(libs[0]),
    }
    (tree / "identity.json").write_text(json.dumps(identity))


def host():
    def read(*args):
        return subprocess.check_output(args, text=True).strip()

    return {
        "chip": read("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_bytes": int(read("sysctl", "-n", "hw.memsize")),
        "macos": platform.mac_ver()[0],
        "pressure": int(read("sysctl", "-n", "kern.memorystatus_vm_pressure_level")),
        "power": read("pmset", "-g", "batt").splitlines()[0],
        "swap": read("sysctl", "-n", "vm.swapusage"),
        "load_average": list(os.getloadavg()),
    }


def sample(exe, model, ids, mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NUVEC_", "MTL_"))}
    run = subprocess.run(
        [exe, model, ",".join(map(str, ids))],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
        env={**env, "NUVEC_PREFIX_OBSERVER": mode, "HF_HUB_OFFLINE": "1"},
    )
    rows = {}
    for state, line in zip(STATES, run.stdout.splitlines(), strict=True):
        token, raw = line.split(" ", 1)
        data = json.loads(raw)
        rows[state] = {"token": int(token), **data}
    return rows


def metrics(row, detail):
    def natural(x):
        return type(x) is int and x >= 0

    require(row["token"] == 311 and type(row["token"]) is int, "unexpected output token")
    wall = row["wall_ns"]
    require(natural(wall) and 0 < wall <= 180_000_000_000, "invalid evaluation duration")
    before, after = row["before"], row["after"]
    require(
        all(
            isinstance(x, list)
            and len(x) == len(MEMORY)
            and all(natural(i) for i in x)
            and x[2] > 0
            and x[3] in (1, 2, 4)
            for x in (before, after)
        ),
        "invalid memory snapshot",
    )
    require(after[0] >= before[0] and after[1] >= before[1], "resource counters went backwards")
    ns, counts = row["call_ns"], row["call_counts"]
    require(
        all(
            isinstance(x, list) and len(x) == len(KINDS) and all(natural(i) for i in x) for x in (ns, counts)
        ),
        "invalid host counters",
    )
    intervals = row["gpu_intervals_ns"]
    require(
        isinstance(intervals, list) and len(intervals) == counts[3] <= 10000,
        "missing completed command buffer",
    )
    require(
        all(n == 0 if c == 0 else n > 0 for n, c in zip(ns, counts, strict=True)),
        "inconsistent call duration",
    )
    if detail:
        require(counts[2] > 0 and counts[3] > 0 and counts[4] > 0, "missing detail hooks")
    else:
        require(not any(ns) and not any(counts), "clock control has detail data")
    active = last = prev = 0
    for i, t in enumerate(intervals):
        require(isinstance(t, list) and len(t) == 2 and all(natural(v) for v in t), "invalid GPU timestamp")
        start, end = t
        require((i or start == 0) and start >= prev and end > start, "unordered or empty GPU interval")
        active += max(0, end - max(last, start))
        last = max(end, last)
        prev = start
    require(last <= wall, "GPU span exceeds enclosing prefix evaluation")
    return {
        "wall_ns": wall,
        "gpu_active_ns": active,
        "gpu_span_ns": last,
        "pageins": after[0] - before[0],
        "disk_read_bytes": after[1] - before[1],
        "footprint_change_bytes": after[2] - before[2],
        **{name + "_ns": value for name, value in zip(KINDS, ns, strict=True)},
        **{name + "_calls": value for name, value in zip(KINDS, counts, strict=True)},
    }


def order(index):
    modes = MODES if index % 2 == 0 else MODES[::-1]
    return [(engine, mode) for mode in modes for engine in stages.ORDERS[index]]


def summarize(rounds):
    require(isinstance(rounds, list) and len(rounds) == 6, "expected six rounds")
    samples = {}
    for i, rows in enumerate(rounds):
        require(
            [(r["engine"], r["mode"]) for r in rows] == order(i), "peer or observation mode order differs"
        )
        for r in rows:
            for state in STATES:
                values = metrics(r[state], r["mode"] == "detail")
                samples.setdefault((r["engine"], r["mode"], state), []).append(values)
    result = {}
    for mode in MODES:
        result[mode] = {}
        for state in STATES:
            a, b = [samples[e, mode, state] for e in stages.ENGINES]
            result[mode][state] = {}
            for key in a[0]:
                x = [v[key] for v in a]
                y = [v[key] for v in b]
                delta = [j - i for i, j in zip(x, y, strict=True)]
                result[mode][state][key] = {
                    "baseline_median": statistics.median(x),
                    "candidate_median": statistics.median(y),
                    "paired_difference_median": statistics.median(delta),
                    "candidate_greater_pairs": sum(z > 0 for z in delta),
                }
    return result


def verify(report):
    parent = json.loads(PARENT.read_bytes())
    require(
        report["protocol"] == "nuvec-first-prefix-cost-v1" and report["parent_sha256"] == stages.sha(PARENT),
        "different parent or protocol",
    )
    require(report["workload"] == stages.workload() == parent["workload"], "different workload")
    require(
        report["call_columns"] == list(KINDS) and report["resource_columns"] == list(MEMORY),
        "wrong column units",
    )
    require(
        report["fixture_sha256"]
        == {p.name: stages.sha(p) for p in (FIXTURES / "cost.rs", FIXTURES / "probe.rs")},
        "different native observer",
    )
    if report["driver_sha256"] != stages.sha(Path(__file__)):
        archived = gzip.decompress((FIXTURES / "measured-driver.py.gz").read_bytes())
        require(report["driver_sha256"] == hashlib.sha256(archived).hexdigest(), "different collector")
    require(set(report["builds"]) == set(stages.ENGINES), "missing peer identity")
    reference = json.loads((PARENT.parent / "working-release-review-context-m4-pro.json").read_bytes())[
        "builds"
    ]
    for e in stages.ENGINES:
        b = report["builds"][e]
        key = "tag" if e == "baseline" else "candidate"
        require(
            b["metallib_sha256"] == reference[key + "_metallib_sha256"], "compiled shader library differs"
        )
        require(
            b["native_sha256"] == stages.NATIVE[e] and b["base_commit"] == parent["builds"][e]["base_commit"],
            "different native source",
        )
        for k in ("binary_sha256", "metallib_sha256"):
            h = b[k]
            require(
                isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h),
                "invalid digest",
            )
    for k in ("binary_sha256", "metallib_sha256"):
        require(report["builds"]["baseline"][k] != report["builds"]["candidate"][k], "identical peers")
    for h in (report["host_start"], report["host_end"]):
        require(
            h["chip"] == "Apple M4 Pro"
            and h["memory_bytes"] == 48 * 2**30
            and h["pressure"] in (1, 2, 4)
            and h["swap"]
            and h["power"]
            and len(h["load_average"]) == 3,
            "missing M4 Pro host context",
        )
    require(report["summary"] == summarize(report["rounds"]), "derived comparison differs")


def collect(dest, output):
    from bench_parity import snapshot

    require(not output.exists(), f"output already exists: {output}")
    work = stages.workload()
    model = snapshot(work["model"], work["snapshot"])
    require(model is not None, "cached checkpoint missing")
    builds = {}
    for e in stages.ENGINES:
        tree = dest / e
        builds[e] = json.loads((tree / "identity.json").read_bytes())
        require(builds[e]["binary_sha256"] == stages.sha(executable(tree)), "source-checked worker changed")

    def run(e, m):
        return {
            "engine": e,
            "mode": m,
            **sample(executable(dest / e), model, work["first_token_prompt_ids"], m),
        }

    start = host()
    for e in stages.ENGINES:
        run(e, "detail")
    rounds = []
    for i in range(6):
        rows = [run(e, m) for e, m in order(i)]
        for row in rows:
            for state in STATES:
                metrics(row[state], row["mode"] == "detail")
        rounds.append(rows)
        print(f"Completed paired round {i + 1}/6", flush=True)
    report = {
        "protocol": "nuvec-first-prefix-cost-v1",
        "parent_sha256": stages.sha(PARENT),
        "workload": work,
        "builds": builds,
        "driver_sha256": stages.sha(Path(__file__)),
        "fixture_sha256": {p.name: stages.sha(p) for p in (FIXTURES / "cost.rs", FIXTURES / "probe.rs")},
        "call_columns": list(KINDS),
        "resource_columns": list(MEMORY),
        "host_start": start,
        "host_end": host(),
        "rounds": rounds,
        "summary": summarize(rounds),
    }
    verify(report)
    with output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    b = commands.add_parser("build")
    b.add_argument("directory", type=Path)
    c = commands.add_parser("collect")
    c.add_argument("directory", type=Path)
    c.add_argument("output", type=Path)
    v = commands.add_parser("check")
    v.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        for e in stages.ENGINES:
            build(args.directory.resolve(), e)
    elif args.action == "collect":
        collect(args.directory.resolve(), args.output)
    else:
        require(args.report.stat().st_size <= 2 * 1024**2, "oversize diagnostic record")
        verify(json.loads(args.report.read_bytes()))
        print("Verified 48 prefix evaluations, condition samples, native identities and paired summaries.")
