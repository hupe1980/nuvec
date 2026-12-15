# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.32.5", "mlx-lm==0.32.2", "jsonschema==4.23.0"]
# ///
"""Collect or check a pinned, two-session Qwen decode record."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import bench_parity as parity
from bench_parity import snapshot
from confirm_decode import HOST_FIELDS, require, token_hash, workload
from confirm_warm_load import ORDERS
from release_evidence import digest
from validate_parity import CandidateRegression, configuration, require_quick

SCHEDULE = (ORDERS, ORDERS[::-1])

TAG = "eeadfb8e17af0fe954d047bce0c5f5c6c85d2430"
PREV = "84868caebcd2678149647016bc20ca76e832d365"
MODEL = "mlx-community/Qwen3.5-9B-4bit"
SNAPSHOT = "8b2b98c00a6b4d291155e4890773ca8f769aee53"
LENGTHS = (25, 961, 3841)
PROMPTS = (
    "18b53ca9313c1e619edb511c1864b4d019c953e3240faa3f190e4b5217aac600",
    "40f1933df76be92e6691938ff89f4123f751572f1f5563dcdf066e85c4cdfdda",
    "5f524f3a2023c0d1a9e96ddf82294e8ebf22ac6060edc7988470ae048075ec70",
)


# SHA-256 of the specific local performance cohort. Full reads are explicitly
# opt-in and happen outside every timing interval, never in the Rust inspector.
FILES = {
    "tokenizer_config.json": "e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "config.json": "a96942cb6a8a1d3f1d17514d81a1925d04362a6a3233b389d13012211baaa9f8",
    "model-00001-of-00002.safetensors": "a68b87558c6ef43f74c2bd63ce7e9092ceddc3101f3def0030774bae5f42aadd",
    "model-00002-of-00002.safetensors": "b0a770bf8469c7f3f18756a0e0283f1c1174344a83e059a4e483f6af4907352d",
    "model.safetensors.index.json": "dd023913fb87cfdae27fb11dcf695117c925833796ccac3c64117d6652d8ff1e",
    "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
}


def pinned_snapshot():
    path = snapshot(MODEL, SNAPSHOT)
    require(
        path is not None and not path.is_symlink(),
        "missing or redirected pinned snapshot",
    )
    weights = {p.name for p in path.glob("*.safetensors")}
    require(
        weights == {f for f in FILES if f.endswith(".safetensors")}, "unexpected shards"
    )
    require(
        not (path / "generation_config.json").exists(),
        "unexpected generation overrides",
    )
    for name, sha in FILES.items():
        require(
            (path / name).is_file() and digest(path / name) == sha,
            f"changed checkpoint file: {name}",
        )
    return path


def preflight(quick, candidate, previous):
    expected = identities(quick)
    for engine, path in (
        ("nuvec", candidate),
        ("previous", previous),
        ("mlx_lm", Path(__file__).with_name("bench_parity.py")),
    ):
        require(
            path.is_file() and digest(path) == expected[engine],
            f"unexpected worker: {engine}",
        )
    return {"snapshot": pinned_snapshot().name, "workers": expected}


def identities(quick):
    configuration(quick)
    try:
        require_quick(quick, "v0.16.0")
    except CandidateRegression:
        pass  # A measured regression is a valid reason to investigate.
    snapshot, prefix = workload(quick, MODEL, 160)
    env, settings = quick["environment"], quick["settings"]
    tag, prev = settings["baseline"], settings["regression_baseline"]
    require((tag["ref"], tag["commit"]) == ("v0.17.0", TAG), "wrong candidate")
    require((prev["ref"], prev["commit"]) == ("v0.16.0", PREV), "wrong control")
    require(
        prev["rust"] == env["rust"]
        and env["nuvec"]["build"] == "cargo-release-default",
        "toolchain or build mode differs",
    )
    require(
        (env["chip"], env["mlx"], env["mlx_lm"])
        == ("Apple M4 Pro", "0.32.5", "0.32.2"),
        "wrong host or reference",
    )
    require(
        env["rust"].startswith("rustc 1.99.")
        and env["power"]["source"] in ("ac", "battery"),
        "expected Rust 1.99 with a known power source",
    )
    require(
        snapshot == SNAPSHOT and settings["max_tokens"] == 128,
        "wrong revision or token budget",
    )
    require(
        [(r["repeats"], r["prompt_tokens"], r["sha256"]) for r in prefix]
        == list(zip((1, 40, 160), LENGTHS, PROMPTS)),
        "changed prompt",
    )
    builds = {
        "nuvec": env["nuvec"]["binary_sha256"],
        "previous": prev["binary_sha256"],
        "mlx_lm": env["driver_sha256"],
    }
    require(
        len(set(builds.values())) == 3
        and all(re.fullmatch("[0-9a-f]{64}", s) for s in builds.values()),
        "invalid worker digests",
    )
    return builds


def verify_inputs(prompts):
    require(set(prompts) == {"nuvec", "previous", "mlx_lm"}, "missing worker prompts")
    for engine, rows in prompts.items():
        require(
            len(rows) == 3
            and all(
                len(row) == n and token_hash(row) == sha
                for row, n, sha in zip(rows, LENGTHS, PROMPTS)
            ),
            f"actual prompt IDs differ: {engine}",
        )


def verify_host(quick, host):
    env = quick["environment"]
    for field in (*HOST_FIELDS, "build_flags"):
        require(host[field] == env[field], f"host differs on {field}")
    require(
        host["power"]["low_power_mode"] is False
        and not host["build_flags"]["NUVEC_PROFILE"],
        "low power mode or profiling enabled",
    )


def mlx_decode():
    """Match the quick driver's stream, retaining IDs for this focused cohort."""
    import time

    import mlx.core as mx
    from mlx_lm import load, stream_generate

    path = snapshot(MODEL, SNAPSHOT)
    require(
        path is not None and os.environ.get("HF_HUB_OFFLINE") == "1",
        "missing offline snapshot",
    )
    model, tokenizer = load(str(path.resolve()))
    tokenizer.eos_token_ids = []
    for index, repeats in enumerate((1, 1, 40, 160)):
        prompt = tokenizer.encode(parity.TEXT * repeats)
        require(
            token_hash(prompt) == PROMPTS[max(0, index - 1)], "live MLX prompt changed"
        )
        ids = []
        for item in stream_generate(model, tokenizer, prompt, max_tokens=128):
            now = time.perf_counter()
            if not ids:
                first = now
            ids.append(int(item.token))
        require(len(ids) == 128, "early MLX termination")
        if not index:
            mx.reset_peak_memory()
            continue
        seconds = now - first
        print(
            json.dumps(
                {
                    "repeats": repeats,
                    "prompt_tokens": len(prompt),
                    "tokens": len(ids),
                    "ids": ids,
                    "decode_s": seconds,
                    "decode": 127 / seconds,
                    "peak_bytes": mx.get_peak_memory(),
                }
            ),
            flush=True,
        )


def tagged_workers(quick):
    from release_evidence import release_commit

    env = quick["environment"]
    source = parity.ROOT / "crates/nuvec-lm/examples/bench_prompt_ids.rs"
    require(digest(source) == env["probe_sha256"], "probe source differs")
    binaries = {}
    for engine, tag, sha in (("nuvec", "v0.17.0", TAG), ("previous", "v0.16.0", PREV)):
        require(release_commit(tag) == sha, "local tag differs")
        root = parity.WORK / "builds" / sha
        path = root / "release/examples/bench"
        probe = path.with_name("bench_prompt_ids")
        meta = json.loads((root / "measurement-build.json").read_bytes())
        inputs = meta["inputs"]
        require(
            inputs["commit"] == sha
            and inputs["flags"] == env["build_flags"]
            and inputs["rust"].splitlines()[0] == env["rust"]
            and inputs["probe"] == env["probe_sha256"]
            and inputs["sdk"] == parity.sh("xcrun", "--show-sdk-build-version"),
            f"build inputs differ: {engine}",
        )
        for exe, key in ((path, "bench"), (probe, "probe")):
            require(
                exe.resolve() == exe and digest(exe) == meta[key],
                f"changed executable: {engine} {key}",
            )
        binaries[engine] = path
    return binaries


def stage(quick, tmp):
    import jsonschema

    try:
        parity.validate(quick, "parity-record-v1.schema.json")
    except jsonschema.ValidationError as error:
        raise ValueError(
            f"invalid quick report at {error.json_path}: {error.message[:180]}"
        ) from error
    identities(quick)
    host = parity.environment(TAG)
    host["build_flags"] = parity.build_flags()
    verify_host(quick, host)
    binaries = tagged_workers(quick)
    preflight(quick, binaries["nuvec"], binaries["previous"])
    snap = snapshot(MODEL, SNAPSHOT).resolve()
    driver = [sys.executable, parity.__file__, "--mlx-worker"]

    def invoke(cmd):
        return subprocess.check_output(
            cmd, text=True, timeout=180, env={**os.environ, "HF_HUB_OFFLINE": "1"}
        )

    (row,) = parity.lines(invoke([*driver, "ids", snap, tmp, "2048"]))
    prompts = {"mlx_lm": row["decode_ids"]}
    commands = {
        "mlx_lm": (
            [*driver, "load", snap, tmp / "first-token.txt"],
            [sys.executable, __file__, "mlx-worker"],
        )
    }
    for engine, path in binaries.items():
        output = invoke(
            [
                path.with_name("bench_prompt_ids"),
                snap / "tokenizer.json",
                parity.TEXT,
                "1",
                "40",
                "160",
            ]
        )
        prompts[engine] = [json.loads(line) for line in output.splitlines()]
        common = [path, "--model", snap, "--text", parity.TEXT]
        commands[engine] = (
            [*common, "--phase", "load", "--first-token-ids", tmp / "first-token.txt"],
            [
                *common,
                "--repeats",
                "1,40,160",
                "--runs",
                "1",
                "--max-tokens",
                "128",
                "--ignore-eos",
                "--emit-ids",
            ],
        )
    verify_inputs(prompts)
    return host, prompts, commands


def check_power(source):
    expected = {"ac": "AC Power", "battery": "Battery Power"}[source]
    require(
        expected in parity.sh("pmset", "-g", "batt")
        and not re.search(r"lowpowermode\s+1", parity.sh("pmset", "-g")),
        "power changed",
    )


def measure(engine, commands, expected, collector, source="ac"):
    load, decode = commands
    worker = Path(parity.__file__) if engine == "mlx_lm" else Path(decode[0])

    def run(cmd):
        require(
            digest(worker) == expected and digest(Path(__file__)) == collector,
            "worker changed before launch",
        )
        rows, rss, error = runner.child(cmd)
        require(error is None, f"{engine}: {error}")
        return rows, rss

    runner = parity.Runner(argparse.Namespace(budget=None), worker, "")
    (loaded,), _ = run(load)
    swap = re.search(r"used = ([\d.]+)M", parity.sh("sysctl", "-n", "vm.swapusage"))
    require(swap is not None, "swap unavailable")
    check_power(source)
    rows, rss = run(decode)
    check_power(source)
    require(
        [r["repeats"] for r in rows] == [1, 40, 160]
        and all(r["tokens"] == 128 for r in rows),
        "incomplete decode",
    )
    samples = [
        {
            "length": r["prompt_tokens"],
            "prompt_sha256": sha,
            "decode": r["decode"],
            "decode_s": r["decode_s"],
            "ids": r["ids"],
        }
        for r, sha in zip(rows, PROMPTS)
    ]
    return {
        "engine": engine,
        "sha256": expected,
        "rss_bytes": rss,
        "swap_bytes": int(float(swap[1]) * 2**20),
        "peak_bytes": max(r["peak_bytes"] for r in rows),
        "load_s": loaded["model_ready_s"],
        "samples": samples,
    }


def cohort_hash(record):
    identity = {key: record[key] for key in ("quick", "host", "collector_sha256")}
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def collect(quick, out):
    require(not out.exists() and not out.is_symlink(), "use a new output path")
    builds = identities(quick)
    with tempfile.TemporaryDirectory() as tmp:
        host, prompts, commands = stage(quick, Path(tmp))
        record = {
            "schema": 2,
            "quick": quick,
            "host": host,
            "prompt_ids": prompts,
            "collector_sha256": digest(Path(__file__)),
            "sessions": [],
        }
        cohort = cohort_hash(record)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.touch(exist_ok=False)
        try:
            for orders in SCHEDULE:
                session = []
                record["sessions"].append(session)
                for order in orders:
                    trial = []
                    session.append(trial)
                    for index in order:
                        engine = list(builds)[index]
                        print(
                            f"Session {len(record['sessions'])}, order {len(session)}/6, {engine}",
                            file=sys.stderr,
                        )
                        trial.append(
                            measure(
                                engine,
                                commands[engine],
                                builds[engine],
                                record["collector_sha256"],
                                host["power"]["source"],
                            )
                        )
                        trial[-1]["cohort_sha256"] = cohort
                        parity.write_atomic(out, record)
            pinned_snapshot()
            require(
                digest(Path(__file__)) == record["collector_sha256"],
                "collector changed",
            )
            record["complete"] = True
            result = check(record)
            parity.write_atomic(out, record)
        except (Exception, KeyboardInterrupt) as error:
            record["failure"] = str(error) or type(error).__name__
            parity.write_atomic(out, record)
            raise
        return result


def check(record):
    require(
        record["schema"] == 2
        and record.get("complete") is True
        and "failure" not in record
        and len(record["sessions"]) == 2,
        "expected two sessions",
    )
    builds = identities(record["quick"])
    verify_host(record["quick"], record["host"])
    verify_inputs(record["prompt_ids"])
    require(
        re.fullmatch("[a-f0-9]{64}", record["collector_sha256"]),
        "invalid collector identity",
    )
    cohort = cohort_hash(record)
    outputs = {}
    result = {n: {"sessions": []} for n in LENGTHS}
    engines = tuple(builds)
    for session, orders in zip(record["sessions"], SCHEDULE, strict=True):
        require(len(session) == len(orders), "incomplete session")
        rates = {(n, e): [] for n in LENGTHS for e in builds}
        for trial, order in zip(session, orders, strict=True):
            require(
                tuple(peer["engine"] for peer in trial)
                == tuple(engines[i] for i in order),
                "unexpected trial order",
            )
            for peer in trial:
                engine = peer["engine"]
                require(
                    peer["cohort_sha256"] == cohort, "trial belongs to another cohort"
                )
                require(peer["sha256"] == builds[engine], "worker digest differs")
                for key in ("rss_bytes", "peak_bytes", "swap_bytes"):
                    require(
                        type(peer[key]) is int
                        and peer[key] >= (0 if key == "swap_bytes" else 1),
                        "invalid memory counter",
                    )
                require(
                    type(peer["load_s"]) in (int, float)
                    and math.isfinite(peer["load_s"])
                    and peer["load_s"] > 0,
                    "invalid load time",
                )
                require(
                    tuple(s["length"] for s in peer["samples"]) == LENGTHS,
                    "wrong prompt set",
                )
                for s, expected in zip(peer["samples"], PROMPTS):
                    require(s["prompt_sha256"] == expected, "worker prompt differs")
                    key = (s["length"], engine)
                    ids = s["ids"]
                    require(
                        isinstance(ids, list)
                        and len(ids) == 128
                        and all(type(i) is int and 0 <= i < 2**32 for i in ids),
                        "invalid continuation",
                    )
                    require(
                        outputs.setdefault(key, ids) == ids, "unstable continuation"
                    )
                    rate, seconds = s["decode"], s["decode_s"]
                    require(
                        all(
                            type(v) in (int, float) and math.isfinite(v) and v > 0
                            for v in (rate, seconds)
                        ),
                        "invalid timing",
                    )
                    require(
                        abs(rate * seconds - 127) <= 0.00006 * rate + 0.006 * seconds,
                        "timing and rate disagree",
                    )
                    rates[key].append(rate)
        for n in LENGTHS:
            speeds = {e: statistics.median(rates[n, e]) for e in builds}
            result[n]["sessions"].append(
                {
                    "tok_s": speeds,
                    "ratio": speeds["nuvec"] / speeds["mlx_lm"],
                    "vs_previous": speeds["nuvec"] / speeds["previous"],
                }
            )
    battery = record["host"]["power"]["source"] == "battery"
    for n, cell in result.items():
        cell["scope"] = "battery diagnostic" if battery else "AC comparison"
        misses = sum(s["ratio"] < 0.98 for s in cell["sessions"])
        cell["decision"] = ("pass", "inconclusive", "repeated miss")[misses]
        cell["first_difference"] = {
            e: next(
                (i for i, t in enumerate(outputs[n, e]) if outputs[n, "nuvec"][i] != t),
                None,
            )
            for e in ("previous", "mlx_lm")
        }
    long = result[LENGTHS[-1]]
    long["attribution"] = "skip"
    if not battery and long["decision"] == "repeated miss":
        divergent = any(i is not None for i in long["first_difference"].values())
        long["attribution"] = "teacher-forced replay" if divergent else "profile"
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["mlx-worker"]:
        mlx_decode()
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser(
        "check", help="verify saved observations against the original quick report"
    )
    verify.add_argument("record", type=Path)
    verify.add_argument("--quick", required=True, type=Path)
    run = commands.add_parser(
        "collect", help="run two balanced sessions on the matching Mac"
    )
    run.add_argument("record", type=Path)
    run.add_argument("--out", required=True, type=Path)
    prepare = commands.add_parser("preflight")
    prepare.add_argument("record", type=Path)
    prepare.add_argument("--candidate", required=True, type=Path)
    prepare.add_argument("--previous", required=True, type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.record.read_bytes())
        if args.command == "collect":
            result = collect(data, args.out)
        elif args.command == "check":
            require(
                data["quick"] == json.loads(args.quick.read_bytes()),
                "different quick report",
            )
            result = check(data)
        else:
            result = preflight(data, args.candidate, args.previous)
        print(json.dumps(result, indent=2))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        AttributeError,
        subprocess.SubprocessError,
        RuntimeError,
    ) as error:
        parser.error(str(error))
