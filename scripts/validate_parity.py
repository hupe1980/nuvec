# /// script
# requires-python = ">=3.11"
# dependencies = ["jsonschema==4.23.0"]
# ///
"""Validates benchmark records, or compares two parity records.

`uv run scripts/validate_parity.py [paths…]`: every record (default: every JSON file under
site/static/benchmarks) against its schema (`schema` field),
and every path in index.json. Exit 1 on any error.

`uv run scripts/validate_parity.py --compare BASE CANDIDATE [--max-drop 0.02]`: the
nuvec / mlx-lm ratio of matched decode and legacy prefill cells. A missing or changed
workload dimension, or a drop beyond `max-drop`, exits unsuccessfully.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

from bench_parity import (
    CONC_PROMPT,
    CONC_TOKENS,
    LOAD_SAMPLES,
    MAX_TOKENS,
    PAIR_MODEL,
    PAIR_ORDER,
    PASSES,
    QUICK_MODELS,
    REGRESSION,
    REPEATS,
    RUNS,
    SMOKE_MODELS,
    add_to_index,
    archive_report,
    baseline_cells,
    baseline_ratio,
    best_ratio,
    machine_slug,
    pairs_of,
    require_smoke,
    samples,
    summary,
)
from release_evidence import digest, release_commit

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "site/static/benchmarks"
SCHEMAS = {"nuvec-parity-record": "parity-record-v1.schema.json"}


def archive_path(index: Path, relative: str) -> Path:
    base = index.parent.resolve()
    target = (base / relative).resolve()
    if Path(relative).is_absolute() or not target.is_relative_to(base):
        raise ValueError(f"{relative}: expected a path within the benchmark archive")
    return target


def validate(paths: list[Path]) -> int:
    import jsonschema

    errors = 0
    for path in paths:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            print(f"✗ {path}: {error}", file=sys.stderr)
            errors += 1
            continue
        kind = data.get("schema") if isinstance(data, dict) else None
        if kind == "nuvec-parity-index":
            try:
                for release in data["releases"]:
                    for rec in release["records"]:
                        perf = archive_path(path, rec["path"])
                        if not perf.is_file() or ("sha256" in rec and digest(perf) != rec["sha256"]):
                            raise ValueError(f"{perf}: missing record or digest mismatch")
                        if rec["kind"] == "verified-quick":
                            numerical = archive_path(path, rec["numerics"])
                            if digest(numerical) != hash_field(rec, "numerics_sha256"):
                                raise ValueError(f"{numerical}: digest mismatch")
                            observed, other = (json.loads(p.read_bytes()) for p in (perf, numerical))
                            build = observed["environment"]["nuvec"]
                            if (rec["sha256"] != digest(perf) or release["version"] != build["version"]
                                    or build["dirty"] is not False or rec["commit"] != build["commit"]
                                    or rec["commit"] != other["environment"]["nuvec"]["commit"]
                                    or rec["control_commit"] != observed["settings"]["regression_baseline"]["commit"]
                                    or other["status"] != "passed" or other["mode"] != "full"
                                    or rec["tier"] != observed["settings"]["tier"] or rec["tier"] != "quick"
                                    or rec["machine"] != machine_slug(observed["environment"])):
                                raise ValueError(f"{perf}: verified index attribution mismatch")
            except (OSError, KeyError, TypeError, ValueError) as error:
                print(f"✗ {path}: {error}", file=sys.stderr)
                errors += 1
            continue
        if kind is None and path.parent.name == "numerics" and isinstance(data, dict):
            if (path.stem != digest(path) or data.get("mode") != "full"
                    or data.get("status") != "passed" or data.get("fixture_rows") != 336):
                print(f"✗ {path}: incomplete or modified numerical archive", file=sys.stderr)
                errors += 1
            continue
        if kind not in SCHEMAS:
            if path.name.endswith(".schema.json"):
                continue
            print(f"✗ {path}: unknown schema {kind!r}")
            errors += 1
            continue
        schema = json.loads((BENCH / SCHEMAS[kind]).read_text())
        failures = list(jsonschema.Draft202012Validator(schema).iter_errors(data))
        for e in failures:
            print(f"✗ {path}: {'/'.join(map(str, e.absolute_path))}: {e.message[:200]}")
        errors += len(failures)
        if not failures:
            print(f"✓ {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return 1 if errors else 0


def cells(record: dict) -> dict[tuple, float]:
    out = {}
    for model in record["models"]:
        for section, rows, metric in (
            ("decode", model.get("decode", []), "tok_s"),
            ("prefill", model.get("ttft", {}).get("legacy", []), "prefill_tok_s"),
        ):
            for row in rows:
                key = model["id"], section, row["repeats"]
                ratio = row[metric]["ratio"]
                if key in out or ratio is None or not math.isfinite(ratio) or ratio <= 0:
                    raise ValueError(f"duplicate or invalid comparison cell {key}")
                out[key] = ratio
    return out


class CandidateRegression(ValueError):
    """Complete measurements crossed the release regression limit."""


def require_smoke_record(record: dict, baseline: str) -> None:
    """Check all eight cells, including every sibling of a repeated measurement."""
    settings = record["settings"]
    control = settings["regression_baseline"]
    threshold = control["threshold"]
    if settings["tier"] != "smoke" or control["ref"] != baseline:
        raise ValueError(f"expected smoke tier and baseline {baseline}")
    if type(threshold) not in (int, float) or not REGRESSION <= threshold <= 1:
        raise ValueError(f"invalid smoke threshold, minimum is {REGRESSION}")
    passes, runs = settings["passes"], settings["runs_per_pass"]
    if (type(passes) is not int or type(runs) is not int or passes < PASSES or runs < RUNS
            or sorted(record["sections"]) != ["decode", "ttft"]
            or settings["max_tokens"] != MAX_TOKENS or settings["decode_eos"] != "ignored"
            or settings["legacy_repeats"] != REPEATS or settings["prompt_tokens"] != [2048]):
        raise ValueError("unexpected smoke workload or sampling budget")
    if sorted(m["id"] for m in record["models"]) != sorted(SMOKE_MODELS):
        raise ValueError("smoke roster is incomplete or duplicated")
    matched_workloads(record, require_control=True)
    regressions = []
    count = passes * runs
    for model in record["models"]:
        require_smoke(model, count)
        repeated = {section for section, _, cell in baseline_cells(model)
                    if best_ratio(section, cell, count) < threshold}
        for section, key, cell in baseline_cells(model):
            expected = count + (runs if section in repeated else 0)
            for engine in ("nuvec", "mlx_lm", "baseline"):
                values = samples(cell, engine)
                if len(values) != expected or statistics.median(values) != cell[engine]["median"]:
                    raise ValueError(f"{model['id']} {key}: expected {expected} matched {engine} samples and median")
                if cell[engine]["unit"] != ("s" if section == "ttft" else "tok/s"):
                    raise ValueError(f"{model['id']} {key}: unexpected unit")
            ratio = baseline_ratio(section, cell)
            if ratio < threshold:
                regressions.append(f"{model['id']} {key} ({ratio:.6g})")
    if regressions:
        raise CandidateRegression("below the previous-release gate: " + ", ".join(regressions))


def require_quick(record: dict, baseline: str) -> None:
    """A release decision needs each measured cell and its previous-release control."""
    if record["settings"].get("tier") != "quick" or record["settings"].get(
        "regression_baseline", {}).get("ref") != baseline:
        raise ValueError(f"expected quick tier and baseline {baseline}")
    if sorted(m["id"] for m in record["models"]) != sorted(QUICK_MODELS):
        raise ValueError("quick roster is incomplete or duplicated")
    required = {*(f"decode after {r}x" for r in REPEATS), "ttft 2048", "memory load",
                "memory decode", "memory prefill_2048", "warm model_ready_s",
                "warm first_token_s", "concurrency 4"}
    threshold = record["settings"]["regression_baseline"]["threshold"]
    if type(threshold) not in (int, float) or not REGRESSION <= threshold <= 1:
        raise ValueError(f"invalid quick regression threshold {threshold}; minimum is {REGRESSION}")
    settings = record["settings"]
    passes, runs = settings["passes"], settings["runs_per_pass"]
    if passes < PASSES or runs < RUNS:
        raise ValueError(f"qualification requires at least {PASSES} passes of {RUNS} runs")
    concurrency = settings.get("concurrency", {})
    if (settings.get("max_tokens") != MAX_TOKENS
            or concurrency.get("prompt_tokens") != CONC_PROMPT
            or concurrency.get("max_tokens") != CONC_TOKENS
            or concurrency.get("eos") != "ignored"):
        raise ValueError("quick record uses a different generation workload")
    minimum = {"decode": passes * runs, "ttft": passes * runs, "memory": passes,
               "load": settings["load"]["samples"], "concurrency": 1}
    if minimum["load"] < LOAD_SAMPLES:
        raise ValueError(f"qualification requires at least {LOAD_SAMPLES} warm load samples")
    regressions = []
    for model in record["models"]:
        if model.get("status") != "ok" or not model.get("snapshot"):
            raise ValueError(f"{model['id']}: missing checkpoint or incomplete run")
        if not all(isinstance(r.get("nuvec_matches_solo"), bool) for r in model.get("concurrency", [])):
            raise ValueError(f"{model['id']}: missing concurrent versus solo observation")
        found = set()
        for section, key, cell in baseline_cells(model):
            if key in found:
                raise ValueError(f"duplicate {key}")
            found.add(key)
            measured = baseline_ratio(section, cell)
            count = minimum[section]
            if measured < threshold or best_ratio(section, cell, count) < threshold:
                # A recovery also needs a complete matched repeat.
                # Before balanced load orders, the repeat added a single sample.
                warm = count if "warm_orders" in settings["load"] else 1
                count += {"decode": runs, "ttft": runs, "load": warm}.get(section, 1)
            for side in ("nuvec", "mlx_lm", "baseline"):
                samples(cell, side, count)
            if measured < threshold:
                regressions.append(f"{model['id']} {key} ({measured:.4f})")
        if required - found:
            raise ValueError(f"{model['id']}: missing {sorted(required - found)}")

    if regressions:
        raise CandidateRegression("below the previous-release gate: " + ", ".join(regressions))


def field(obj: dict, key: str):
    if not isinstance(obj, dict):
        raise TypeError(f"expected a record containing {key}")
    value = obj.get(key)
    if value is None or value == "" or value == "unknown":
        raise ValueError(f"missing {key}")
    return value


def hash_field(obj: dict, key: str) -> str:
    value = field(obj, key)
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(f"invalid {key} digest")
    return value


def configuration(record: dict) -> dict:
    env, settings = record["environment"], record["settings"]
    config = {k: field(env, k) for k in ("machine", "chip", "gpu_cores", "memory_bytes", "sdk",
                                         "rust", "mlx", "mlx_lm", "python", "build_flags")}
    config["driver_sha256"] = hash_field(env, "driver_sha256")
    config["probe_sha256"] = hash_field(env, "probe_sha256")
    config["nuvec.build"] = field(env["nuvec"], "build")
    if config["nuvec.build"] != "cargo-release-default":
        raise ValueError("unverified nuvec.build configuration")
    for group, keys in (("macos", ("version", "build")), ("cpu_cores", ("performance", "efficiency")),
                        ("power", ("source", "low_power_mode"))):
        for key in keys:
            try:
                config[f"{group}.{key}"] = field(env[group], key)
            except ValueError as error:
                raise ValueError(f"{group}: {error}") from error
    for k in ("tier", "max_tokens", "legacy_repeats", "decode_eos", "passes", "runs_per_pass"):
        config[k] = field(settings, k)
    return config


def matched_workloads(record: dict, require_control: bool = False) -> dict:
    identities = {}
    for model in record["models"]:
        for section, rows, key in (("decode", model.get("decode", []), "tok_s"),
                                   ("prefill", model.get("ttft", {}).get("legacy", []), "prefill_tok_s")):
            for row in rows:
                cell = model["id"], section, row["repeats"]
                hashes = row.get("prompt_sha256", {})
                engines = ("nuvec", "mlx_lm", "baseline") if require_control else ("nuvec", "mlx_lm")
                try:
                    if len({hash_field(hashes, e) for e in engines}) != 1:
                        raise ValueError("prompt_sha256 mismatch between engines")
                    lengths = [field(row["prompt_tokens"], e) for e in engines]
                    if len(set(lengths)) != 1 or lengths[0] < 1:
                        raise ValueError("prompt_tokens mismatch between engines")
                    pair = row[key]
                    if any(field(pair[e], "unit") != "tok/s" for e in engines):
                        raise ValueError("invalid unit")
                    minimum = record["settings"]["passes"] * record["settings"]["runs_per_pass"]
                    for engine in engines:
                        values = pair[engine]["samples"]
                        if len(values) < minimum or any(v <= 0 or not math.isfinite(v) for v in values):
                            raise ValueError(f"{engine}: invalid samples for sampling budget")
                        if statistics.median(values) != pair[engine]["median"]:
                            raise ValueError(f"{engine}: median differs from samples")
                    a, b = (pair[e]["median"] for e in ("nuvec", "mlx_lm"))
                    if round(a / b, 4) != pair["ratio"]:
                        raise ValueError("ratio disagrees with median samples")
                    identities[cell] = {"snapshot": field(model, "snapshot"), "prompt_tokens": lengths[0],
                                        "prompt_sha256": hashes["nuvec"]}
                except (KeyError, TypeError, ValueError, statistics.StatisticsError) as error:
                    raise ValueError(f"{cell}: {error}") from error
    return identities


def same_fields(base: dict, candidate: dict, context: str):
    for key, value in base.items():
        if value != candidate[key]:
            raise ValueError(f"{context}: different {key}")


def compare(base: Path, candidate: Path, max_drop: float) -> int:
    try:
        if not math.isfinite(max_drop) or not 0 <= max_drop < 1:
            raise ValueError("max-drop must be in [0, 1)")
        previous, current = (json.loads(p.read_bytes()) for p in (base, candidate))
        b, c = cells(previous), cells(current)
        if not b or set(b) != set(c):
            raise ValueError("records have missing, disjoint or invalid comparison cells")
        same_fields(configuration(previous), configuration(current), "workload")
        def roster(report):
            return sorted((m["id"], m.get("snapshot"), m.get("status")) for m in report["models"])
        if roster(previous) != roster(current):
            raise ValueError("model roster, snapshot or completion status differs")
        left, right = matched_workloads(previous), matched_workloads(current)
        for key in left:
            same_fields(left[key], right[key], str(key))
    except (OSError, TypeError, KeyError, ValueError, AttributeError, ArithmeticError) as error:
        print(error, file=sys.stderr)
        return 1
    print("Matched decode and legacy prefill cells, nuvec / mlx-lm median throughput")
    for model in current["models"]:
        if model.get("status") != "ok":
            print(f"{model['id']}: {model.get('status')}, {model.get('reason', 'incomplete')}")
    print("| model | metric | repeats | base | candidate | change |")
    print("|---|---|---:|---:|---:|---:|")
    dropped = []
    for key in sorted(set(b) & set(c)):
        change = c[key] / b[key] - 1
        flag = " ✗" if change < -max_drop else ""
        if flag:
            dropped.append(key)
        print(f"| {key[0].split('/')[-1]} | {key[1]} | {key[2]} | {b[key]:.2f}× | "
              f"{c[key]:.2f}× | {change:+.1%}{flag} |")
    if dropped:
        print(f"\n✗ {len(dropped)} cells fell by more than {max_drop:.0%}")
        return 1
    print(f"\n✓ no cell fell by more than {max_drop:.0%}")
    return 0


def tagged_file(root: Path, sha: str, path: str) -> bytes:
    result = subprocess.run(["git", "show", f"{sha}:{path}"], cwd=root, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"release {sha} lacks qualification input {path}")
    return result.stdout


def require_release(record: dict, numerics: dict, tag: str, baseline: str, root: Path = ROOT):
    env, control = record["environment"], record["settings"]["regression_baseline"]
    candidate_sha, baseline_sha = release_commit(tag, root), release_commit(baseline, root)
    if candidate_sha == baseline_sha or subprocess.run(
        ["git", "merge-base", "--is-ancestor", baseline_sha, candidate_sha], cwd=root, check=False,
    ).returncode:
        raise ValueError(f"candidate {tag} and baseline {baseline} must be distinct ordered releases")
    for run in (env, numerics.get("environment", {})):
        build = field(run, "nuvec")
        if (build.get("dirty") is not False or build.get("commit") != candidate_sha
                or build.get("version") != tag[1:]):
            raise ValueError(f"{tag}: expected clean candidate {candidate_sha}, got {build}")
    if not (control.get("ref") == baseline and control.get("commit") == baseline_sha):
        raise ValueError(f"expected measured baseline {baseline} at {baseline_sha}")
    field(control, "rust")
    hash_field(control, "binary_sha256")
    hash_field(env["nuvec"], "binary_sha256")
    configuration(record)
    expected_quick = {"decode", "ttft", "memory", "load", "concurrency"}
    if not expected_quick <= set(record["sections"]):
        raise ValueError("missing required quick sections")
    regression_error = None
    try:
        require_quick(record, baseline)
    except CandidateRegression as error:
        # Validate the evidence before reporting either independent performance verdict.
        regression_error = str(error)
    counts = [len(list(baseline_cells(m))) for m in record["models"]]
    if counts != [10] * 4:
        raise ValueError(f"expected exactly ten regression cells per checkpoint, got {counts}")
    cells(record)
    matched_workloads(record, require_control=True)
    if record["settings"]["gates"] != {"gate": 0.98, "goal": 1.0}:
        raise ValueError("expected published MLX targets")
    for model in record["models"]:
        if {row["repeats"] for row in model["ttft"]["legacy"]} != set(REPEATS):
            raise ValueError(f"{model['id']}: incomplete legacy-prefill cohort")
        for key, pair in pairs_of(model):
            if pair["ratio"] is None:
                continue
            ours, reference = (statistics.median(pair[side]["samples"]) for side in ("nuvec", "mlx_lm"))
            r = (ours / reference if key in ("decode", "prefill_legacy") or key.startswith(
                ("concurrency_", "speculative_")) else reference / ours)
            gated = key != "memory" and not key.startswith("speculative_")
            if (pair["ratio"] != round(r, 4)
                    or (gated and pair.get("gate_pass") is not (r >= 0.98))
                    or (gated and pair.get("goal_pass") is not (r >= 1.0))):
                raise ValueError(f"{model['id']}: inconsistent MLX ratio for {key}")
    if record["summary"] != summary(record["models"], control["threshold"]):
        raise ValueError("reported summary differs from measured cells")

    if (numerics.get("mode") != "full" or numerics.get("status") != "passed"
            or numerics.get("fixture_rows") != 336):
        raise ValueError("expected complete passing numerical qualification with all 336 fixture rows")
    replay = tagged_file(root, candidate_sha, "crates/nuvec-lm/examples/greedy_parity.rs")
    if hashlib.sha256(replay).hexdigest() != numerics.get("replay_source_sha256"):
        raise ValueError("greedy replay source digest differs from release")
    fixture = tagged_file(root, candidate_sha, "crates/nuvec-core/tests/fixtures/elementwise.txt")
    if hashlib.sha256(fixture).hexdigest() != numerics.get("fixture_sha256"):
        raise ValueError("numerical fixture digest differs from release")
    for name in ("qualify_mlx.py", "greedy_reference.py", "elementwise_fixtures.py",
                 "bench_parity.py", "release_evidence.py"):
        hash_field(field(numerics, "driver_sha256"), name)
    other = numerics["environment"]
    for key in ("machine", "chip", "cpu_cores", "gpu_cores", "memory_bytes", "macos",
                "sdk", "rust", "mlx", "mlx_lm"):
        if field(env, key) != field(other, key):
            raise ValueError(f"numerical and performance reports disagree on {key}")
    machine = numerics["machine"]
    if (not machine.get("architecture", "").startswith("applegpu") or machine["chip"] != env["chip"]
            or machine["macos"] != env["macos"]["version"]):
        raise ValueError("numerics require the same physical Apple GPU configuration")
    pinned = tagged_file(root, candidate_sha, "scripts/qualify_mlx.py").decode()
    for key, package in (("mlx", "mlx"), ("mlx_lm", "mlx-lm")):
        if numerics[key] != env[key] or f'"{package}=={env[key]}"' not in pinned:
            raise ValueError(f"oracle {package} differs from release pin")
    greedy = numerics.get("greedy", [])
    models = {m["id"]: m["snapshot"] for m in record["models"]}
    if sorted(row["model"] for row in greedy) != sorted(QUICK_MODELS[:2]):
        raise ValueError("numerical replay requires the two fixed Qwen snapshots")
    for row in greedy:
        model = row["model"]
        corpus = tagged_file(root, candidate_sha, f"scripts/fixtures/qualification/{model.split('/')[-1]}.json")
        cases = json.loads(corpus)
        expected = [len(c["prompt"]) for c in cases["cases"]]
        if (row["snapshot"] != models[model] or row["snapshot"] != cases["snapshot"]
                or row["corpus_sha256"] != hashlib.sha256(corpus).hexdigest()
                or len(expected) != 8 or [c["prompt_tokens"] for c in row["cases"]] != expected
                or any(c["matched_tokens"] != 256 or c["status"] != "pass" for c in row["cases"])):
            raise ValueError(f"incomplete numerical evidence for {model}")
    if regression_error:
        raise CandidateRegression(f"{regression_error}\nMLX cells below 0.98x: {record['summary']['below_gate']}")


def publish(record: dict, numerics: dict, tag: str, directory: Path = BENCH) -> None:
    version = tag[1:]
    perf, sha = archive_report(record, directory / version)
    numeric, nsha = archive_report(numerics, directory / version / "numerics")
    entry = {"kind": "verified-quick", "tier": "quick", "machine": machine_slug(record["environment"]),
             "commit": record["environment"]["nuvec"]["commit"],
             "control_commit": record["settings"]["regression_baseline"]["commit"],
             "path": str(perf.relative_to(directory)), "sha256": sha,
             "numerics": str(numeric.relative_to(directory)), "numerics_sha256": nsha}
    add_to_index(version, entry, directory)


def check_paired_source(record: dict, source: Path) -> None:
    """Bind the diagnostic to the untouched release evidence."""
    raw = source.read_bytes()
    if hash_field(record, "source") != hashlib.sha256(raw).hexdigest():
        raise ValueError("wrong source record")
    base = json.loads(raw)
    model, = [m for m in base["models"] if m["id"] == PAIR_MODEL]
    cell, = [c for c in model["decode"] if c["repeats"] == 160]
    env = base["environment"]
    probe = hash_field(record, "probe_binary_sha256")
    if (probe != hash_field(env, "probe_binary_sha256")
            or probe in (hash_field(env, "probe_sha256"), hash_field(env["nuvec"], "binary_sha256"))
            or base["settings"]["max_tokens"] != MAX_TOKENS or base["settings"]["decode_eos"] != "ignored"
            or model["snapshot"] != record["revision"] or cell["tok_s"] != record["original"]
            or base["environment"]["nuvec"] != record["nuvec"]
            or any(cell["prompt_sha256"][k] != record["prompt"]
                   or cell["prompt_tokens"][k] != record["prompt_tokens"] for k in ("nuvec", "mlx_lm"))):
        raise ValueError("diagnostic differs from the original workload")
    for key in ("machine", "chip", "macos", "mlx", "mlx_lm", "python"):
        if record["environment"][key] != base["environment"][key]:
            raise ValueError(f"{key} differs from original record")


def paired_verdict(record: dict) -> dict:
    """Classify two complete paired sessions independently of the release gates."""
    def require(ok, reason):
        if not ok:
            raise ValueError(reason)

    medians = []
    try:
        legacy = record["schema"] == "nuvec-qwen-decode-replay-v1"
        affected = set()
        require((legacy or record["schema"] == "nuvec-qwen-decode-replay-v2") and record["floor"] == 0.98,
                "unexpected schema or floor")
        require(record["model"] == PAIR_MODEL and record["phase"] == "warm"
                and record["precision"] == "4bit", "wrong workload")
        require(re.fullmatch(r"[a-f0-9]{40}", record["revision"]), "invalid model revision")
        require(type(record["prompt_tokens"]) is int and record["prompt_tokens"] > 0,
                "invalid prompt length")
        require(type(record["original"]["gate_pass"]) is bool, "missing original verdict")
        hash_field(record, "source")
        hash_field(record, "driver")
        hash_field(record, "probe_binary_sha256")
        prompt = hash_field(record, "prompt")
        hashes = {k: hash_field(record["artifacts"], k) for k in "AB"}
        require(hashes["B"] == hash_field(record["nuvec"], "binary_sha256"), "wrong nuvec binary")
        require(hashes["A"] != hashes["B"], "identical engine identities")
        require(len(record["sessions"]) == 2, "expected two sessions")
        for number, session in enumerate(record["sessions"], 1):
            require(len(session) == len(PAIR_ORDER), "expected six pairs")
            ratios = []
            for pair, order in zip(session, PAIR_ORDER):
                require(pair["order"] == order and len(pair["samples"]) == 2, "invalid order or count")
                require(pair["before"] == pair["after"] == "ac", "power changed or unknown")
                rates = {}
                for key, row in zip(order, pair["samples"]):
                    if legacy:
                        require("compilers" not in row, "unexpected compiler field on v1")
                    else:
                        flags = row["compilers"]
                        require(isinstance(flags, list) and len(flags) == 2 and
                                all(v in ("clear", "detected", "unknown") for v in flags),
                                "invalid compiler observations")
                        if flags != ["clear", "clear"]:
                            affected.add(number)
                    require(row["engine"] == key and row["artifact"] == hashes[key], "artifact mismatch")
                    require(row["prompt"] == prompt and row["prompt_tokens"] == record["prompt_tokens"]
                            and row["tokens"] == MAX_TOKENS and row["repeats"] == 160,
                            "input or token count mismatch")
                    for name in ("decode", "decode_s", "rss_bytes", "peak_bytes"):
                        x = row[name]
                        require(type(x) in (float, int) and math.isfinite(x) and x > 0, f"invalid {name}")
                    require(math.isclose(row["decode"] * row["decode_s"], MAX_TOKENS - 1,
                                         rel_tol=0.001), "inconsistent decode time")
                    rates[key] = row["decode"]
                ratio = rates["B"] / rates["A"]
                require(math.isfinite(ratio) and ratio > 0, "invalid ratio")
                ratios.append(ratio)
            medians.append(statistics.median(ratios))
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        return {"status": "inconclusive", "reason": str(error)}
    if affected:
        return {"status": "inconclusive", "medians": medians, "affected_sessions": sorted(affected),
                "reason": "compiler activity detected or unknown at a worker boundary"}
    misses = sum(value < record["floor"] for value in medians)
    return {"status": ("stable", "inconclusive", "repeated_miss")[misses],
            "medians": medians, "compilers": "unobserved" if legacy else "clear_at_boundaries"}


CLASSIFIER = {
    "model": "8b01e018af0589129b25956078fb4134c7dde67b6a0ef02116154a6812a1c410",
    "fixture": "68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2",
    "model_bytes": 3864,
    "layout": "f32[batch,64]/u4-group64/f32[batch,10]",
    "warmups": 5,
    "boundary": "input-ready-to-host-scores",
}


def read_classifier(path):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate key")
        return dict(items)

    if not path.is_file():
        raise FileNotFoundError("missing local record")
    with path.open("rb") as stream:
        if stream.seek(0, 2) > 1048576:
            raise ValueError("summary exceeds 1 MiB")
        stream.seek(0)
        raw = stream.read(1048576)
    try:
        return json.loads(raw, object_pairs_hook=unique)
    except RecursionError as exc:
        raise ValueError("nested summary") from exc


def classifier_run(r, reverse):
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def positive(n):
        return type(n) is int and 0 < n <= 10**15

    require(isinstance(r, dict), "expected an object")
    for key, value in CLASSIFIER.items():
        require(type(r[key]) is type(value) and r[key] == value, key)
    batch, route = r["batch"], r["route"]
    require(positive(batch) and batch in (1, 1797), "batch")
    require(route in ("cpu", "metal", "wasm", "webgpu"), "route")
    require(r["reverse"] is reverse, "run order")
    schedule = r.get("schedule", "alternating")
    require(schedule in ("alternating", "blocked"), "schedule")
    identity = [batch, route, field(r, "host"), field(r, "runtime")]
    require(all(type(s) is str and s.strip() for s in identity[2:]), "host or runtime")
    if "missing" in r:
        require(
            r["missing"] is True and not any(k in r for k in ("A", "B", "samples")),
            "conflicting evidence",
        )
        return None
    blocked = False
    metrics = {}
    for role in "AB":
        p = r[role]
        identity.extend(
            (field(p, "version"), hash_field(p, "build"), field(p, "adapter"))
        )
        require(p["backend"] == route and p["adapter"] == r["A"]["adapter"], "device")
        require(positive(p["first_ns"]) and positive(p["load_ns"]), "startup")
        require(
            isinstance(p["peaks"], list)
            and len(p["peaks"]) == 2
            and all(map(positive, p["peaks"])),
            "peak bytes",
        )
        maps = p["maps"]
        require(type(maps) is list and all(map(positive, maps)), "map sizes")
        if route == "webgpu":
            require(
                len(maps) >= 2 and maps[0] == 132 and maps[-1] == 4 * (10 * batch + 32),
                "score map",
            )
            blocked |= len(maps) > 2
        else:
            require(not maps, "unexpected GPU map")
        require(positive(p["readbacks"]), "readback")
        blocked |= p["readbacks"] > 1
        metrics[role] = {
            k: p[k] for k in ("load_ns", "first_ns", "peaks", "maps", "readbacks")
        }
    require(all(type(s) is str and s.strip() for s in identity[1:]), "identity")
    require(type(r["samples"]) is list and len(r["samples"]) == 60, "incomplete pairs")
    times = {"A": [], "B": []}
    orders = ["AB", "BA"] * 15 if schedule == "alternating" else ["AB"] * 15 + ["BA"] * 15
    if reverse:
        orders.reverse()
    for j, row in enumerate(r["samples"]):
        require(type(row) is list and len(row) == 6, "sample fields")
        i, role, ns, count, matches, error = row
        order = orders[j // 2]
        require(type(i) is int and i == j // 2 and role == order[j % 2], "pair order")
        require(positive(ns), "duration")
        require(
            positive(count)
            and count == 10 * batch
            and positive(matches)
            and matches == batch,
            "checked output",
        )
        require(type(error) in (float, int) and 0 <= error <= 2e-5, "score error")
        times[role].append(ns)
    for role, values in times.items():
        metrics[role].update(
            p50_ns=statistics.median(values), p95_ns=sorted(values)[28]
        )
    ratios = [b / a for a, b in zip(times["A"], times["B"])]
    ab, ba = (
        statistics.median(ratio for order, ratio in zip(orders, ratios) if order == key)
        for key in ("AB", "BA")
    )
    metrics.update(
        AB=ab,
        BA=ba,
        order_gap=abs(ab - ba),
        median=statistics.median(ratios),
        spread=max(ratios) - min(ratios),
    )
    return identity, blocked, metrics


def classifier_verdict(records):
    """Compare one route and batch, including a reversed repeat when needed."""
    try:
        if not 1 <= len(records) <= 2:
            raise ValueError("expected one run and optional repeat")
        runs = [classifier_run(r, bool(i)) for i, r in enumerate(records)]
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return {"status": "invalid", "reason": str(exc)}
    schedule = records[0].get("schedule", "alternating")
    if schedule != records[-1].get("schedule", "alternating"):
        return {"status": "inconclusive", "reason": "repeat schedule changed"}
    if runs[0] is None:
        return {"status": "missing", "schedule": schedule}
    if runs[-1] is None:
        # A transfer violation is conclusive even if the timing repeat cannot run.
        return {
            "status": "regression" if runs[0][1] else "inconclusive",
            "reason": "device unavailable during repeat",
            "schedule": schedule,
            "route": records[0]["route"],
            "batch": records[0]["batch"],
            "runs": [runs[0][2]],
        }
    if runs[0][0] != runs[-1][0]:
        return {"status": "inconclusive", "reason": "repeat identity changed"}
    metrics = [run[2] for run in runs]
    if any(run[1] for run in runs):
        status = "regression"
    elif records[0]["A"]["build"] == records[0]["B"]["build"]:
        # An unchanged binary cannot demonstrate an improvement or regression.
        stable = all(
            1 / 1.03 <= m[k] <= 1.03 for m in metrics for k in ("AB", "BA", "median")
        )
        status = "pass" if stable else "inconclusive"
    elif any((m["AB"] > 1.03) != (m["BA"] > 1.03) for m in metrics):
        status = "inconclusive"
    elif all(m["median"] > 1.03 for m in metrics):
        status = "regression" if len(runs) == 2 else "repeat"
    elif any(max(m["median"], m["AB"], m["BA"]) > 1.03 for m in metrics):
        status = "inconclusive"
    else:
        status = "pass"
    return {
        "status": status,
        "route": records[0]["route"],
        "batch": records[0]["batch"],
        "model_bytes": CLASSIFIER["model_bytes"],
        "schedule": schedule,
        "calibration": records[0]["A"]["build"] == records[0]["B"]["build"],
        "runs": metrics,
    }


def main() -> int:
    if sys.argv[1:2] == ["--classifier"]:
        parser = argparse.ArgumentParser(description=classifier_verdict.__doc__)
        parser.add_argument("run", type=Path)
        parser.add_argument("repeat", type=Path, nargs="?")
        args = parser.parse_args(sys.argv[2:])
        try:
            result = classifier_verdict(
                [read_classifier(p) for p in (args.run, args.repeat) if p]
            )
        except OSError:
            result = {
                "status": "inconclusive",
                "reason": "missing or unreadable local evidence",
            }
        except ValueError as exc:
            result = {"status": "invalid", "reason": str(exc)}
        print(json.dumps(result))
        return 0 if result["status"] == "pass" else 1
    if sys.argv[1:2] == ["--paired"]:
        parser = argparse.ArgumentParser(description=paired_verdict.__doc__)
        parser.add_argument("source", type=Path)
        parser.add_argument("record", type=Path)
        options = parser.parse_args(sys.argv[2:])
        try:
            record = json.loads(options.record.read_bytes())
            check_paired_source(record, options.source)
            result = paired_verdict(record)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            result = {"status": "inconclusive", "reason": str(exc)}
        print(json.dumps(result))
        return 0 if result["status"] == "stable" else 1
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "CANDIDATE"))
    ap.add_argument("--max-drop", type=float, default=0.02)
    gates = ap.add_mutually_exclusive_group()
    gates.add_argument("--require-smoke", metavar="BASELINE", help="verify one complete smoke record offline")
    gates.add_argument("--require-quick", metavar="BASELINE", help="require a complete quick release gate")
    ap.add_argument("--release-tag", help="verify the exact clean release and its numerical report")
    ap.add_argument("--numerics", type=Path, help="full numerical qualification report")
    ap.add_argument("--publish", action="store_true", help="index a verified release pair locally")
    args = ap.parse_args()
    if (args.release_tag or args.numerics or args.publish) and not (
            args.release_tag and args.numerics and args.require_quick and len(args.paths) == 1 and not args.compare):
        ap.error("release verification needs --release-tag TAG --numerics REPORT --require-quick BASE RECORD")
    if args.require_smoke is not None and (not args.require_smoke or len(args.paths) != 1 or args.compare):
        ap.error("--require-smoke needs one baseline and one record")
    if args.compare:
        return compare(*args.compare, args.max_drop)
    paths = args.paths or sorted(BENCH.rglob("*.json"))
    if validate(paths):
        return 1
    if args.require_quick or args.require_smoke:
        if not args.paths:
            ap.error("--require-quick needs a record path")
        for path in paths:
            try:
                record = json.loads(path.read_bytes())
                if args.require_smoke:
                    require_smoke_record(record, args.require_smoke)
                    print(f"{path}: 8 smoke comparisons passed against {args.require_smoke}")
                elif args.release_tag:
                    numerics = json.loads(args.numerics.read_bytes())
                    require_release(record, numerics, args.release_tag, args.require_quick)
                    if args.publish:
                        publish(record, numerics, args.release_tag)
                    print(f"{args.release_tag}: 40 regression cells, 336 fixture rows, 16 greedy prompts")
                    print(f"MLX cells below 0.98x: {record['summary']['below_gate']}")
                else:
                    require_quick(record, args.require_quick)
            except CandidateRegression as error:
                print(f"{path}: {error}", file=sys.stderr)
                return 4
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
                print(f"{path}: {error}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
