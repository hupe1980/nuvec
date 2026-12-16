"""Plan power, verify controls and replay paired Rust answers. No model execution or recipe recommendation."""

import argparse
import hashlib
import itertools
import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from adapter_examples import examples


def exact(wins, losses):
    """Two-sided sign test conditional on the number of discordant pairs."""
    n = wins + losses
    return min(1, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def binomial(n, k, p):
    if p == 1:
        return float(k == n)
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def power(n, discordance):
    """Unconditional per-comparison power at a ten-point gain and alpha .025."""
    if not 1 <= n <= 1000 or not 0.1 <= discordance <= 1:
        raise ValueError("use 1–1000 tasks and discordance in [0.1, 1]")
    p = (1 + 0.1 / discordance) / 2
    total = 0.0
    for m in range(7, n + 1):
        # Both tails together must have null probability strictly below 1/40.
        tail = 0
        rejection = 0.0
        for k in range(m // 2 + 1):
            tail += math.comb(m, k)
            if 80 * tail >= 2**m:
                break
            rejection += binomial(m, k, p) + binomial(m, m - k, p)
        total += binomial(n, m, discordance) * rejection
    return total


ARMS = ("base", "source", "task")


def unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON field")
    return record


def read_pinned(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"{path.name} digest differs")
    return json.loads(raw, object_pairs_hook=unique_fields)


def normalized(text):
    return " ".join(text.casefold().split())


def prepare(manifest, training, vectors):
    """Validate all inputs before passing any signature or answer to the scorer."""
    import rust_completion_quality as scorer
    from heldout_adapter import require

    require(
        manifest["scorer_sha256"]
        == hashlib.sha256(Path(scorer.__file__).read_bytes()).hexdigest(),
        "scorer digest differs",
    )
    cases = manifest["cases"]
    require(isinstance(training, list) and training, "missing training inventory")
    require(
        isinstance(cases, list) and 60 <= len(cases) <= 1000, "expected 60–1000 cases"
    )
    require(isinstance(vectors, dict), "expected vector map")
    families = Counter()
    seen = {key: set() for key in ("id", "group", "requirement")}
    public_vectors = set()
    for key, example in examples().items():
        public_vectors.add(frozenset(map(tuple, example["vectors"])))
        seen["id"].add(normalized(key))
        seen["requirement"].add(normalized(example["requirement"]))
    for row in scorer.cohort()["cases"]:
        seen["id"].add(normalized(row["id"]))
        seen["requirement"].add(normalized(row["requirement"]))
    for index, row in enumerate(itertools.chain(training, cases)):
        for field in ("id", "group", "requirement", "author", "license", "source"):
            require(
                isinstance(row[field], str) and row[field].strip(), f"missing {field}"
            )
        for key, values in seen.items():
            value = normalized(row[key])
            if key != "group" or index >= len(training):
                require(value not in values, f"duplicate or overlapping {key}")
            values.add(value)
    tasks = {}
    for case in cases:
        key = case["id"]
        family = case["family"]
        require(isinstance(family, str) and family.strip(), "missing family")
        families[normalized(family)] += 1
        args = case["arguments"]
        require(
            isinstance(args, list)
            and 1 <= len(args) <= 16
            and all(
                isinstance(a, str)
                and re.fullmatch("[a-z][a-z0-9_]{0,63}", a)
                and a not in scorer.WORDS
                for a in args
            )
            and len(set(args)) == len(args),
            "invalid argument names",
        )
        rows = vectors[key]
        require(
            isinstance(rows, list)
            and 1 <= len(rows) <= 256
            and all(
                isinstance(row, list)
                and len(row) == len(args) + 1
                and all(type(n) is int and 0 <= n <= scorer.U64_MAX for n in row)
                for row in rows
            ),
            "invalid private vectors",
        )
        require(
            len({tuple(row[:-1]) for row in rows}) == len(rows),
            "duplicate vector input",
        )
        require(
            all(
                isinstance(case[k], str) and scorer.expression(case[k], case)
                for k in ("control", "wrong")
            ),
            "invalid control",
        )
        require(
            frozenset(map(tuple, rows)) not in public_vectors, "reused public vectors"
        )
        tasks[key] = dict(case, vectors=rows)
    require(set(tasks) == set(vectors), "unexpected private vectors")
    require(
        len(families) >= 6 and min(families.values()) >= 8,
        "insufficient family coverage",
    )
    return tasks


def outcome(text, task):
    import rust_completion_quality as scorer

    if not isinstance(text, str):
        raise TypeError("expected answer text")
    if not text.strip():
        return "empty"
    with tempfile.TemporaryDirectory(prefix="nuvec-rescore-") as work:
        try:
            status = scorer.score(text, task, Path(work))["status"]
        except subprocess.TimeoutExpired:
            return "timeout"
    return {"compile-error": "unsupported", "pass": "correct"}.get(status, status)


def controls(tasks):
    for key, task in tasks.items():
        for field, expected in (("control", "correct"), ("wrong", "wrong-result")):
            try:
                actual = outcome(task[field], task)
            except FileNotFoundError as error:
                if error.filename not in {"rustc", "node"}:
                    raise
                raise RuntimeError(
                    f"Missing {error.filename}. Install Rust and Node.js and check PATH."
                ) from error
            if actual != expected:
                hint = (
                    " Check Rust and run rustup target add wasm32-unknown-unknown."
                    if actual == "unsupported"
                    else ""
                )
                raise ValueError(
                    f"failed scorer controls for {key} ({field}): {actual}.{hint}"
                )


def self_test():
    tasks = examples()
    controls(tasks)
    return {
        "scope": "public-regression",
        "cases": len(tasks),
        "families": Counter(t["family"] for t in tasks.values()),
        "vectors": sum(len(t["vectors"]) for t in tasks.values()),
        "controls": "passed",
    }


def replay(tasks, observations):
    expected = set(itertools.product(tasks, ARMS))
    for answer in observations:
        pair = answer["id"], answer["arm"]
        if pair not in expected:
            raise ValueError("duplicate or unknown observation")
        expected.remove(pair)
    if expected:
        raise ValueError("missing observations")
    rows = {k: {"id": k, "family": normalized(v["family"])} for k, v in tasks.items()}
    totals = {arm: Counter() for arm in ARMS}
    for answer in observations:
        key, arm = answer["id"], answer["arm"]
        status = outcome(answer["text"], tasks[key])
        if status != answer["status"]:
            raise ValueError(f"score differs for {key} ({arm})")
        totals[arm][status] += 1
        rows[key][arm] = status == "correct"
    return {"outcomes": totals, "comparisons": compare(list(rows.values()))}


def audit(args):
    manifest = read_pinned(args.manifest, args.sha256)
    tasks = prepare(
        manifest,
        read_pinned(args.training, manifest["training_sha256"]),
        read_pinned(args.vectors, manifest["vectors_sha256"]),
    )
    if args.command == "preflight":
        prior = pilot_record()
        for key in ("id", "requirement"):
            seen = {normalized(row[key]) for row in prior["rows"]}
            if any(normalized(row[key]) in seen for row in manifest["cases"]):
                raise ValueError(f"public pilot {key} reused in new evaluation")
    if args.command == "check":
        answers = read_pinned(args.answers, args.answers_sha256)
        if answers["manifest_sha256"] != args.sha256:
            raise ValueError("answers belong to a different cohort")
    controls(tasks)
    if args.command == "check":
        return replay(tasks, answers["observations"])
    return {"manifest_sha256": args.sha256, "cases": len(tasks), "controls": "passed"}


def verified_counts(path, digest):
    """Check the frozen scored table before reporting any paired counts."""
    data = read_pinned(path, digest)
    from rust_completion_quality import cohort

    legacy = {row["id"] for row in cohort()["cases"]}
    if not isinstance(data["excluded"], list) or not all(
        isinstance(k, str) for k in data["excluded"]
    ):
        raise ValueError("expected a list of excluded IDs")
    return compare(data["rows"], legacy.union(data["excluded"]))


def pilot_record():
    path = (
        Path(__file__).resolve().parents[1]
        / "site/static/experiments/moe-adapter-transfer-pilot-m4-pro.json"
    )
    return read_pinned(
        path, "7ae88285d74ce65664900d223465ad8565c3d262d76517a1e2a27481682e22fb"
    )


def pilot():
    """Recount public first attempts without loading weights or private vectors."""
    data = pilot_record()
    rows = data["rows"]
    for row in rows:
        for arm in ARMS:
            if row[arm] != (row["status"][arm] == "correct"):
                raise ValueError("pilot outcome differs from the paired table")
    counts = {arm: Counter(row["status"][arm] for row in rows) for arm in ARMS}
    pairs = compare(rows, data["excluded"])
    if counts != data["outcomes"] or pairs != data["comparisons"]:
        raise ValueError("pilot totals differ from the paired table")
    return {
        "scope": data["scope"],
        "cases": len(rows),
        "outcomes": counts,
        "task_vs_control": {
            name: {
                key: pair[key]
                for key in ("wins", "losses", "ties", "gain", "adjusted_p")
            }
            for name, pair in pairs.items()
        },
    }


def compare(rows, excluded=()):
    """Audit already scored paired booleans. Missing outcomes invalidate the table."""
    if not 2 <= len(rows) <= 1000 or any(
        not isinstance(row["id"], str)
        or not row["id"].strip()
        or type(row["family"]) not in (int, str)
        or not str(row["family"]).strip()
        for row in rows
    ):
        raise ValueError("invalid cohort size, identifier or family")
    ids = {normalized(row["id"]) for row in rows}
    rows = [dict(row, family=normalized(str(row["family"]))) for row in rows]
    families = {row["family"] for row in rows}
    if (
        len(ids) != len(rows)
        or ids.intersection(examples())
        or ids.intersection(map(normalized, excluded))
        or len(families) < 2
    ):
        raise ValueError("duplicate, overlapping or ungrouped observations")
    if any(
        type(row.get(arm)) is not bool
        for row in rows
        for arm in ("task", "base", "source")
    ):
        raise ValueError("expected one scored outcome per arm")
    result = {}
    for control in ("base", "source"):
        delta = [r["task"] - r[control] for r in rows]
        wins, losses = delta.count(1), delta.count(-1)
        counts = {family: {"wins": 0, "losses": 0, "ties": 0} for family in families}
        for change, row in zip(delta, rows):
            counts[row["family"]][("losses", "ties", "wins")[change + 1]] += 1
        sensitivity = {
            family: (wins - losses - c["wins"] + c["losses"])
            / (len(rows) - sum(c.values()))
            for family, c in counts.items()
        }
        result[control] = {
            "wins": wins,
            "losses": losses,
            "ties": len(rows) - wins - losses,
            "gain": sum(delta) / len(rows),
            "p": exact(wins, losses),
            "families": counts,
            "excluding_family": sensitivity,
            "min_excluding_family": min(sensitivity.values()),
        }
    low, high = sorted(result.values(), key=lambda item: item["p"])
    low["adjusted_p"] = min(1, 2 * low["p"])
    high["adjusted_p"] = max(low["adjusted_p"], high["p"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    modes.add_parser(
        "self-test", help="verify public Rust controls without weights or training data"
    )
    modes.add_parser("pilot", help="recount the 60-task exploratory study offline")
    modes.add_parser("power").add_argument("n", type=int)
    counts = modes.add_parser("counts")
    counts.add_argument("table", type=Path)
    counts.add_argument("--sha256", required=True)
    for mode in ("preflight", "check"):
        cmd = modes.add_parser(mode)
        cmd.add_argument("manifest", type=Path)
        cmd.add_argument("--sha256", required=True)
        cmd.add_argument("--training", required=True, type=Path)
        cmd.add_argument("--vectors", required=True, type=Path)
        if mode == "check":
            cmd.add_argument("--answers", required=True, type=Path)
            cmd.add_argument("--answers-sha256", required=True)
    args = parser.parse_args()
    try:
        if args.command == "self-test":
            print(json.dumps(self_test(), indent=2))
        elif args.command == "pilot":
            print(json.dumps(pilot(), indent=2))
        elif args.command == "power":
            print(json.dumps({d: power(args.n, d) for d in (0.1, 0.2, 0.3, 0.5)}))
        elif args.command == "counts":
            print(json.dumps(verified_counts(args.table, args.sha256), indent=2))
        else:
            print(json.dumps(audit(args), indent=2, sort_keys=True))
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        parser.error(str(error))
