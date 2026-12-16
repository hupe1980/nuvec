"""Normalize a local Nsight Systems SQLite export or replay six independent pairs."""

import argparse
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import chronos_evidence as ev

HOST = {"prepare", "graph", "submit", "wait", "transfer", "export", "other"}
DEVICE = {"projection", "packing", "attention", "pointwise", "transfer", "other"}
MAX_EVENTS = 10000


def partition(rows, duration, host):
    events = []
    ids = set()
    for i, (start, end, category, cid) in enumerate(rows):
        if not (
            type(start) == type(end) == type(cid) == int
            and 0 <= start < end <= duration
            and category in (HOST if host else DEVICE)
            and cid >= 0
        ):
            raise ValueError("invalid timeline interval")
        if cid:
            if cid in ids or (host and category != "submit"):
                raise ValueError("duplicate or invalid launch")
            ids.add(cid)
        elif not host and category != "transfer":
            raise ValueError("missing launch ID")
        events.extend([(start, 1, i), (end, 0, i)])
    active = {}
    times = Counter()
    last = 0
    for t, opening, i in sorted(events):
        if t > last and active:
            if host or len(active) == 1:
                category = rows[next(reversed(active))][2]
            else:
                category = "other"
            times[category] += t - last
        last = t
        if opening:
            active[i] = True
        else:
            del active[i]
    if host and sum(times.values()) < duration:
        times["other"] += duration - sum(times.values())
    return times, ids


def account(data, run_id, launches):
    duration = data["duration"]
    if (
        data["run_id"] != run_id
        or type(duration) != int
        or not 0 < duration < 2**63
        or len(data["host"]) + len(data["device"]) > MAX_EVENTS
    ):
        raise ValueError("stale or invalid capture")
    host, submitted = partition(data["host"], duration, True)
    device, seen = partition(data["device"], duration, False)
    if not seen or seen != submitted or len(seen) != launches:
        raise ValueError("unmatched launches")
    busy = sum(device.values())
    return {
        "host": host,
        "device": device,
        "idle": duration - busy,
        "qualified": device["other"] * 20 <= busy,
    }


def kernel(name):
    if name.endswith("sgemm"):
        return "projection"
    if name.startswith("nuvec_copy"):
        return "packing"
    if name == "attention64":
        return "attention"
    if name.startswith(
        ("nuvec_add_", "nuvec_mul_", "nuvec_exp_", "nuvec_maximum_", "nuvec_rms")
    ):
        return "pointwise"
    return "other"


def normalize(db, out):
    """Only open a trusted, locally exported trace. Persist no names or arguments."""
    p = ev.parse(ev.read(out / "wheel-cuda.process.json"))
    rid = p["run_id"]
    with closing(
        sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as con:
        con.execute("pragma trusted_schema=off")
        marks = list(
            con.execute(
                "select start,end,coalesce(text,value) from NVTX_EVENTS left join StringIds on textId=id where end is not null limit 10001"
            )
        )
        window = [(a, b) for a, b, name in marks if name == "forecast-" + rid]
        if len(window) != 1:
            raise ValueError("missing or duplicate forecast marker")
        start, end = window[0]
        host = [
            [a - start, b - start, name, 0]
            for a, b, name in marks
            if name in HOST and a >= start and b <= end
        ]
        if sorted(r[2] for r in host) != ["export", "graph", "prepare"]:
            raise ValueError("incomplete host markers")

        def query(columns, table, join=""):
            return con.execute(
                f"select start,end,{columns} from {table} {join} where start>=? and start<? limit 10001",
                (start, end),
            )

        for a, b, name, cid in query(
            "value,correlationId",
            "CUPTI_ACTIVITY_KIND_RUNTIME",
            "join StringIds on nameId=id",
        ):
            if name.startswith("cuLaunchKernel"):
                category = "submit"
            elif "Synchronize" in name:
                category = "wait"
            elif name.startswith("cuMemcpy"):
                category = "transfer"
            else:
                continue
            host.append(
                [a - start, b - start, category, cid if category == "submit" else 0]
            )
        device = []
        streams = set()
        for a, b, name, cid, gpu, stream in query(
            "value,correlationId,deviceId,streamId",
            "CUPTI_ACTIVITY_KIND_KERNEL",
            "join StringIds on shortName=id",
        ):
            streams.add((gpu, stream))
            device.append([a - start, b - start, kernel(name), cid])
        if len(streams) != 1 or next(iter(streams))[0] != 0:
            raise ValueError("expected one kernel stream on CUDA device zero")
        if con.execute(
            "select 1 from sqlite_master where name='CUPTI_ACTIVITY_KIND_MEMCPY'"
        ).fetchone():
            for a, b, gpu in query("deviceId", "CUPTI_ACTIVITY_KIND_MEMCPY"):
                if gpu != 0:
                    raise ValueError("wrong copy device")
                device.append([a - start, b - start, "transfer", 0])
    data = {"run_id": rid, "duration": end - start, "host": host, "device": device}
    print(account(data, rid, ev.counters(out, p)["launches"]))
    ev.save(out / "timeline.json", data)


def recommend(results):
    if len(results) != 6 or not all(row["qualified"] for row in results):
        return "hold"
    choices = []
    for domain in ("host", "device"):
        shares = []
        for row in results:
            times = row[domain]
            top = max(times.values())
            leaders = [name for name, value in times.items() if value == top]
            if len(leaders) != 1 or leaders[0] == "other":
                break
            shares.append((leaders[0], top / sum(times.values())))
        if len(shares) == 6 and len({name for name, _ in shares}) == 1:
            floor = min(v for _, v in shares)
            if floor >= 0.25:
                choices.append((floor, domain + "." + shares[0][0]))
    if not choices or len(choices) == 2 and choices[0][0] == choices[1][0]:
        return "hold"
    return max(choices)[1]


def study(root, reference=None):
    import io
    from contextlib import redirect_stdout
    from statistics import median

    from chronos2 import assemble, check

    if reference:
        with redirect_stdout(io.StringIO()):
            check(reference, True)
    seen = set()
    results = []
    builds = set()
    for card, gpu_name in (("ampere", "A40"), ("ada", "L4")):
        controls = []
        for i in range(1, 4):
            c = root / card / f"c{i}"
            d = root / card / f"d{i}"
            with redirect_stdout(io.StringIO()):
                if reference:
                    for folder, n in [(c, 15), (d, 1)]:
                        for name in [*ev.names("official"), "official.process.json"]:
                            with (folder / name).open("xb") as f:
                                f.write(ev.read(reference / name))
                        assemble(folder, ["wheel-cuda"], n)
                check(c, True)
                check(d, True)
            raw = ev.read(c / "wheel-cuda.process.json")
            control = ev.parse(raw)
            trace = ev.parse(ev.read(d / "wheel-cuda.process.json"))
            builds.add(
                (
                    control["binary_sha256"],
                    control["source_sha256"],
                    control["wheel_sha256"],
                )
            )
            if len(builds) > 1:
                raise ValueError("mixed builds across captures")
            for key in (
                "binary_sha256",
                "hardware",
                "driver",
                "versions",
                "source_sha256",
                "platform",
                "wheel_sha256",
                "workload_sha256",
            ):
                if control[key] != trace[key]:
                    raise ValueError(f"{card} pair {i}: different {key}")
            if (
                gpu_name not in control["hardware"].split()
                or control["iterations"] != 15
                or trace.get("control_sha256") != ev.digest(raw)
            ):
                raise ValueError(f"{card} pair {i}: mismatched control")
            for p in (trace, control):
                if p["run_id"] in seen:
                    raise ValueError("duplicate process")
                seen.add(p["run_id"])
            timeline = ev.parse(ev.read(d / "timeline.json", 8 << 20))
            if Counter(
                event[2]
                for event in timeline["host"]
                if event[2] in {"prepare", "graph", "export"}
            ) != {"prepare": 1, "graph": 1, "export": 1}:
                raise ValueError(f"{card} pair {i}: incomplete phase markers")
            stats = ev.counters(c, control)
            summary = account(
                timeline, trace["run_id"], ev.counters(d, trace)["launches"]
            )
            ms = control["elapsed_ns"] / 15e6
            controls.append(ms)
            summary.update(
                card=card,
                pair=i,
                ms=ms,
                diagnostic_ms=trace["elapsed_ns"] / 1e6,
                overhead_fraction=trace["elapsed_ns"] / 1e6 / ms - 1,
                rss=control["peak_rss_bytes"],
                **stats,
            )
            results.append(summary)
        print(
            card, "median ms", median(controls), "range", min(controls), max(controls)
        )
    return {"runs": results, "decision": recommend(results)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sqlite", type=Path, help="normalize a trusted local Nsight export"
    )
    mode.add_argument(
        "--reference",
        type=Path,
        help="attach official process records from a schema 2 comparison once",
    )
    args = parser.parse_args()
    try:
        if args.sqlite:
            normalize(args.sqlite, args.directory)
        else:
            import json

            print(json.dumps(study(args.directory, args.reference), indent=2))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        AssertionError,
        sqlite3.Error,
        OverflowError,
        RecursionError,
        IndexError,
    ) as error:
        parser.error(f"inconclusive: {error}")
