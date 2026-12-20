# /// script
# requires-python = ">=3.11"
# dependencies = ["nuvec==0.24.0", "numpy"]
# ///
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import nuvec as nv

assets = Path(__file__).resolve().parents[1] / "static" / "adapter"
rows = np.fromfile(assets / "test.bin", dtype=np.uint8).reshape(1797, 65)
x = rows[:, :64].astype(np.float32) / 16
labels = rows[:, 64]


def scores_for(name):
    data = (assets / f"{name}.safetensors").read_bytes()
    layer = nv.nn.Linear(**nv.load_safetensors(data))
    scores = np.asarray(layer(nv.array(x)).tolist())
    assert scores.shape == (1797, 10) and np.isfinite(scores).all()
    return scores


def packed_scores():
    # Unpack the low nibble first and compare against dense NumPy products.
    def project(name, inputs):
        data = (assets / f"{name}.safetensors").read_bytes()
        state = nv.load_safetensors(data)
        words = state["weight"].numpy()
        shifts = np.arange(0, 32, 4, dtype=np.uint32)
        codes = ((words[..., None] >> shifts) & 15).reshape(-1, 64)
        weights = codes.astype(np.float32) * state["scales"].numpy() + state["biases"].numpy()
        return inputs @ weights.T + state["bias"].numpy()

    return project("digits", np.maximum(project("hidden", x), 0))


def verify_classifier():
    """Check the combined export before serving its integrity hash."""
    data = (assets / "classifier.safetensors").read_bytes()
    assert len(data) == 3864
    state = nv.load_safetensors(data)
    for name, outputs in (("hidden", 64), ("digits", 10)):
        layer = nv.load_safetensors((assets / f"{name}.safetensors").read_bytes())
        for key, width, dtype in (
            ("weight", (8,), np.uint32),
            ("scales", (1,), np.float32),
            ("biases", (1,), np.float32),
            ("bias", (), np.float32),
        ):
            field = f"{name}.{key}"
            values = state.pop(field).numpy()
            assert values.shape == (outputs, *width) and values.dtype == dtype, field
            assert np.isfinite(values).all(), field
            np.testing.assert_array_equal(values, layer[key].numpy(), err_msg=field)
    assert not state, "unexpected classifier fields"


def check_packed(device):
    """Compare the Rust export with the independent two-file NumPy reference."""
    reference = packed_scores()
    expected = reference.argmax(1)
    assert (expected == labels).sum() == 1701
    with nv.device(device):
        model = classifier_model()
        for size in (1, 8, len(x), 1):
            inputs = nv.array(x[:size])
            before = nv.cuda_stats()
            with nv.guard_host_reads():
                result = model(inputs)
                assert result.device == device
            scores = result.numpy()
            if device == "cuda":
                assert nv.cuda_stats().kernel_launches > before.kernel_launches
            np.testing.assert_allclose(scores, reference[:size], rtol=0, atol=2e-5)
            np.testing.assert_array_equal(scores.argmax(1), expected[:size])
            print(device, size, "max error", np.max(np.abs(scores - reference[:size])))


def predict(name):
    return scores_for(name).argmax(axis=1)


def macro_f1(values):
    counts = np.bincount(labels * 10 + values, minlength=100).reshape(10, 10)
    print("Misses by digit", counts.sum(1) - counts.diagonal())
    return np.mean(2 * counts.diagonal() / (counts.sum(0) + counts.sum(1)))


def classifier_model():
    state = nv.load_safetensors((assets / "classifier.safetensors").read_bytes())

    def layer(name):
        return nv.nn.QuantizedLinear.from_weights(state, name, bits=4, group_size=64)

    return nv.nn.Sequential(layer("hidden"), nv.nn.ReLU(), layer("digits"))


def observation(scores, reference):
    if scores.shape != reference.shape or not np.isfinite(scores).all():
        raise ValueError("invalid score matrix")
    error = float(np.max(np.abs(scores - reference)))
    matches = int(np.sum(scores.argmax(1) == reference.argmax(1)))
    if error > 2e-5 or matches != len(reference):
        raise ValueError("classifier score mismatch")
    return [int(scores.size), matches, error]


def serve(meta, reference, predict, peak):
    def measure():
        ns, scores = predict()
        return [ns, *observation(scores, reference)]

    meta["first_ns"] = measure()[0]
    meta["peaks"] = [peak(), 0]
    for _ in range(5):
        measure()
    print("ready", flush=True)
    for line in sys.stdin:
        if line.strip() == "done":
            break
        sample = measure()
        meta["peaks"][1] = max(meta["peaks"][1], peak())
        print(json.dumps(sample), flush=True)


def native_worker(route, batch):
    import resource
    import subprocess
    from time import perf_counter_ns

    if not any(r.backend == route and r.is_ready for r in nv.device_report()):
        print('{"missing":true}', flush=True)
        return
    reference = packed_scores()[:batch]
    with nv.device(route):
        inputs = nv.array(x[:batch])
        start = perf_counter_ns()
        model = classifier_model()
        load = perf_counter_ns() - start

        def predict():
            start = perf_counter_ns()
            result = model(inputs)
            scores = result.numpy()
            elapsed = perf_counter_ns() - start
            if result.device != route:
                raise ValueError("unexpected backend")
            return elapsed, scores

        def peak():
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024
            )

        # Trace separately so guards and readback checks never enter timing.
        build = hashlib.sha256()
        for path in sorted(Path(nv.__file__).parent.iterdir()):
            if path.suffix in (".so", ".py", ".pyd"):
                build.update(path.read_bytes())
        meta = {
            "version": nv.__version__,
            "build": build.hexdigest(),
            "adapter": (
                subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5
                ).strip()
                if sys.platform == "darwin"
                else platform.machine()
            ),
            "backend": route,
            "load_ns": load,
            "maps": [],
            "readbacks": 1,
            "runtime": platform.python_version(),
        }
        serve(meta, reference, predict, peak)
        with nv.guard_host_reads():
            result = model(inputs)
        observation(result.numpy(), reference)
        print(json.dumps(meta), flush=True)


def collect(route, batch, paths, reverse, schedule):
    import os
    import signal
    import subprocess
    import threading
    from contextlib import ExitStack

    model = (assets / "classifier.safetensors").read_bytes()
    record = {
        "model": hashlib.sha256(model).hexdigest(),
        "model_bytes": len(model),
        "fixture": hashlib.sha256((assets / "test.bin").read_bytes()).hexdigest(),
        "layout": "f32[batch,64]/u4-group64/f32[batch,10]",
        "boundary": "input-ready-to-host-scores",
        "warmups": 5,
        "route": route,
        "batch": batch,
        "reverse": reverse,
        "schedule": schedule,
        "host": hashlib.sha256(platform.node().encode()).hexdigest()
        + "/"
        + platform.platform(),
    }
    workers = {}
    browser = route in ("wasm", "webgpu")
    with ExitStack() as stack:
        for role in "BA" if reverse else "AB":
            path = paths["AB".index(role)]
            cmd = [
                sys.executable if browser else path,
                "-I",
                "-u",
                str(Path(__file__).resolve()),
                "--worker",
                route,
                str(batch),
                str(path),
            ]
            child = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            workers[role] = child

            def stop(proc=child):
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

            timer = threading.Timer(300, stop)
            stack.enter_context(child)
            stack.callback(stop)
            stack.callback(timer.cancel)
            timer.start()
            ready = child.stdout.readline().strip()
            if ready == '{"missing":true}':
                return dict(record, missing=True, runtime="unavailable")
            if ready != "ready":
                raise RuntimeError("classifier worker failed during setup")
        record["samples"] = []
        for i in range(30):
            swap = i >= 15 if schedule == "blocked" else i % 2
            for role in "BA" if swap ^ reverse else "AB":
                child = workers[role]
                print("predict", file=child.stdin, flush=True)
                record["samples"].append(
                    [i, role, *json.loads(child.stdout.readline())]
                )
        for role, child in workers.items():
            print("done", file=child.stdin, flush=True)
            meta = json.loads(child.stdout.readline())
            if record.setdefault("runtime", meta["runtime"]) != meta.pop("runtime"):
                raise ValueError("different runtimes")
            if child.wait() != 0:
                raise RuntimeError("classifier worker failed")
            record[role] = meta
    return record


def benchmark():
    parser = argparse.ArgumentParser(
        description="Compare two installed interpreters or two unpacked npm package directories"
    )
    parser.add_argument("route", choices=("cpu", "metal", "wasm", "webgpu"))
    parser.add_argument("batch", type=int, choices=(1, 1797))
    parser.add_argument("paths", type=Path, nargs=2)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument(
        "--schedule", choices=("alternating", "blocked"), default="alternating",
        help="switch the leading worker every pair or every 15 pairs",
    )
    args = parser.parse_args(sys.argv[2:])
    verify_classifier()
    print(
        json.dumps(
            collect(args.route, args.batch, args.paths, args.reverse, args.schedule),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        benchmark()
        raise SystemExit
    if sys.argv[1:2] == ["--worker"]:
        route, batch, path = sys.argv[2:]
        if route in ("wasm", "webgpu"):
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from test_browser import browser_worker

            browser_worker(route, int(batch), Path(path))
        else:
            native_worker(route, int(batch))
        raise SystemExit
    parser = argparse.ArgumentParser()
    parser.add_argument("--packed-device", choices=("cpu", "metal", "cuda"))
    args = parser.parse_args()
    verify_classifier()
    if args.packed_device:
        check_packed(args.packed_device)
        raise SystemExit
    train_path = Path(__file__).with_name("train.bin")
    train = np.fromfile(train_path, dtype=np.uint8).reshape(3823, 65)
    assert (
        hashlib.sha256(train.tobytes()).hexdigest()
        == "028f5e244ee9135dbe3d8c684583e6518709a7b05293a4c5ecd652eafb9f4689"
    )
    assert (
        hashlib.sha256(rows.tobytes()).hexdigest()
        == "68aea062d35a127749050fa0e52dca09d6569ac08092c925610e0954e172dde2"
    )
    assert set(map(bytes, train[:, :-1])).isdisjoint(map(bytes, rows[:, :-1]))
    assert np.bincount(labels).min() >= 20
    majority = np.full(len(labels), np.bincount(train[:, -1]).argmax())
    base, adapted = predict("base"), predict("adapted")
    controls = macro_f1(majority), macro_f1(base)
    score = macro_f1(adapted)
    print("Macro F1 (majority, base, adapted)", *controls, score)
    assert score >= max(controls) + 0.05
    before, after = base == labels, adapted == labels
    print(f"Correct out of 1797: {before.sum()} → {after.sum()}")
    print(f"Fixed {(~before & after).sum()}, new mistakes {(before & ~after).sum()}")
    # The published reference card quotes these counts.
    assert (before.sum(), after.sum(), (before & ~after).sum()) == (1606, 1699, 40)
    packed = packed_scores()
    assert packed.shape == (1797, 10) and np.isfinite(packed).all()
    correct = (packed.argmax(axis=1) == labels).sum()
    print(f"Four-bit network: {correct}/1797")
    assert correct == 1701
