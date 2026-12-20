"""Offline checks for the MNIST comparison inputs."""

import gzip
import hashlib
import io
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mnist_data
import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file


class Inputs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.root / "sample"
        self.data = b"abc" * 50
        self.spec = (len(self.data), hashlib.sha256(self.data).hexdigest())

    def test_cached(self):
        with patch(
            "urllib.request.urlopen", return_value=io.BytesIO(gzip.compress(self.data))
        ) as get:
            mnist_data.ensure(self.target, *self.spec)
            mnist_data.ensure(self.target, *self.spec)
            self.assertEqual(self.target.read_bytes(), self.data)
            for bad in (b"", b"x" * len(self.data)):
                self.target.write_bytes(bad)
                with self.assertRaisesRegex(ValueError, "sample"):
                    mnist_data.ensure(self.target, *self.spec)
            get.assert_called_once()

    def test_reject(self):
        for raw in [
            gzip.compress(self.data + b"1"),
            gzip.compress(b"x" * len(self.data)),
            gzip.compress(self.data)[:-1],
            b"bad",
            b"a" * 256,
        ]:
            with patch("urllib.request.urlopen", return_value=io.BytesIO(raw)):
                with self.assertRaises((ValueError, EOFError, OSError)):
                    mnist_data.ensure(self.target, *self.spec)
                self.assertEqual(list(self.root.iterdir()), [])


@unittest.skipUnless(os.getenv("MNIST_BIN"), "set MNIST_BIN to the built mnist example")
class Continuation(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = self.root
        for split, rows in (("train", 520), ("t10k", 17)):
            (self.root / f"{split}-images-idx3-ubyte").write_bytes(
                struct.pack(">IIII", 2051, rows, 28, 28)
                + np.random.default_rng(42).bytes(rows * 784)
            )
            (self.root / f"{split}-labels-idx1-ubyte").write_bytes(
                struct.pack(">II", 2049, rows) + bytes(i % 10 for i in range(rows))
            )

    def invoke(self, *args, fail=False):
        result = subprocess.run(
            [os.environ["MNIST_BIN"], self.data, *map(str, args)],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if fail:
            self.assertEqual(result.returncode, 1, result)
            self.assertIn("Error:", result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()

    def test_restart(self):
        full = os.getenv("MNIST_FULL") == "1"
        if full:
            self.data = mnist_data.DATA
            mnist_data.download()
        count = 60000 if full else 520
        batches = (count + 255) // 256
        ref, split, export = (self.root / f for f in ("ref", "split", "weights"))

        def steps(lines):
            return [line for line in lines if line.startswith("STEP ")]

        def validation(lines):
            return [line for line in lines if line.startswith("VALIDATE ")][-1]

        for device in (["--cpu"], []) if full else (["--cpu"],):
            for mode in ([], ["--compile"]):
                args = [*device, *mode, "--epochs", 2, "--trace", "--checkpoint"]
                baseline = self.invoke(*args, ref)
                backend = "cpu" if device else "gpu"
                self.assertIn(f"START device={backend}:0", baseline[0])
                self.assertIn(f"compiled={str(bool(mode)).lower()}", baseline[0])
                expected = steps(baseline)
                self.assertEqual(len(expected), 2 * batches)
                for epoch in range(2):
                    rows = [
                        json.loads(line.split(" ", 3)[3])
                        for line in expected[epoch * batches : (epoch + 1) * batches]
                    ]
                    self.assertEqual(len(rows[-1]), count % 256)
                    self.assertEqual(
                        [item for batch in rows for item in batch],
                        np.random.RandomState(epoch).permutation(count).tolist(),
                    )
                state = load_file(ref)
                self.assertEqual(len(state), 20)
                self.assertEqual(state["1.step"].item(), 2 * batches)
                for stop in (1, batches - 1, batches):
                    with self.subTest(device=device, mode=mode, stop=stop):
                        prefix = self.invoke(*args, split, "--stop-after", stop)
                        with safe_open(split, framework="numpy") as file:
                            meta = file.metadata()
                            self.assertEqual(int(meta["epoch"]), stop // batches)
                            self.assertEqual(int(meta["next_batch"]), stop % batches)
                        suffix = self.invoke(
                            *args, split, "--resume", split, "--export", export
                        )
                        self.assertEqual(steps(prefix) + steps(suffix), expected)
                        actual = load_file(split)
                        self.assertEqual(actual.keys(), state.keys())
                        for key, tensor in state.items():
                            self.assertEqual(actual[key].dtype, tensor.dtype)
                            self.assertEqual(actual[key].shape, tensor.shape)
                            self.assertTrue(
                                actual[key].tobytes() == tensor.tobytes(), key
                            )
                        self.assertEqual(
                            set(load_file(export)),
                            {k[2:] for k in state if k.startswith("0.")},
                        )
                        prediction = self.invoke(*device, "--evaluate", export)
                        self.assertEqual(validation(prediction), validation(baseline))
                        self.assertEqual(validation(suffix), validation(baseline))

    def test_invalid_restart_preserves_last_save(self):
        good, bad = self.root / "good", self.root / "bad"
        args = ["--cpu", "--checkpoint", good, "--stop-after"]
        self.invoke(*args, 1)
        original = good.read_bytes()

        def reject(path, *extra):
            self.invoke(*args, 2, "--resume", path, *extra, fail=True)
            self.assertEqual(original, good.read_bytes())

        bad.write_bytes(original[:-1])
        reject(bad)
        with bad.open("wb") as file:
            file.truncate(16 * 1024**2 + 1)
        reject(bad)
        with safe_open(good, framework="numpy") as file:
            meta = file.metadata()
        tensors = load_file(good)
        for key in ("format", "epoch", "next_batch", "shuffle_seed", "learning_rate"):
            save_file(tensors, bad, metadata={**meta, key: "999"})
            reject(bad)
        slot = next(k for k in tensors if k.endswith(".v"))
        for changes in (
            {slot: tensors[slot][:-1]},
            {slot: tensors[slot].astype("float64")},
            {"1.learning_rate": np.array(0.5, dtype="float32")},
            {"extra": tensors[slot]},
        ):
            save_file({**tensors, **changes}, bad, metadata=meta)
            reject(bad)
        reject(good, "--compile")
        reject(good, "--export", good)
        images = self.root / "train-images-idx3-ubyte"
        raw = images.read_bytes()
        reject(good, "--export", images)
        self.assertEqual(raw, images.read_bytes())
        images.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        reject(good)
        images.write_bytes(raw)
        self.invoke(*args, 2, "--resume", good)
        self.assertEqual(load_file(good)["1.step"].item(), 2)
