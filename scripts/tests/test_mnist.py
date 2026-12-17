"""Offline checks for the MNIST comparison inputs."""

import gzip
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mnist_data


class Inputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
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
