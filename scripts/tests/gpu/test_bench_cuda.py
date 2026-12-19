"""Offline CUDA peer runner checks. No runtime, device or network required."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import bench_cuda


class Peer(unittest.TestCase):
    def run_peer(
        self,
        flag=None,
        ready=True,
        gemm=None,
        override=None,
        attention=False,
        agrees=True,
        timings=None,
    ):
        mx = MagicMock()
        mx.cuda.is_available.return_value = ready
        mx.__version__ = "test"
        mx.device_info.return_value = {"device_name": "simulated"}
        mx.ones.return_value.itemsize = 4
        mx.allclose.return_value.item.return_value = agrees
        output = io.StringIO()
        env = {} if flag is None else {"MLX_ENABLE_TF32": flag}
        if override is not None:
            env["NVIDIA_TF32_OVERRIDE"] = override
        with (
            patch.dict(os.environ, env, clear=True),
            patch.dict("sys.modules", {"mlx": MagicMock(core=mx), "mlx.core": mx}),
            patch.object(bench_cuda, "bench", return_value=0.1, side_effect=timings),
            redirect_stdout(output),
        ):
            try:
                bench_cuda.main(gemm, attention)
            except SystemExit:
                mx.ones.assert_not_called()
                self.assertNotIn('"ms"', output.getvalue())
                raise
            mx.set_default_device.assert_called_once_with(mx.gpu)
            self.assertEqual(os.environ["MLX_ENABLE_TF32"], flag or "0")
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_attention(self):
        header, *rows = self.run_peer(attention=True)
        self.assertEqual(header["tf32"], "0")
        self.assertEqual([r["route"] for r in rows], ["decomposed", "sdpa"])
        for r in rows:
            self.assertEqual(r["shape"], [1, 20, 1500, 64])
            self.assertEqual(r["output"], "BLHD")
            self.assertEqual(r["ms"], 100)

    def test_reverse_attention(self):
        _, *rows = self.run_peer(attention="sdpa-first", timings=[0.1, 0.2])
        self.assertEqual(
            [(r["route"], r["ms"]) for r in rows], [("sdpa", 100), ("decomposed", 200)]
        )

    def test_incomplete_attention(self):
        for bad in (0, -1, float("nan"), float("inf"), 1e308):
            with self.subTest(value=bad), self.assertRaisesRegex(SystemExit, "timing"):
                self.run_peer(attention=True, timings=[0.01, bad])

    def test_attention_refusals(self):
        with self.assertRaisesRegex(SystemExit, "TF32"):
            self.run_peer("1", attention=True)
        with self.assertRaisesRegex(SystemExit, "disagree"):
            self.run_peer(attention=True, agrees=False)

    def test_precision(self):
        for flag in (None, "0", "1"):
            header, *rows = self.run_peer(flag)
            self.assertEqual(header["tf32"], flag or "0")
            self.assertEqual(header["device"], "simulated")
            products = [r for r in rows if r["op"] == "Gemm"]
            self.assertEqual(len(products), 12)
            self.assertEqual({r["tf32"] for r in products}, {flag or "0"})

    def test_gemm_only(self):
        for mode, types in (
            ("all", ["float16", "bfloat16", "float32"]),
            ("float32", ["float32"]),
        ):
            header, *rows = self.run_peer(gemm=mode)
            self.assertEqual(header["tool"], "mlx")
            self.assertEqual(
                [(r["op"], r["dtype"], r["size"]) for r in rows],
                [("Gemm", t, n) for t in types for n in (1024, 2048, 4096, 8192)],
            )

    def test_override(self):
        for value in ("0", "1", ""):
            with self.assertRaisesRegex(SystemExit, "NVIDIA_TF32_OVERRIDE"):
                self.run_peer("1", override=value)

    def test_refusals(self):
        for flag in ("", "2", "false"):
            with self.assertRaisesRegex(SystemExit, "MLX_ENABLE_TF32"):
                self.run_peer(flag)
        with self.assertRaisesRegex(SystemExit, "CUDA"):
            self.run_peer(ready=False)

    def test_wrapper(self):
        shell = (Path(bench_cuda.__file__).parent / "cuda_spike.sh").read_text()
        calls = [line for line in shell.splitlines() if "scripts/bench_cuda.py" in line]
        self.assertEqual(len(calls), 2)
        dependency = "mlx[cuda13]==0.33.0"
        self.assertIn(dependency, shell)
        self.assertIn(dependency, Path(bench_cuda.__file__).read_text())
        for flag, line in enumerate(calls):
            self.assertIn(f"MLX_ENABLE_TF32={flag} ", line)
            self.assertTrue(line.endswith("--gemm " + ("all", "float32")[flag]))
