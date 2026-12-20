"""Offline checks for the paid CUDA runner. No credentials or GPU required."""

import os
import re
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cuda_remote as remote


class RemoteTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(remote, "STATE", self.root))
        self.api = self.enterContext(
            patch.object(
                remote, "graphql", side_effect=AssertionError("unexpected network")
            )
        )

        key = self.root / "key"
        key.with_suffix(".pub").write_text("public test fixture")
        self.enterContext(patch.object(remote, "ssh_key", return_value=key))

    @staticmethod
    def ready_endpoint():
        port = {"privatePort": 22, "isIpPublic": True, "ip": "host", "publicPort": 2222}
        return [
            {"data": {"podFindAndDeployOnDemand": {"id": "ours", "costPerHr": 0.25}}},
            {"data": {"pod": {"runtime": {"ports": [port]}}}},
        ]

    def test_failed_installer_download_stops_bootstrap(self):
        # Exercise only the installer pipeline with a local, failing curl stub.
        installer = remote.START[remote.START.index("curl -") :].split(";", 1)[0]
        setup = remote.START.split(";", 1)[0]
        result = subprocess.run(
            [
                "bash",
                "-c",
                f"curl() {{ return 22; }}; {setup}; {installer}; echo ready",
            ],
            check=False,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(b"ready", result.stdout)

    def test_manual_startup_failure(self):
        for error in (KeyboardInterrupt(), RuntimeError("status unavailable")):

            def failed(*args, error=error):
                remote.save({"id": "ours"})
                raise error

            self.api.side_effect = [{"data": {"myself": {"pods": []}}}]
            with (
                patch("sys.argv", ["remote", "up"]),
                patch.object(remote, "up", side_effect=failed),
                self.assertRaises(type(error)),
            ):
                remote.main()
            self.assertFalse(remote.state())

    def test_manual_success_keeps_owner(self):
        self.api.side_effect = self.ready_endpoint()
        with (
            patch("sys.argv", ["remote", "up"]),
            patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)),
        ):
            remote.main()
        self.assertEqual(remote.state()["id"], "ours")
        self.assertEqual(remote.state()["port"], 2222)
        self.assertEqual(self.api.call_count, 2)

    def test_invalid_session_limits(self):
        for option, values in (
            ("--require-driver", ["", "595", "595.112.07;exit", "５９５.１１２.０７"]),
            ("--max-hourly", ["0", "-1", "nan", "inf"]),
            ("--work-timeout", ["0", "-1", "1.5", "2147483648"]),
        ):
            for value in values:
                with (
                    patch(
                        "sys.argv", ["remote", "session", option, value, "--", "true"]
                    ),
                    self.assertRaises(SystemExit) as error,
                ):
                    remote.main()
                self.assertEqual(error.exception.code, 2)
        self.api.assert_not_called()

    def test_driver_preflight_precedes_sync_and_always_cleans_up(self):
        argv = ["remote", "session", "--require-driver", "595.112.07", "--", "true"]
        for response, expected in (
            (subprocess.CompletedProcess([], 0, b"595.112.07\n"), 0),
            (subprocess.CompletedProcess([], 0, b"595.112.13\n"), "595.112.13"),
            (subprocess.CompletedProcess([], 0, b"595.112.07\n595.112.07\n"), "driver"),
            (subprocess.CompletedProcess([], 0, b"secret\xff"), "driver"),
            (subprocess.CompletedProcess([], 0, b""), "driver"),
            (subprocess.CompletedProcess([], 1, b"595.112.07", b"secret"), "driver"),
            (subprocess.TimeoutExpired("secret", 30), "driver"),
        ):
            with (
                self.subTest(response=response),
                patch("sys.argv", argv),
                patch.object(
                    remote, "up", return_value={"ip": "host", "port": 2222}
                ) as up,
                patch("subprocess.run", side_effect=[response]) as query,
                patch.object(remote, "sync") as sync,
                patch.object(remote, "run", return_value=0) as run,
                patch.object(remote, "down") as down,
                self.assertRaises(SystemExit) as result,
            ):
                remote.main()
            up.assert_called_once()
            down.assert_called_once_with()
            query.assert_called_once()
            self.assertEqual(
                query.call_args.args[0][-1],
                "nvidia-smi --query-gpu=driver_version --format=csv,noheader",
            )
            self.assertTrue(query.call_args.kwargs["capture_output"])
            self.assertLessEqual(query.call_args.kwargs["timeout"], 30)
            self.assertEqual(sync.call_count, int(expected == 0))
            self.assertEqual(run.call_count, int(expected == 0))
            if expected == 0:
                self.assertEqual(result.exception.code, 0)
            else:
                self.assertIn(expected, str(result.exception))
                self.assertNotIn("secret", str(result.exception))

    def test_reject_rate_before_ssh(self):
        for rate in (0.26, None, "invalid", True, float("nan"), -1):
            self.api.side_effect = [
                {
                    "data": {
                        "podFindAndDeployOnDemand": {"id": "ours", "costPerHr": rate}
                    }
                },
                {"data": {"myself": {"pods": [{"id": "ours"}]}}},
                {"data": {}},
                {"data": {"myself": {"pods": []}}},
            ]
            with (
                patch(
                    "sys.argv",
                    ["remote", "session", "--max-hourly", "0.25", "--", "true"],
                ),
                patch("subprocess.run") as probe,
                self.assertRaises(SystemExit),
            ):
                remote.main()
            probe.assert_not_called()
            self.assertEqual(
                self.api.call_args_list[-2].args[1], {"input": {"podId": "ours"}}
            )
            self.assertFalse(remote.state())

    def test_work_deadline(self):
        previous = signal.getsignal(signal.SIGALRM)
        for stall in ("driver", "sync", "run", None):
            self.api.side_effect = self.ready_endpoint()

            def stage(name, stall=stall):
                if name == stall:
                    signal.raise_signal(signal.SIGALRM)
                return 19

            def cleanup():
                self.assertIs(signal.getsignal(signal.SIGALRM), previous)
                self.assertEqual(signal.alarm(0), 0)
                self.assertEqual(remote.state()["id"], "ours")
                remote.save({})

            with (
                patch(
                    "sys.argv",
                    [
                        "remote",
                        "session",
                        "--max-hourly",
                        "0.25",
                        "--require-driver",
                        "595.112.07",
                        "--work-timeout",
                        "60",
                        "--",
                        "true",
                    ],
                ),
                patch(
                    "subprocess.run", return_value=subprocess.CompletedProcess([], 0)
                ),
                patch.object(
                    remote, "check_driver", side_effect=lambda *_: stage("driver")
                ),
                patch.object(remote, "sync", side_effect=lambda: stage("sync")) as sync,
                patch.object(
                    remote, "run", side_effect=lambda cmd: stage("run")
                ) as run,
                patch.object(remote, "down", side_effect=cleanup) as down,
                self.assertRaises(SystemExit) as result,
            ):
                remote.main()
            self.assertEqual(result.exception.code, 124 if stall else 19)
            down.assert_called_once()
            self.assertEqual(sync.call_count, int(stall != "driver"))
            self.assertEqual(run.call_count, int(stall not in ("driver", "sync")))

    def test_bad_ready_timeout(self):
        for value in ("0", "-1", "nan"):
            with (
                patch("sys.argv", ["remote", "up", "--ready-timeout", value]),
                self.assertRaises(SystemExit) as error,
            ):
                remote.main()
            self.assertEqual(error.exception.code, 2)
        self.api.assert_not_called()

    def test_unreachable_running_pod(self):
        self.api.side_effect = [
            *self.ready_endpoint(),
            {"data": {"myself": {"pods": [{"id": "ours"}]}}},
            {"data": {}},
            {"data": {"myself": {"pods": []}}},
        ]
        now = [0.0]

        def advance(seconds):
            now[0] += seconds

        with (
            patch(
                "sys.argv", ["remote", "session", "--ready-timeout", "3", "--", "true"]
            ),
            patch("time.monotonic", side_effect=lambda: now[0]),
            patch("time.sleep", side_effect=advance),
            patch(
                "subprocess.run", side_effect=subprocess.TimeoutExpired("ssh", 3)
            ) as probe,
            self.assertRaisesRegex(SystemExit, "SSH probe timed out"),
        ):
            remote.main()
        self.assertEqual(probe.call_args.kwargs["timeout"], 3)
        self.assertEqual(now[0], 3)
        self.assertEqual(
            sum(call.args[0] == remote.DEPLOY for call in self.api.call_args_list), 1
        )
        self.assertFalse(remote.state())

    def test_incomplete_allocation_records_owner_before_cleanup(self):
        self.api.side_effect = [
            {"data": {"podFindAndDeployOnDemand": {"id": "ours"}}, "errors": [{}]},
            {"data": {"myself": {"pods": [{"id": "ours"}]}}},
            {"data": {}},
            {"data": {"myself": {"pods": []}}},
        ]
        with (
            patch("sys.argv", ["remote", "up"]),
            self.assertRaisesRegex(SystemExit, "Incomplete allocation"),
        ):
            remote.main()
        self.assertEqual(
            self.api.call_args_list[2].args[1], {"input": {"podId": "ours"}}
        )
        self.assertFalse(remote.state())

    def test_late_ready_is_rejected(self):
        self.api.side_effect = [
            *self.ready_endpoint(),
            {"data": {"myself": {"pods": []}}},
        ]
        with (
            patch("sys.argv", ["remote", "up", "--ready-timeout", "2"]),
            patch("time.monotonic", side_effect=[0, 0, 1, 2, 2, 2]),
            patch("time.sleep"),
            patch(
                "subprocess.run", return_value=subprocess.CompletedProcess([], 0)
            ) as probe,
            self.assertRaisesRegex(SystemExit, "not ready"),
        ):
            remote.main()
        self.assertEqual(self.api.call_args_list[1].kwargs["timeout"], 2)
        self.assertEqual(probe.call_args.kwargs["timeout"], 1)
        self.assertFalse(remote.state())

    def test_ssh_failure_reports_stage_without_printing_stderr(self):
        self.api.side_effect = [
            *self.ready_endpoint(),
            {"data": {"myself": {"pods": []}}},
        ]
        with (
            patch("sys.argv", ["remote", "up", "--ready-timeout", "2"]),
            patch("time.monotonic", side_effect=[0, 0, 1, 2, 2]),
            patch("time.sleep"),
            patch(
                "subprocess.run",
                return_value=subprocess.CompletedProcess([], 255, stderr=b"private"),
            ),
            self.assertRaisesRegex(SystemExit, "SSH connection failed") as error,
        ):
            remote.main()
        self.assertNotIn("private", str(error.exception))
        self.assertFalse(remote.state())

    def test_existing_session(self):
        remote.save({"id": "existing"})
        with (
            patch("sys.argv", ["remote", "session", "--", "true"]),
            self.assertRaises(SystemExit),
        ):
            remote.main()
        self.assertEqual(remote.state()["id"], "existing")
        self.api.assert_not_called()

    def test_cleanup(self):
        def pods(*ids):
            return {"data": {"myself": {"pods": [{"id": i} for i in ids]}}}

        self.api.side_effect = [pods("other", "ours"), {"data": {}}, pods("other")]
        with (
            patch("sys.argv", ["remote", "session", "--", "false"]),
            patch.object(
                remote, "up", side_effect=lambda *_: remote.save({"id": "ours"})
            ),
            patch.object(remote, "sync"),
            patch.object(remote, "run", return_value=19),
            self.assertRaises(SystemExit) as result,
        ):
            remote.main()
        self.assertEqual(result.exception.code, 19)
        self.assertEqual(
            self.api.call_args_list[1].args[1], {"input": {"podId": "ours"}}
        )
        self.assertFalse(remote.state())

    def test_unconfirmed(self):
        remote.save({"id": "ours"})
        self.api.side_effect = None
        self.api.return_value = {"data": {"myself": {"pods": [{"id": "ours"}]}}}
        with patch("time.sleep"), self.assertRaises(SystemExit):
            remote.down()
        self.assertEqual(remote.state()["id"], "ours")

    def test_sync_creates_workspace_before_upload(self):
        remote.save({"id": "ours", "ip": "host", "port": 22})
        with (
            patch.object(remote, "ssh_key", return_value=self.root / "key"),
            patch.object(
                remote,
                "export_sources",
                side_effect=lambda root: (root / "Cargo.lock").write_bytes(b"abc"),
            ),
            patch("subprocess.run") as run,
        ):
            remote.sync()
        create, upload, verify = run.call_args_list
        self.assertEqual(create.args[0][-1], f"mkdir -p {remote.REMOTE}")
        self.assertTrue(create.kwargs["check"])
        self.assertEqual(upload.args[0][0], "rsync")
        self.assertEqual(upload.args[0][-1], f"root@host:{remote.REMOTE}/")

        self.assertIn("--checksum", upload.args[0])
        self.assertIn("sha256sum --check --strict --quiet -", verify.args[0][-1])
        self.assertTrue(verify.kwargs["check"])
        self.assertEqual(
            verify.kwargs["input"],
            b"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  ./Cargo.lock\n",
        )

    def test_reject_unsafe_export(self):
        for name in (".env.local", "key.pem", "a\nb", "a\\b", "target"):
            with self.subTest(name=name):
                path = self.root / name
                path.touch()
                with self.assertRaises(ValueError):
                    remote.source_checksums(self.root)
                path.unlink()
        (self.root / "link").symlink_to("missing")
        with self.assertRaises(ValueError):
            remote.source_checksums(self.root)

    def test_failed_checksum_stops_session_and_requests_cleanup(self):
        with (
            patch("sys.argv", ["remote", "session", "--", "true"]),
            patch.object(remote, "up"),
            patch.object(
                remote,
                "sync",
                side_effect=subprocess.CalledProcessError(1, ["sha256sum"]),
            ),
            patch.object(remote, "run") as run,
            patch.object(remote, "down") as down,
            self.assertRaises(subprocess.CalledProcessError),
        ):
            remote.main()
        run.assert_not_called()
        down.assert_called_once_with()

    def test_export(self):
        remote.export_sources(self.root)
        self.assertIn(b"  ./Cargo.lock\n", remote.source_checksums(self.root))
        self.assertTrue((self.root / "Cargo.lock").is_file())
        for name in ("cuda_projection.py", "cuda_peer.py"):
            self.assertTrue((self.root / "scripts" / name).is_file())
        forecast = self.root / "scripts/forecasting"
        if not forecast.is_dir():
            forecast = self.root / "scripts"
        for name in ("chronos2.py", "measure_process.py"):
            self.assertTrue((forecast / name).is_file())
        self.assertFalse((self.root / "scripts/cuda_remote.py").exists())
        self.assertFalse((self.root / ".qualification").exists())
        self.assertFalse((self.root / ".env").exists())
        self.assertFalse((self.root / "site").exists())
        self.assertFalse(
            (self.root / "crates/nuvec-core/tests/fixtures/mlx_gpu.bin").exists()
        )
        self.assertTrue((self.root / "crates/nuvec-gpu/tests/cuda_spike.rs").exists())

    def test_partial_response_is_not_absence(self):
        remote.save({"id": "ours"})
        self.api.side_effect = None
        self.api.return_value = {"data": {"myself": {"pods": []}}, "errors": [{}]}
        with self.assertRaises(RuntimeError):
            remote.down()
        self.assertEqual(remote.state()["id"], "ours")

    def run_spike(self, cargo, **settings):
        commands = {
            "nvidia-smi": "exit 0",
            "timeout": 'shift; exec "$@"',
            "cargo": cargo,
        }
        for name, body in commands.items():
            cmd = self.root / name
            cmd.write_text("#!/bin/sh\n" + body + "\n")
            cmd.chmod(0o700)
        env = os.environ.copy()
        env.pop("NVIDIA_TF32_OVERRIDE", None)
        env.pop("TESTS_ONLY", None)
        env["PATH"] = f"{self.root}:{env['PATH']}"
        return subprocess.run(
            ["bash", remote.ROOT / "scripts/cuda_spike.sh"],
            env={**env, **settings},
            capture_output=True,
            check=False,
        )

    def test_global_tf32_override(self):
        result = self.run_spike("exit 29", NVIDIA_TF32_OVERRIDE="0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"unset NVIDIA_TF32_OVERRIDE", result.stderr)
        self.assertNotIn(b"== tests", result.stdout)

    def test_missing_gpu_cases(self):
        result = self.run_spike(
            """echo '{"executable":"/usr/bin/true","target":{"name":"cuda_spike"}}'"""
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"== tests (one process each)", result.stdout)
        self.assertNotIn(b"== compute-sanitizer", result.stdout)

    def test_ignored_required_case(self):
        kernel = self.root / "ignored"
        kernel.write_text("#!/bin/sh\necho 'elementwise_matches_the_cpu: test'\n")
        kernel.chmod(0o700)
        result = self.run_spike(
            f"""echo '{{"executable":"{kernel}","target":{{"name":"cuda_spike"}}}}'"""
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"ignored CUDA test: elementwise_matches_the_cpu", result.stderr)
        self.assertNotIn(b"== compute-sanitizer", result.stdout)

    def run_without_cases(self, *, include_arrays):
        kernel = self.root / "kernel"
        source = remote.ROOT / "crates/nuvec-gpu/tests/cuda_spike.rs"
        names = re.findall(r"^#\[test\]\s+fn (\w+)\(", source.read_text(), re.MULTILINE)
        if include_arrays:
            arrays = remote.ROOT / "crates/nuvec-core/tests/cuda_arrays.rs"
            names.extend(
                f"hardware::{name}"
                for name in re.findall(
                    r"    #\[test\]\s+fn (\w+)\(", arrays.read_text()
                )
            )
            names.extend(
                [
                    "resolve_worker",
                    "cuda_probe",
                    "cuda::tests::projection_and_failed_completion",
                ]
            )
        kernel.write_text(
            '#!/bin/sh\nif [ "$2" = "--ignored" ]; then exit 0; fi\n'
            + "".join(f"echo '{name}: test'\n" for name in names)
        )
        kernel.chmod(0o700)
        sanitizer = self.root / "compute-sanitizer"
        sanitizer.write_text("#!/bin/sh\nexit 0\n")
        sanitizer.chmod(0o700)
        return self.run_spike(
            f"""echo '{{"executable":"{kernel}","target":{{"name":"cuda_spike"}}}}'"""
        )

    def test_missing_workload_cases(self):
        result = self.run_without_cases(include_arrays=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            b"missing CUDA test: diagnostics_do_not_allocate_tensors", result.stderr
        )
        self.assertNotIn(b"== nuvec benchmark", result.stdout)

    def test_missing_array_cases(self):
        result = self.run_without_cases(include_arrays=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"missing CUDA test: hardware::hidden_device", result.stderr)
        self.assertNotIn(b"== nuvec benchmark", result.stdout)

    def test_pipeline_failure(self):
        result = self.run_spike("exit 29")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(b"== tests", result.stdout)
