"""Generate signed synthetic records. Never use these as hardware evidence."""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import cuda_evidence as gate
import cuda_peer

GPU = "nuvec gpu " + "a" * 64
COMPLETION = f"""running 1 test
{GPU}
nuvec completion faults=8 recovery=ok
.
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 41 filtered out; finished in 0.02s
"""


def samples(timing, peak):
    return {
        "inclusive": [timing] * 36,
        "resident": [timing] * 36,
        "readback": [timing // 2] * 36,
        "peak_bytes": peak,
    }


def bench_log(header):
    raw = ""
    for key, sha, ns, peak in [
        ("baseline", header["baseline"], 100, 1000),
        ("candidate", header["binary"], 103, 1030),
        ("mlx", header["tools"]["mlx_digest"], 92, 900),
    ]:
        raw += f"bench {key} {sha}\n{GPU}\n{json.dumps(samples(ns, peak))}\n"
    parts = raw.splitlines(keepends=True)
    return raw + "".join(parts[6:] + parts[3:6] + parts[:3])


def safety_log(version):
    lines = ["== sanitizer version", f"Version {version}"]
    for mode in ("--stress", "hidden", "--kernels"):
        lines.extend([f"== {mode}", f"nuvec {mode} complete"])
        if mode != "hidden":
            lines.append(GPU)
        if mode == "--stress":
            lines.append("nuvec stress 1000 0 0")
    lines.extend(["== completion", COMPLETION])
    for name in ("memcheck", "initcheck", "racecheck", "synccheck"):
        lines.extend(
            [
                f"== {name}",
                "========= COMPUTE-SANITIZER",
                GPU,
                "nuvec --kernels complete",
                "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                if name == "racecheck"
                else "========= ERROR SUMMARY: 0 errors",
            ]
        )
    return "\n".join(lines) + "\n"


DRIVER_LOG = f"CUDA phase cold\n{GPU}\nCUDA phase warm\n{GPU}\nCUDA phase hidden\nCUDA probe NoDevice\n"


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.path = (
            Path(self.enterContext(tempfile.TemporaryDirectory())) / "draft.json"
        )
        self.axes = {"drivers": ["590.1.1", "595.112.07"], "toolkits": ["13.2", "13.3"]}
        self.ids = sorted(
            gate.matrix(dict(self.axes, tier="stable", max_seconds=1, max_cents=1))
        )
        self.command = [sys.executable, gate.__file__, "--inventory", self.path]

    def draft(self, assignments, **extra):
        self.path.write_text(
            json.dumps({**self.axes, "assignments": assignments, **extra})
        )

    def run_inventory(self, *args):
        return subprocess.run(
            [*self.command, *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    def test_inventory_is_offline_and_order_independent(self):
        with (
            unittest.mock.patch(
                "subprocess.Popen", side_effect=AssertionError("spawn")
            ),
            unittest.mock.patch("socket.socket", side_effect=AssertionError("network")),
        ):
            self.draft(dict.fromkeys(self.ids[:4], "lab"))
            first = gate.inventory(self.path)
            self.draft(dict.fromkeys(reversed(self.ids[:4]), "other"))
            self.assertEqual(gate.inventory(self.path), first)

    def test_inventory_matches_release_cells_without_authorizing_them(self):
        # threatspec: verifies 274-cuda-inventory/SR-001
        self.assertEqual(len(self.ids), 18)
        for count in (0, 1, 18):
            with self.subTest(count=count):
                self.draft(dict.fromkeys(reversed(self.ids[:count]), "private_lab"))
                result = self.run_inventory()
                self.assertEqual(
                    result.returncode, 2 if count < 18 else 0, result.stderr
                )
                self.assertEqual(
                    json.loads(result.stdout),
                    {
                        "purpose": "planning-only",
                        "assigned": count,
                        "required": 18,
                        "missing": self.ids[count:],
                    },
                )
                self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_invalid_assignments(self):
        # threatspec: verifies 274-cuda-inventory/SR-002
        for changes in (
            {"assignments": []},
            {"assignments": {"unknown": "lab"}},
            *(
                {"assignments": {self.ids[0]: name}}
                for name in ("", "a" * 33, "a/b", 1)
            ),
            {"tier": "stable"},
            {"drivers": ["580", "590"]},
            {"toolkits": ["13.3", "13.2"]},
        ):
            with self.subTest(changes=changes):
                self.draft(**{"assignments": {}, **changes})
                with self.assertRaises(ValueError):
                    gate.inventory(self.path)

    def test_invalid_file_and_conflicting_modes(self):
        self.draft({})
        raw = self.path.read_text()
        for bad in (
            raw.replace('"assignments"', '"assignments":{}, "assignments"'),
            raw.ljust(65537),
        ):
            self.path.write_text(bad)
            result = self.run_inventory()
            self.assertEqual(result.returncode, 1)
            self.assertFalse(result.stdout)
        self.draft({})
        link = self.path.with_suffix(".link")
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            gate.inventory(link)
        for option in ("--plan", "--tier", "bundle"):
            result = self.run_inventory(option)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.key = self.root / "key"
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", self.key], check=True
        )
        self.signer = "reviewer " + " ".join(
            self.key.with_suffix(".pub").read_text().split()[:2]
        )
        self.policy = {
            "tier": "stable",
            "drivers": ["590.1.1", "595.112.07"],
            "toolkits": ["13.2", "13.3"],
            "max_seconds": 3600,
            "max_cents": 300,
        }
        self.source = "a" * 40
        self.lock = "b" * 64
        self.rollback = "c" * 40
        self.populate()

    def populate(self, runner=None):
        self.plan = gate.matrix(self.policy)
        builds = {t: self.store(t) for t in self.policy["toolkits"]}
        if runner is not None:
            builds["13.2"] = runner
        self.record = {
            "schema": 5,
            "commit": self.source,
            "lock": self.lock,
            "rollback": self.rollback,
            "owner": "reviewer",
            "platform": "linux-x86_64",
            "rust": "1.99.0",
            "matrix": gate.fingerprint(self.plan),
            "builds": builds,
            "baselines": {t: self.store("baseline " + t) for t in builds},
            "completion_tests": {t: self.store("completion " + t) for t in builds},
            "tools": {
                t: {
                    "libclang": "18.1",
                    "ptx": "9.0",
                    "sanitizer": t,
                    "mlx": "0.33.0",
                    "mlx_digest": "f" * 64,
                }
                for t in builds
            },
            "runs": [],
        }
        candidate = {k: v for k, v in self.record.items() if k != "runs"}
        identity = hashlib.sha256(json.dumps(candidate).encode()).hexdigest()
        for run in ("first", "second"):
            rows = []
            for name, cases in self.plan.items():
                toolkit = name.split("/")[0]
                row = {
                    "cell": name,
                    "binary": builds[toolkit],
                    "status": "pass",
                    "tests": cases,
                    "skipped": [],
                    "errors": 0,
                    "warnings": 0,
                    "seconds": 12,
                }
                if name.endswith("/full"):
                    row.update(
                        gpu_digest="a" * 64,
                        requests=1000,
                        peak_bytes=[1000, 1030, 900],
                        live_delta=0,
                        rejected_launches=0,
                        timings={
                            k: [50, 51, 46] if k == "readback" else [100, 103, 92]
                            for k in gate.TIMINGS
                        },
                    )
                header = {
                    "candidate": identity,
                    "toolkit": toolkit,
                    "commit": self.source,
                    "lock": self.lock,
                    "cell": name,
                    "run": run,
                    "rust": "1.99.0",
                    "tools": self.record["tools"][toolkit],
                    "baseline": self.record["baselines"][toolkit],
                    "rollback": self.rollback,
                    "completion_test": self.record["completion_tests"][toolkit],
                    "binary": builds[toolkit],
                }
                evidence = (
                    bench_log(header) + safety_log(header["tools"]["sanitizer"])
                    if name.endswith("/full")
                    else ""
                )
                if name.endswith("/driver-only"):
                    row["gpu_digest"] = "a" * 64
                    evidence = DRIVER_LOG
                row["log"] = self.store(
                    json.dumps(header)
                    + "\n"
                    + json.dumps(row)
                    + "\nraw test output\n"
                    + evidence
                )
                rows.append(row)
            self.record["runs"].append(
                {"id": run, "teardown": True, "cents": 120, "rows": rows}
            )

    def store(self, text):
        data = text.encode()
        sha = hashlib.sha256(data).hexdigest()
        (self.root / sha).write_bytes(data)
        return sha

    def sign(self, record):
        candidate = {k: v for k, v in record.items() if k != "runs"}
        path = self.signed("candidate.json", candidate, gate.BUILD_NAMESPACE)
        return self.signed(
            "manifest.json",
            {
                "schema": 5,
                "owner": "reviewer",
                "candidate": gate.digest(path),
                "runs": record["runs"],
            },
            gate.NAMESPACE,
        )

    def signed(self, name, record, namespace):
        path = self.root / name
        path.write_text(json.dumps(record))
        path.with_suffix(".json.sig").unlink(missing_ok=True)
        subprocess.run(
            [
                "ssh-keygen",
                "-q",
                "-Y",
                "sign",
                "-n",
                namespace,
                "-f",
                self.key,
                path,
            ],
            check=True,
        )
        return path

    def check(self):
        gate.verify(
            self.root,
            self.signer,
            self.policy,
            self.source,
            self.lock,
            self.rollback,
            "1.99.0",
        )

    def test_signed_rehearsals(self):
        self.assertEqual(len(self.plan), 18)
        self.sign(self.record)
        self.check()

    def test_trust_and_content(self):
        path = self.sign(self.record)
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "signature"):
            self.check()
        self.sign(self.record)
        self.signer = self.signer.replace("reviewer", "different")
        with self.assertRaises(ValueError):
            self.check()
        self.signer = self.signer.replace("different", "reviewer")
        blob = self.root / self.record["runs"][0]["rows"][0]["log"]
        blob.write_bytes(b"edited")
        with self.assertRaises(ValueError):
            self.check()
        blob.unlink()
        with self.assertRaises((ValueError, OSError)):
            self.check()

    def test_invalid_signed_fields(self):
        for field, value in [
            ("schema", True),
            ("schema", 2),
            ("schema", 3),
            ("schema", 4),
            ("baselines", {}),
            ("baselines", self.record["builds"]),
            ("completion_tests", {}),
            ("completion_tests", self.record["builds"]),
            (
                "tools",
                {"libclang": "18.1", "ptx": "9.0", "sanitizer": "13.2", "mlx": ""},
            ),
            ("commit", "b" * 40),
            ("lock", "0" * 64),
            ("rollback", self.source),
            ("platform", "linux-arm64"),
            ("rust", "1.90.0"),
            ("owner", "other"),
            ("matrix", "d" * 64),
            ("runs", self.record["runs"][:1]),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.sign({**self.record, field: value})
                self.check()

    def test_mutations(self):
        def mutate(edit):
            r = copy.deepcopy(self.record)
            a, b = r["runs"]
            row = next(row for row in b["rows"] if row["cell"].endswith("/full"))
            old_log = row["log"]
            edit(a, b, row)
            if row["log"] == old_log:
                # A consistently signed bad result must fail the policy itself.
                header, _, body = (self.root / old_log).read_text().split("\n", 2)
                summary = json.dumps({k: v for k, v in row.items() if k != "log"})
                row["log"] = self.store(f"{header}\n{summary}\n{body}\n")
            self.sign(r)
            self.check()

        for edit in [
            lambda a, b, r: b.update(id=a["id"]),
            lambda a, b, r: b.update(teardown=False),
            lambda a, b, r: b.update(cents=301),
            lambda a, b, r: b["rows"].pop(),
            lambda a, b, r: b["rows"].append(r),
            lambda a, b, r: r.update(status="unknown"),
            lambda a, b, r: r.update(cell="13.2/A40/580.0.0/full"),
            lambda a, b, r: r.update(binary="a" * 64),
            lambda a, b, r: r.update(skipped=["memcheck"]),
            lambda a, b, r: r["tests"].remove("initcheck"),
            lambda a, b, r: r.update(seconds=3601),
            lambda a, b, r: r.update(warnings=1),
            lambda a, b, r: r.update(errors=False),
            lambda a, b, r: r.update(log=a["rows"][0]["log"]),
            lambda a, b, r: r.update(requests=999),
            lambda a, b, r: r.update(peak_bytes=[1000, 1031, 900]),
            lambda a, b, r: r["timings"].update(p95=[100, 102, 92]),
            lambda a, b, r: r["timings"].update(p95=[100, 103, False]),
            lambda a, b, r: r.update(live_delta=1),
            lambda a, b, r: r.update(rejected_launches=1),
            lambda a, b, r: r["timings"].update(p95=[10000, 10301, 10000]),
        ]:
            with (
                self.subTest(line=edit.__code__.co_firstlineno),
                self.assertRaises(ValueError),
            ):
                mutate(edit)

    def test_parser(self):
        for raw in [b'{"x":0,"x":1}', b'{"a":NaN}', b"[]", b"[" * 2000, b" " * 1048577]:
            with self.assertRaises(ValueError):
                gate.parse(raw)

    def test_invalid_scope(self):
        for changes in [
            {"drivers": ["590.1.1"] * 2},
            {"drivers": ["999.1.1", "600.2.1"]},
            {"toolkits": ["13.2", "12.9"]},
            {"max_seconds": True},
            {"tier": "stalbe"},
        ]:
            with self.assertRaises(ValueError):
                gate.matrix({**self.policy, **changes})

    def checkout(self):
        repo = self.root / "source"
        scripts = repo / "scripts"
        scripts.mkdir(parents=True)
        for file in ("cuda_evidence.py", "release_evidence.py"):
            shutil.copyfile(gate.ROOT / "scripts" / file, scripts / file)

        (scripts / "cuda_peer.py").write_text(
            f"import sys\nprint('{GPU}')\nassert sys.argv[2]=='f'*64\nprint("
            + repr(json.dumps(samples(92, 900)))
            + ")\n"
        )

        def git(*args):
            return subprocess.check_output(
                [
                    "git",
                    "-c",
                    "user.name=Tester",
                    "-c",
                    "user.email=test@example.invalid",
                    "-c",
                    "commit.gpgsign=false",
                    *args,
                ],
                cwd=repo,
                text=True,
            ).strip()

        git("init", "-q")
        lock = repo / "Cargo.lock"
        lock.write_text("version = 4")
        self.lock = gate.digest(lock)
        (repo / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.99.0"')
        git("add", ".")
        git("commit", "-qm", "base")
        self.rollback = git("rev-parse", "HEAD")
        (repo / "Cargo.toml").write_text(
            "[workspace.metadata.cuda]\n"
            + "".join(
                f"{k} = {json.dumps(v)}\n"
                for k, v in {**self.policy, "rollback": self.rollback}.items()
            )
        )
        git("add", "Cargo.toml")
        git("commit", "-qm", "candidate")
        self.source = git("rev-parse", "HEAD")
        self.populate()
        self.sign(self.record)

        def verify(signer, *args):
            return subprocess.run(
                [sys.executable, scripts / "cuda_evidence.py", self.root, *args],
                cwd=repo,
                env={**os.environ, "CUDA_RELEASE_SIGNER": signer},
                capture_output=True,
                text=True,
                check=False,
            )

        return verify, lock

    def test_safety(self):
        verify, _ = self.checkout()
        args = ("--safety", "13.2/A40/590.1.1/full", "trial", "10")
        self.record["tools"]["13.2"]["sanitizer"] = "2026.1.0.0"
        self.record["baselines"]["13.2"] = self.store(
            f"#!/bin/sh\necho '{GPU}'\necho '" + json.dumps(samples(100, 1000)) + "'\n"
        )
        summary = json.dumps(samples(103, 1030))
        self.record["builds"]["13.2"] = self.store(
            """#!/bin/sh
if [ "$1" != hidden ]; then echo "GPU_TOKEN"; fi
if [ "$1" = --bench ]; then echo fixture; echo 'SUMMARY'; exit; fi
if [ "$1" = hidden ]; then test "${CUDA_VISIBLE_DEVICES-unset}" = "" || exit 4; fi
if [ "$1" = --stress ]; then echo "nuvec stress 1000 0 0"; fi
echo "nuvec $1 complete"
""".replace("SUMMARY", summary).replace("GPU_TOKEN", GPU)
        )
        harness = (
            """#!/bin/sh
test "$NUVEC_REQUIRE_GPU" = 1 || exit 11
test "$1" = --exact && test "$2" = cuda::tests::projection_and_failed_completion || exit 12
cat <<'EOF'
"""
            + COMPLETION
            + "EOF\n"
        )
        self.record["completion_tests"]["13.2"] = self.store(harness)
        self.sign(self.record)
        tool = self.root / "compute-sanitizer"
        script = """#!/bin/sh
if [ "$1" = --version ]; then echo "Version 2026.1.0.0 (build 37182542) (public-release)"; exit; fi
echo "========= COMPUTE-SANITIZER"
test "$1" = --tool && test "$3" = --error-exitcode && test "$4" = 42 || exit 5
"$5" "$6" "$7" || exit 6
if [ "$2" = racecheck ]; then
echo "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
else
echo "========= ERROR SUMMARY: 0 errors"
fi
"""
        tool.write_text(script)
        tool.chmod(0o700)
        with unittest.mock.patch.dict(
            os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"]
        ):
            result = verify(self.signer, *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            row = json.loads(result.stdout)
            self.assertEqual(row["status"], "diagnostic")
            self.assertEqual(gate.capture(self.root, row)["run"], "trial")
            self.assertNotIn("tests", row)
            full = verify(self.signer, "--collect", *args[1:])
            self.assertEqual(full.returncode, 0, full.stderr)
            raw = (self.root / json.loads(full.stdout)["log"]).read_bytes()
            self.assertIn(b"== racecheck", raw)
            self.assertIn(COMPLETION.encode(), raw)
            gate.capture(self.root, json.loads(full.stdout))
            original = self.record["completion_tests"]["13.2"]
            for bad in (
                harness.replace(GPU, "nuvec gpu " + "b" * 64),
                harness.replace("faults=8", "faults=0"),
                harness.replace("1 passed", "0 passed"),
                harness + "exit 1",
                "#!/bin/sh\nexit 0",
            ):
                self.record["completion_tests"]["13.2"] = self.store(bad)
                self.sign(self.record)
                rejected = verify(self.signer, *args)
                self.assertIn("Failure capture", rejected.stderr)
                self.assertEqual(rejected.stdout, "")
            self.record["completion_tests"]["13.2"] = original
            self.sign(self.record)
            (self.root / original).write_text("changed")
            self.assertIn("changed candidate binary", verify(self.signer, *args).stderr)
            self.store(harness)
            self.assertIn(b"fixture", raw)
            self.assertNotEqual(
                verify(
                    self.signer, "--safety", "13.2/cpu/none/no-driver", "trial", "10"
                ).returncode,
                0,
            )
            for before, after in [
                ("0 warnings", "1 warning"),
                ("0 errors", "2 errors"),
                ("Version 2026.1.0.0", "Version 2026.1.0.01"),
                ("========= COMPUTE-SANITIZER", "========= Warning: skipped"),
                ("ERROR SUMMARY", "MISSING"),
                ("exit 6", "exit 6; exit 42"),
                ('"$5" "$6" "$7"', "true"),
            ]:
                bad = script.replace(before, after)
                tool.write_text(bad)
                result = verify(self.signer, *args)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("Failure capture", result.stderr)
            # Even a complete passing row cannot bypass a missing workload.
            full = verify(self.signer, "--collect", *args[1:])
            self.assertIn("missing memcheck workload", full.stderr)
            self.assertEqual(full.stdout, "")

    def test_collect(self):
        verify, _ = self.checkout()
        cell = "13.2/cpu/none/no-driver"
        args = ("--collect", cell, "first", "5")
        summary = {
            "cell": cell,
            "status": "pass",
            "tests": self.plan[cell],
            "skipped": [],
            "errors": 0,
            "warnings": 0,
        }

        def runner(body):
            sha = self.store("#!/bin/sh\n" + body)
            self.populate(sha)
            self.sign(self.record)
            return self.root / sha

        body = f"""test "$1" = --cell && test "$2" = {cell} || exit 3
test -d "$CUDA_CACHE_PATH" && test -z "$CUDA_RELEASE_SIGNER" || exit 4
mkdir "$CUDA_CACHE_PATH/first" || exit 5
echo 'raw fixture'
echo '{json.dumps(summary)}'
"""
        binary = runner(body)
        result = verify(self.signer, *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        replay = verify(self.signer, *args)
        self.assertEqual(replay.returncode, 0, replay.stderr)
        row = json.loads(result.stdout)
        header = gate.capture(self.root, row)
        self.assertEqual(header["candidate"], gate.digest(self.root / "candidate.json"))
        self.assertEqual(header["binary"], binary.name)
        self.assertEqual(header["run"], "first")
        self.assertIn(row["seconds"], range(1, int(args[-1]) + 1))
        self.assertEqual(
            row,
            {
                **summary,
                "log": row["log"],
                "binary": binary.name,
                "seconds": row["seconds"],
            },
        )
        self.assertTrue(
            (self.root / row["log"]).read_bytes().endswith(b"raw fixture\n")
        )
        self.record["runs"][0]["rows"][0] = row
        self.sign(self.record)
        review = verify(self.signer)
        self.assertEqual(review.returncode, 0, review.stderr)
        for bad in [
            ("--collect", cell, "first", "3601"),
            ("--collect", "unknown", "first", "1"),
        ]:
            self.assertNotEqual(verify(self.signer, *bad).returncode, 0)
        binary.write_text("changed")
        self.assertIn("changed candidate binary", verify(self.signer, *args).stderr)
        for script, reason in [
            (body + "exit 9", "exit 9"),
            (body.replace('"errors": 0', '"errors": 1'), "failed"),
            (body.replace('"errors": 0', '"seconds": 1, "errors": 0'), "identity"),
            ("echo raw; exec 1>&- 2>&-; sleep 6", "deadline"),
            (body.replace("cpu-recovery", "skip"), "incomplete tests"),
            (body.replace("raw fixture", " "), "empty"),
            (
                body.replace(cell, "wrong", 2).replace("= wrong", f"= {cell}"),
                "identity",
            ),
            ("echo raw; sleep 6", "deadline"),
            ("yes raw", "output limit"),
        ]:
            with self.subTest(reason=reason):
                runner(script)
                result = verify(
                    self.signer, *args[:-1], "1" if reason == "deadline" else "10"
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn(reason, result.stderr)
                path = self.root / result.stderr.strip().split()[-1]
                self.assertEqual(gate.digest(path), path.name)
                self.assertLessEqual(path.stat().st_size, 16 * gate.LIMIT)
                self.assertEqual(
                    json.loads(path.read_bytes().split(b"\n", 2)[1])["status"], "fail"
                )

    def test_candidate_checkout(self):
        verify, lock = self.checkout()
        result = verify(self.signer)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("pinned Ed25519", verify("").stderr)
        dest = self.root / "verified"
        stage = ("--stage", "13.2", dest)
        (self.root / "manifest.json").unlink()
        result = verify(self.signer, *stage)
        self.assertEqual(result.returncode, 0, result.stderr)
        header = json.loads(
            (self.root / self.record["runs"][0]["rows"][0]["log"])
            .read_text()
            .splitlines()[0]
        )
        self.assertEqual(
            json.loads(result.stdout),
            {k: v for k, v in header.items() if k not in ("run", "cell")},
        )
        self.assertEqual(dest.read_bytes(), b"13.2")
        self.assertNotEqual(verify(self.signer).returncode, 0)
        self.assertEqual(dest.stat().st_mode & 0o777, 0o500)
        self.assertNotEqual(verify(self.signer, *stage).returncode, 0)
        dest.unlink()
        self.assertNotEqual(verify(self.signer, "--stage", "13.9", dest).returncode, 0)
        self.assertNotEqual(verify("", *stage).returncode, 0)
        binary = self.root / self.record["builds"]["13.2"]
        binary.write_bytes(b"13.3")
        self.assertNotEqual(verify(self.signer, *stage).returncode, 0)
        self.assertFalse(dest.exists())
        binary.write_bytes(b"13.2")
        lock.write_text("dirty")
        self.assertNotEqual(verify(self.signer, *stage).returncode, 0)
        self.assertFalse(dest.exists())
        self.sign(self.record)
        self.assertNotEqual(verify(self.signer).returncode, 0)

    def test_candidate_binding(self):
        self.sign(self.record)
        path = self.root / "candidate.json"
        candidate = json.loads(path.read_text())
        self.signed("candidate.json", candidate, gate.NAMESPACE)
        with self.assertRaisesRegex(ValueError, "signature"):
            self.check()
        self.signed(
            "candidate.json", dict(reversed(candidate.items())), gate.BUILD_NAMESPACE
        )
        with self.assertRaisesRegex(ValueError, "candidate"):
            self.check()

    def test_summary_binding(self):
        row = next(
            row
            for row in self.record["runs"][0]["rows"]
            if row["cell"].endswith("/full")
        )
        header, summary, body = (self.root / row["log"]).read_text().split("\n", 2)
        for result in (
            {**row, "seconds": 11},
            {**row, "warnings": False},
            {**row, "status": "failed"},
        ):
            result.pop("log")
            row["log"] = self.store(header + "\n" + json.dumps(result) + "\n" + body)
            self.sign(self.record)
            with self.assertRaisesRegex(ValueError, "summary"):
                self.check()
        for suffix in ("", "  \n"):
            row["log"] = self.store(header + "\n" + summary + "\n" + suffix)
            self.sign(self.record)
            with self.assertRaisesRegex(ValueError, "body"):
                self.check()

    def test_sample_reduction(self):
        header = {"binary": "b", "baseline": "a", "tools": {"mlx_digest": "c"}}
        lines = bench_log(header).splitlines()
        for i in range(6):
            row = samples(200, 100 + i)
            row["inclusive"] = [500 + i] + [9999] * 5 + list(range(200, 230))
            lines[3 * i + 2] = json.dumps(row)
        metrics = gate.measurements(("\n" + "\n".join(lines)).encode(), header)
        self.assertEqual(metrics["timings"]["median"], [215] * 3)
        self.assertEqual(metrics["timings"]["p95"], [228] * 3)
        self.assertEqual(metrics["timings"]["cold"], [503] * 3)
        self.assertEqual(metrics["peak_bytes"], [105, 104, 103])

    def test_driver_gpu(self):
        for bad in (
            DRIVER_LOG.replace(GPU, "nuvec gpu " + "b" * 64, 1),
            DRIVER_LOG.replace("warm", "hidden"),
            DRIVER_LOG.replace("NoDevice", "DriverError"),
            DRIVER_LOG.replace(GPU, "", 1),
        ):
            with self.assertRaises(ValueError):
                gate.driver_gpu(bad.encode())
        self.assertEqual(gate.driver_gpu(DRIVER_LOG.encode()), "a" * 64)

    def test_device_identity(self):
        uid = "GPU-00112233-4455-6677-8899-aabbccddeeff"
        self.assertEqual(
            cuda_peer.gpu_digest(uid),
            hashlib.sha256(
                bytes.fromhex("00112233445566778899aabbccddeeff")
            ).hexdigest(),
        )
        for bad in [
            None,
            "",
            "GPU-00112233",
            uid[4:],
            "GPU-00000000-0000-0000-0000-000000000000",
        ]:
            with self.assertRaises(ValueError):
                cuda_peer.gpu_digest(bad)

    def test_cross_gpu_replay(self):
        row = next(
            r for r in self.record["runs"][0]["rows"] if r["cell"].endswith("/full")
        )
        raw = (self.root / row["log"]).read_text()
        self.assertEqual(raw.count(GPU), 13)
        for replacement in [
            "",
            GPU + "\n" + GPU,
            "nuvec gpu " + "b" * 64,
            "nuvec gpu unknown",
        ]:
            row["log"] = self.store(raw.replace(GPU, replacement, 1))
            self.sign(self.record)
            with self.assertRaisesRegex(ValueError, "GPU"):
                self.check()
        first, safety = raw.split("== sanitizer version")
        row["log"] = self.store(
            first
            + "== sanitizer version"
            + safety.replace(GPU, "nuvec gpu " + "c" * 64)
        )
        self.sign(self.record)
        with self.assertRaisesRegex(ValueError, "GPU"):
            self.check()

    def test_performance_capture(self):
        row = next(
            r for r in self.record["runs"][0]["rows"] if r["cell"].endswith("/full")
        )
        raw = (self.root / row["log"]).read_text()
        for bad in (
            raw.replace("bench baseline", "bench mlx"),
            raw.replace("bench candidate ", "bench candidate 0"),
            raw.replace('"inclusive": [103', '"inclusive": [1'),
            raw.replace('"resident": [103, ', '"resident": ['),
            raw.replace('"readback": [51', '"readback": [104'),
            raw.replace('"peak_bytes": 1030', '"peak_bytes": 1010'),
        ):
            self.assertNotEqual(bad, raw)
            row["log"] = self.store(bad)
            self.sign(self.record)
            with self.assertRaises(ValueError):
                self.check()
        row["log"] = self.store(raw)
        self.sign(self.record)
        (self.root / self.record["baselines"]["13.2"]).write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            self.check()

    def test_completion_evidence(self):
        row = next(
            r for r in self.record["runs"][0]["rows"] if r["cell"].endswith("/full")
        )
        raw = (self.root / row["log"]).read_text()
        for bad in (
            "",
            COMPLETION + COMPLETION,
            COMPLETION.replace("0 ignored", "1 ignored"),
            COMPLETION.replace("recovery=ok", "recovery=failed"),
        ):
            row["log"] = self.store(raw.replace(COMPLETION, bad))
            self.sign(self.record)
            with self.assertRaisesRegex(ValueError, "completion"):
                self.check()
        for old, new in (
            ("0 warnings", "1 warning"),
            ("nuvec stress 1000 0 0", "nuvec stress 999 0 0"),
            ("== memcheck", "== initcheck"),
            ("nuvec hidden complete", "skipped"),
            ("Version 13.2", "Version 13.9"),
        ):
            row["log"] = self.store(raw.replace(old, new))
            self.sign(self.record)
            with self.assertRaises(ValueError):
                self.check()
        row["log"] = self.store(raw)
        self.sign(self.record)
        (self.root / self.record["completion_tests"]["13.2"]).write_text("substituted")
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            self.check()

    def test_binary_substitution(self):
        self.sign(self.record)
        path = self.root / self.record["builds"]["13.2"]
        other = path.rename(self.root / "other")
        path.symlink_to(other)
        with self.assertRaises(ValueError):
            self.check()
        path.unlink()
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed evidence"):
            self.check()

    def test_tool_identities(self):
        for key, value in [("mlx", "0.32.5"), ("ptx", "9.1"), ("libclang", "")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                record = copy.deepcopy(self.record)
                record["tools"]["13.3"][key] = value
                self.sign(record)
                self.check()
