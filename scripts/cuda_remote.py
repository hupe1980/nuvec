#!/usr/bin/env python3
"""Runs commands on a RunPod NVIDIA GPU against the current Git commit (the CUDA backend's
hardware gate: nuvec's maintainer machine is a Mac).

    scripts/cuda_remote.py up [--gpu ampere|hopper|"<type>,<type>"] [--secure]
    scripts/cuda_remote.py sync                 # sync committed build inputs and scripts
    scripts/cuda_remote.py run -- <command>     # in the synced tree, streamed
    scripts/cuda_remote.py ssh                  # print the ssh command
    scripts/cuda_remote.py down                 # terminate the pod
    scripts/cuda_remote.py session --gpu ... -- <command>   # up, sync, run, down

The API key comes from RUNPOD_API_KEY (or a `.env` file at the repository root) and is
never printed. State lives under .qualification/cuda-remote. Session cleanup verifies
termination. After a hard interruption, check the dashboard and retry `down`.
Startup waits up to 480 seconds after allocation. Use --ready-timeout to change this.
Commit changes before syncing. NUVEC_REMOTE_SRC may point to another Git checkout.
"""

import argparse
import base64
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / ".qualification" / "cuda-remote"
GRAPHQL = "https://api.runpod.io/graphql"
# No CUDA toolkit: the host adds the driver, and nuvec needs nothing else.
IMAGE = "ubuntu:24.04"
REMOTE = "/workspace/nuvec"
# Ampere cards (sm_86). Prices vary by host and cloud.
AMPERE = (
    "NVIDIA GeForce RTX 3090,NVIDIA RTX A5000,NVIDIA RTX A4000,NVIDIA A40,"
    "NVIDIA RTX A6000,NVIDIA GeForce RTX 3090 Ti"
)
HOPPER = "NVIDIA H100 PCIe,NVIDIA H100 80GB HBM3,NVIDIA H100 NVL"
# The tree to sync: this repository, or NUVEC_REMOTE_SRC.
SRC = Path(os.environ.get("NUVEC_REMOTE_SRC", ROOT)).resolve()
# The container installs sshd and the build tools, then waits; RunPod injects PUBLIC_KEY.
START = (
    "set -eo pipefail; export DEBIAN_FRONTEND=noninteractive; apt-get -o Acquire::Retries=3 update -qq; "
    "apt-get -o Acquire::Retries=3 install -y -qq openssh-server rsync curl git ca-certificates build-essential "
    "pkg-config python3 python3-venv >/dev/null; mkdir -p /root/.ssh /run/sshd; "
    'echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys; chmod 700 /root/.ssh; '
    "chmod 600 /root/.ssh/authorized_keys; /usr/sbin/sshd; "
    "curl --retry 3 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.97.0 --component rustfmt,clippy "
    ">/dev/null; "
    "drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); "
    'echo "export NUVEC_DRIVER=$drv" > /root/.nuvec_env; '
    "touch /root/.ready; sleep infinity"
)

# The deploy mutation (the REST create endpoint refuses this account's requests).
DEPLOY = """mutation($input: PodFindAndDeployOnDemandInput) {
  podFindAndDeployOnDemand(input: $input) { id costPerHr machine { gpuDisplayName } }
}"""
STATUS = """query($id: String!) {
  pod(input: {podId: $id}) { desiredStatus runtime { ports { ip isIpPublic privatePort publicPort } } }
}"""


def key() -> str:
    k = os.environ.get("RUNPOD_API_KEY")
    if not k and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("RUNPOD_API_KEY="):
                k = line.split("=", 1)[1].strip().strip('"')
    if not k:
        sys.exit("RUNPOD_API_KEY is not set (environment or .env)")
    return k


def graphql(query: str, variables: dict, *, timeout: float = 60) -> dict:
    req = urllib.request.Request(
        GRAPHQL,
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={
            "Authorization": f"Bearer {key()}",
            "Content-Type": "application/json",
            "User-Agent": "nuvec-cuda-remote/1",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def state() -> dict:
    p = STATE / "pod.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save(s: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    tmp = STATE / "pod.tmp"
    tmp.write_text(json.dumps(s, indent=2))
    tmp.replace(STATE / "pod.json")


def ssh_key() -> Path:
    k = STATE / "id_ed25519"
    if not k.exists():
        STATE.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ssh-keygen",
                "-q",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                "nuvec-cuda-remote",
                "-f",
                str(k),
            ],
            check=True,
        )
    return k


def ssh_args(s: dict) -> list[str]:
    return [
        "ssh",
        "-i",
        str(ssh_key()),
        "-p",
        str(s["port"]),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        f"UserKnownHostsFile={STATE / 'hosts'}",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "BatchMode=yes",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ServerAliveInterval=30",
        f"root@{s['ip']}",
    ]


def up(
    gpu: str, secure: bool, ready_timeout: int = 480, max_hourly: float | None = None
) -> dict:
    """Allocate at most one pod. The caller owns cleanup if startup fails."""
    if ready_timeout <= 0:
        raise ValueError("ready timeout must be positive")
    gpu = {"ampere": AMPERE, "hopper": HOPPER}.get(gpu, gpu)
    if state().get("id"):
        sys.exit(f"a pod is recorded already ({state()['id']}); run `down` first")
    pub = (ssh_key().with_suffix(".pub")).read_text().strip()
    script = base64.b64encode(START.encode()).decode()
    pod, errors = None, []
    for g in [g.strip() for g in gpu.split(",")]:
        r = graphql(
            DEPLOY,
            {
                "input": {
                    "name": "nuvec-cuda",
                    "imageName": IMAGE,
                    "gpuTypeId": g,
                    "gpuCount": 1,
                    "cloudType": "SECURE" if secure else "ALL",
                    "containerDiskInGb": 60,
                    "volumeInGb": 0,
                    "minVcpuCount": 4,
                    "minMemoryInGb": 16,
                    "ports": "22/tcp",
                    "supportPublicIp": True,
                    # MLX's CUDA wheel and the sanitizer need this driver.
                    "allowedCudaVersions": ["13.0", "13.1", "13.2"],
                    "env": [
                        {"key": "PUBLIC_KEY", "value": pub},
                        {"key": "NUVEC_START", "value": script},
                    ],
                    "dockerArgs": "bash -c 'echo $NUVEC_START | base64 -d | bash'",
                }
            },
        )
        pod = (r.get("data") or {}).get("podFindAndDeployOnDemand")
        if pod:
            break
        reason = next((e.get("message") for e in r.get("errors") or []), None)
        errors.append(f"{g}: {str(reason or 'deployment refused')[:200]}")
    if not pod:
        sys.exit("no pod available:\n  " + "\n  ".join(errors))
    if not pod.get("id"):
        sys.exit("Missing pod ID. Check the RunPod dashboard before retrying.")
    s = {
        "id": pod["id"],
        "gpu": (pod.get("machine") or {}).get("gpuDisplayName", g),
        "cost": pod.get("costPerHr"),
    }
    save(s)
    rate = s["cost"]
    if r.get("errors") or type(rate) not in (int, float) or not 0 < rate < math.inf:
        sys.exit("Incomplete allocation response. Stopping startup.")
    if max_hourly is not None and rate > max_hourly:
        sys.exit(f"Allocated rate ${rate}/h exceeds --max-hourly ${max_hourly}.")
    print(
        f"pod {s['id']} created ({s['gpu']}, ${s['cost']}/h); waiting for ssh",
        flush=True,
    )
    reason = "no public SSH endpoint"
    deadline = time.monotonic() + ready_timeout
    while (remaining := deadline - time.monotonic()) > 0:
        response = graphql(STATUS, {"id": s["id"]}, timeout=min(remaining, 60))
        if response.get("errors"):
            sys.exit("Cannot check RunPod startup status.")
        pod = (response.get("data") or {}).get("pod") or {}
        ports = (pod.get("runtime") or {}).get("ports") or []
        ssh = next(
            (x for x in ports if x["privatePort"] == 22 and x["isIpPublic"]), None
        )
        remaining = deadline - time.monotonic()
        if not ssh:
            reason = "no public SSH endpoint"
        elif remaining > 0:
            s.update(ip=ssh["ip"], port=ssh["publicPort"])
            save(s)
            try:
                probe = subprocess.run(
                    ssh_args(s) + ["test -f /root/.ready"],
                    check=False,
                    capture_output=True,
                    timeout=min(remaining, 15),
                )
            except subprocess.TimeoutExpired:
                reason = "SSH probe timed out"
            else:
                if probe.returncode == 0 and time.monotonic() < deadline:
                    print("CUDA host ready", flush=True)
                    return s
                if probe.returncode == 0:
                    reason = "startup completed after the deadline"
                elif probe.returncode == 1:
                    reason = "SSH connected but setup did not finish"
                else:
                    reason = "SSH connection failed"
        time.sleep(max(0, min(10, deadline - time.monotonic())))
    sys.exit(f"CUDA host was not ready within {ready_timeout} seconds ({reason}).")


def export_sources(dest: Path) -> None:
    """Export a fixed commit. Never traverse the local working tree for uploads."""
    paths = [
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "crates",
        "python",
        "javascript",
        "README.md",
        "LICENSE-MIT",
        "LICENSE-APACHE",
        "THIRD_PARTY_NOTICES",
        "scripts/cuda_spike.sh",
        "scripts/bench_cuda.py",
    ]
    revision = subprocess.check_output(
        ["git", "-C", SRC, "rev-parse", "HEAD"], text=True
    ).strip()
    # Export optional benchmarks and their local imports from the same commit.
    optional = [
        "scripts/cuda_projection.py",
        "scripts/benchmarks/packed.py",
        "scripts/benchmarks/speech_wer.py",
    ]
    # HEAD may predate the forecasting directory. Keep both lists explicit.
    forecasting = (
        "chronos_patch.py",
        "chronos_forecast.py",
        "chronos2.py",
        "chronos_evidence.py",
        "chronos_profile.py",
        "measure_process.py",
    )
    for directory in ("scripts/forecasting", "scripts"):
        optional.extend(f"{directory}/{name}" for name in forecasting)
    present = subprocess.check_output(
        ["git", "-C", SRC, "ls-tree", "--name-only", revision, *optional], text=True
    ).splitlines()
    paths.extend(name for name in optional if name in present)
    print(f"syncing {revision}", flush=True)
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "-C", SRC, "archive", revision, *paths], stdout=archive, check=True
        )
        archive.seek(0)
        subprocess.run(["tar", "-xf", "-", "-C", dest], stdin=archive, check=True)


def source_checksums(root: Path) -> bytes:
    """Build a GNU sha256sum checklist for the committed upload."""
    lines = []
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if (
            path.is_symlink()
            or any(c in name for c in "\r\n\\")
            or path.name.startswith(".env")
            or path.name.endswith(".pem")
            or name == "target"
        ):
            raise ValueError(f"Unexpected CUDA source path: {name!r}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Expected regular file: {name!r}")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        lines.append(f"{digest}  ./{name}\n")
    if not lines:
        raise ValueError("Empty CUDA source export")
    return "".join(lines).encode()


DRIVER = re.compile(r"[0-9]{3}\.[0-9]{1,3}\.[0-9]{1,3}")


def check_driver(host: dict, expected: str) -> None:
    """Reject an unsuitable session before exporting any source files."""
    query = "nvidia-smi --query-gpu=driver_version --format=csv,noheader"
    try:
        result = subprocess.run(
            ssh_args(host) + [query], capture_output=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        sys.exit("CUDA driver query failed before upload.")
    observed = result.stdout.decode("ascii", errors="replace").removesuffix("\n")
    if result.returncode or not DRIVER.fullmatch(observed):
        sys.exit("Expected one NVIDIA driver version before upload.")
    if observed != expected:
        sys.exit(
            f"Expected NVIDIA driver {expected}, found {observed}. Skipping upload."
        )


def check_gpu(host: dict) -> None:
    """Reject a host whose driver cannot initialise CUDA (`nvidia-smi` may still work)."""
    probe = (
        "source /root/.nuvec_env; python3 -c 'import ctypes; "
        'raise SystemExit(ctypes.CDLL("libcuda.so.1").cuInit(0) != 0)\''
    )
    try:
        result = subprocess.run(
            ssh_args(host) + [probe], capture_output=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        sys.exit("CUDA probe failed before upload.")
    if result.returncode:
        sys.exit("CUDA does not initialise on this host. Skipping upload; try again.")


def sync() -> None:
    s = state()
    subprocess.run(ssh_args(s) + [f"mkdir -p {REMOTE}"], check=True)
    ssh = shlex.join(ssh_args(s)[:-1])
    with tempfile.TemporaryDirectory() as tmp:
        export_sources(Path(tmp))
        checksums = source_checksums(Path(tmp))
        subprocess.run(
            [
                "rsync",
                "-az",
                "--checksum",
                "--delete",
                "--safe-links",
                "-e",
                ssh,
                "--exclude",
                "/target/",
                "--exclude",
                ".env*",
                "--exclude",
                "*.pem",
                f"{tmp}/",
                f"root@{s['ip']}:{REMOTE}/",
            ],
            check=True,
        )

        subprocess.run(
            ssh_args(s) + [f"cd {REMOTE} && sha256sum --check --strict --quiet -"],
            input=checksums,
            check=True,
        )


def run(cmd: list[str]) -> int:
    s = state()
    line = (
        f"set -e; source /root/.cargo/env; source /root/.nuvec_env; cd {REMOTE}; "
    ) + " ".join(shlex.quote(c) for c in cmd)
    return subprocess.run(ssh_args(s) + [line], check=False).returncode


def present(pod_id: str) -> bool:
    result = graphql("query { myself { pods { id } } }", {})
    if result.get("errors"):
        raise RuntimeError(
            "Cannot verify RunPod state. Check the dashboard and retry down."
        )
    return any(p["id"] == pod_id for p in result["data"]["myself"]["pods"])


def down() -> None:
    pod_id = state().get("id")
    if not pod_id:
        return
    if present(pod_id):
        graphql(
            "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }",
            {"input": {"podId": pod_id}},
        )
        for _ in range(5):
            if not present(pod_id):
                break
            time.sleep(2)
        else:
            sys.exit("Termination unconfirmed. Check the dashboard and retry down.")
    for name in ("hosts", "id_ed25519", "id_ed25519.pub", "pod.json"):
        (STATE / name).unlink(missing_ok=True)
    print("pod termination confirmed", flush=True)


def terminate(_signal, _frame):
    raise SystemExit(128 + signal.SIGTERM)


def work_expired(_signal, _frame):
    print(
        "Upload or command exceeded --work-timeout. Terminating pod.", file=sys.stderr
    )
    raise SystemExit(124)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Paid RunPod host. Sync exports committed build inputs from HEAD."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("up", "session"):
        p = sub.add_parser(name)
        p.add_argument(
            "--gpu", default=AMPERE, help="GPU types, comma-separated (any one)"
        )
        p.add_argument(
            "--secure", action="store_true", help="secure cloud (default community)"
        )
        p.add_argument(
            "--ready-timeout",
            type=int,
            default=480,
            metavar="SECONDS",
            help="wait for a usable host after allocation (default 480, no replacement pod)",
        )
        if name == "session":
            p.add_argument(
                "--max-hourly",
                type=float,
                metavar="USD",
                help="terminate if the allocated hourly rate exceeds this price",
            )
            p.add_argument(
                "--work-timeout",
                type=int,
                metavar="SECONDS",
                help="limit sync and execution together after startup",
            )
            p.add_argument(
                "--require-driver",
                metavar="VERSION",
                help="check the exact NVIDIA driver after allocation and before upload",
            )
            p.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("sync")
    r = sub.add_parser("run")
    r.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("ssh")
    sub.add_parser("down")
    a = ap.parse_args()
    if a.cmd in ("sync", "run", "ssh") and not state().get("port"):
        ap.error("no SSH endpoint recorded. Start a pod with up first.")
    if a.cmd in ("session", "run"):
        if a.command[:1] == ["--"]:
            a.command = a.command[1:]
        if not a.command:
            ap.error("provide a command after --")
    if a.cmd in ("up", "session") and a.ready_timeout <= 0:
        ap.error("--ready-timeout must be a positive number of seconds")
    if a.cmd == "session":
        if a.require_driver is not None and not DRIVER.fullmatch(a.require_driver):
            ap.error("--require-driver expects a release such as 595.112.07")
        if a.max_hourly is not None and not 0 < a.max_hourly < math.inf:
            ap.error("--max-hourly must be a positive finite USD amount")
        if a.work_timeout is not None and not 0 < a.work_timeout <= 2**31 - 1:
            ap.error("--work-timeout must be between 1 and 2147483647 seconds")
    if a.cmd in ("up", "session") and state().get("id"):
        ap.error("a pod is already recorded. Use run or down.")
    if a.cmd == "sync":
        sync()
    elif a.cmd == "run":
        sys.exit(run(a.command))
    elif a.cmd == "ssh":
        print(" ".join(shlex.quote(x) for x in ssh_args(state())))
    elif a.cmd == "down":
        down()
    else:
        previous = signal.signal(signal.SIGTERM, terminate)
        keep = False
        try:
            host = up(a.gpu, a.secure, a.ready_timeout, getattr(a, "max_hourly", None))
            if a.cmd == "up":
                keep = True
                return
            if a.work_timeout:
                old_alarm = signal.signal(signal.SIGALRM, work_expired)
            try:
                if a.work_timeout:
                    signal.alarm(a.work_timeout)
                if a.require_driver:
                    check_driver(host, a.require_driver)
                check_gpu(host)
                sync()
                code = run(a.command)
            finally:
                if a.work_timeout:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, old_alarm)
        finally:
            try:
                if not keep:
                    down()
            finally:
                signal.signal(signal.SIGTERM, previous)
        sys.exit(code)


if __name__ == "__main__":
    legacy = ROOT / "target" / "cuda-remote"
    if (legacy / "pod.json").exists():
        STATE = legacy
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another CUDA remote command is active")
        main()
