#!/usr/bin/env bash
# Everything that needs an NVIDIA GPU: the test suites, the kernels under Compute Sanitizer,
# and nuvec's and MLX's benchmarks. Linux x86-64. Run through
# `scripts/cuda_remote.py session -- bash scripts/cuda_spike.sh`. TESTS_ONLY=1 leaves out the
# benchmarks.
set -euo pipefail
# Without a GPU, tests fail instead of passing unrun.
export NUVEC_REQUIRE_GPU=1 NUVEC_REQUIRE_CUDA=1
if [[ -n ${NVIDIA_TF32_OVERRIDE+x} && ${TESTS_ONLY:-0} != 1 ]]; then
  echo "unset NVIDIA_TF32_OVERRIDE before comparing TF32 modes" >&2
  exit 1
fi
timeout 30 nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv

suites="cuda_spike cuda_arrays gpu_primitives worker_device device_report batcher cuda_models embed score classifier context_memory nuvec_gpu nuvec_core"
built=$(timeout 1800 cargo test --locked --release -p nuvec-gpu -p nuvec-core -p nuvec-lm -p nuvec \
  --features nuvec-gpu/cuda,nuvec-core/cuda,nuvec-lm/cuda,nuvec/cuda --lib --tests --no-run \
  --message-format=json-render-diagnostics |
  python3 -c 'import json, os, sys
found = {}
for m in map(json.loads, sys.stdin):
    if m.get("executable"):
        found[m["target"]["name"]] = os.path.dirname(m["manifest_path"]) + " " + m["executable"]
missing = [name for name in sys.argv[1:] if name not in found]
if missing:
    sys.exit("missing CUDA suites: " + " ".join(missing))
for name in sys.argv[1:]:
    print(name, found[name])' $suites)

# run SUITE [COMMAND...]: the suite, in its package, one test at a time.
run() {
  local name path binary
  read -r name path binary <<< "$(grep "^$1 " <<< "$built")"
  shift
  (cd "$path" && timeout 1800 "$@" "$binary" --test-threads=1)
}
for suite in $suites; do
  echo "== $suite"
  run "$suite"
done
echo "== no visible GPU"
for suite in worker_device cuda_arrays; do
  CUDA_VISIBLE_DEVICES="" NUVEC_REQUIRE_GPU=0 NUVEC_REQUIRE_CUDA=0 run "$suite"
done

# The sanitizer is not part of the driver. NVIDIA publishes it apart from the toolkit.
if ! command -v compute-sanitizer > /dev/null; then
  archive=cuda_sanitizer_api-linux-x86_64-13.0.85-archive
  curl -sSfL --retry 3 -o "/tmp/$archive.tar.xz" \
    "https://developer.download.nvidia.com/compute/cuda/redist/cuda_sanitizer_api/linux-x86_64/$archive.tar.xz"
  echo "8eeba425f66fdd17e78d0dff49baa8b3e4599fc0579984eab7ad9c486a95ebf2  /tmp/$archive.tar.xz" | sha256sum -c -
  tar -xJf "/tmp/$archive.tar.xz" -C /tmp
  PATH="/tmp/$archive/compute-sanitizer:$PATH"
fi
for tool in memcheck initcheck synccheck racecheck; do
  for suite in cuda_spike cuda_arrays; do
    echo "== $tool $suite"
    run "$suite" compute-sanitizer --tool "$tool" --error-exitcode 42 --print-limit 5
  done
done
if [[ ${TESTS_ONLY:-0} == 1 ]]; then exit 0; fi

timeout 900 cargo build --locked --release -p nuvec-gpu --features cuda --example cuda_bench
echo "== nuvec benchmark"
timeout 900 ./target/release/examples/cuda_bench
echo "== MLX benchmark (full f32)"
timeout 120 python3 -m venv /root/mlx > /dev/null
timeout 600 /root/mlx/bin/pip install -q 'mlx[cuda13]==0.33.0' 2>&1 | tail -2
MLX_ENABLE_TF32=0 timeout 900 /root/mlx/bin/python scripts/bench_cuda.py --gemm all
echo "== MLX, TF32 enabled"
MLX_ENABLE_TF32=1 timeout 600 /root/mlx/bin/python scripts/bench_cuda.py --gemm float32
