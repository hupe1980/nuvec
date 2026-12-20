#!/usr/bin/env bash
# The CUDA runtime on a GPU pod: differential tests, nuvec's benchmark (with a
# GEMM tile sweep) and MLX's on the same GPU. Run through
# `scripts/cuda_remote.py session -- bash scripts/cuda_spike.sh` (TESTS_ONLY=1: the tests and
# sanitizer checks only). Every step has a timeout.
set -euo pipefail
export NUVEC_REQUIRE_GPU=1 NUVEC_REQUIRE_CUDA=1 NUVEC_CUDA_TF32=0
unset NUVEC_CUDA_GEMM_TILES
if [[ -n ${NVIDIA_TF32_OVERRIDE+x} && ${TESTS_ONLY:-0} != 1 ]]; then
  echo "unset NVIDIA_TF32_OVERRIDE before comparing TF32 modes" >&2
  exit 1
fi
# A misspelled Rust test filter succeeds with zero cases. Fail before timing.
require_case() {
  if grep -Fxq "$1: test" <<< "$ignored"; then
    echo "ignored CUDA test: $1" >&2
    exit 1
  fi
  grep -Fxq "$1: test" <<< "$tests" || { echo "missing CUDA test: $1" >&2; exit 1; }
}
timeout 30 nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
T=$(timeout 900 cargo build --locked --release -p nuvec-gpu --features cuda --test cuda_spike --message-format=json-render-diagnostics |
  python3 -c 'import json,sys
paths = [m["executable"] for m in map(json.loads, sys.stdin) if m.get("executable") and m["target"]["name"] == "cuda_spike"]
path, = paths
print(path)')
test -x "$T"
echo "== tests (one process each)"
tests=$(timeout 60 "$T" --list)
ignored=$(timeout 60 "$T" --list --ignored)
kernel_tests=(
  elementwise_matches_the_cpu
  strided_and_broadcast_operands_match_the_cpu
  row_sums_match_the_cpu
  tile_gemm_matches_the_cpu
  invalid_views_fail_before_dispatch
  projection_bias_and_row_sum_match_the_cpu
  full_precision_gemm_reuses_tiles
  small_batch_products
  patch_projection_row_tails
  tall_projection_row_tails
  encoder_input_bounds
  attention_row_tails
  attention_bounds
  packed_bounds
  cached_grouped_attention
)
for t in "${kernel_tests[@]}"; do
  require_case "$t"
  timeout 600 "$T" "$t" --exact --nocapture
done
echo "== tests in one process"
timeout 600 "$T" --test-threads=1
echo "== compute-sanitizer memcheck (FR-014)"
timeout 900 compute-sanitizer --tool memcheck --error-exitcode 42 --print-limit 5 "$T" --test-threads=1
for tool in initcheck synccheck racecheck; do
  for case_name in full_precision_gemm_reuses_tiles small_batch_products tall_projection_row_tails attention_row_tails; do
    timeout 600 compute-sanitizer --tool "$tool" --error-exitcode 42 --print-limit 5 \
      "$T" "$case_name" --exact
  done
done
echo "== CUDA arrays and completion failures"
for target in cuda_arrays lib worker_device device_report; do
  package=nuvec-core
  if [[ $target == worker_device || $target == device_report ]]; then package=nuvec; fi
  args=(--test "$target")
  filter=(--nocapture)
  if [[ $target == lib ]]; then args=(--lib); filter=(cuda::tests); fi
  T=$(timeout 900 cargo test --locked --release -p "$package" --features cuda "${args[@]}" --no-run --message-format=json-render-diagnostics |
    python3 -c 'import json,sys
path, = [m["executable"] for m in map(json.loads, sys.stdin) if m.get("executable")]
print(path)')
  tests=$(timeout 60 "$T" --list)
  ignored=$(timeout 60 "$T" --list --ignored)
  if [[ $target == cuda_arrays ]]; then
    for name in hidden_device profile_attention token_rows_and_decode readback_snapshots packed_projection half_products cache_writes scalar_zero_reuse rejects_before_launch upload_checks_extent_and_owns_bytes \
                upload_from_mapped_offset refused_upload_is_a_failed_array \
                allocation_failure_does_not_poison_next_graph views_and_empty_rows reuses_weights_across_requests projection_oracle; do
      require_case "hardware::$name"
    done
    CUDA_VISIBLE_DEVICES="" timeout 60 "$T" hardware::hidden_device --exact
  elif [[ $target == device_report ]]; then
    require_case diagnostics_do_not_allocate_tensors
  elif [[ $target == worker_device ]]; then
    require_case resolve_worker
    require_case cuda_probe
    CUDA_VISIBLE_DEVICES="" NUVEC_REQUIRE_GPU=0 timeout 60 "$T" --test-threads=1
  else
    require_case cuda::tests::projection_and_failed_completion
  fi
  timeout 900 compute-sanitizer --tool memcheck --error-exitcode 42 "$T" "${filter[@]}" --test-threads=1
done
# Strict submission checks the actual driver, device and math mode again.
if [[ -n ${CUDA_PROFILE_GPU:-} ]]; then
  case "$CUDA_PROFILE_GPU" in
    A40|L4) ;;
    *) echo "CUDA_PROFILE_GPU must be A40 or L4" >&2; exit 1 ;;
  esac
  timeout 900 cargo build --locked --release -p nuvec --features cuda --example cuda_qualify
  probe=target/release/examples/cuda_qualify
  cell="13.2/$CUDA_PROFILE_GPU/595.112.07/full"
  env -u NUVEC_CUDA_TF32 timeout 120 "$probe" --stress "$cell"
  CUDA_VISIBLE_DEVICES="" timeout 60 "$probe" hidden "$cell"
  for tool in memcheck initcheck synccheck racecheck; do
    env -u NUVEC_CUDA_TF32 timeout 120 compute-sanitizer --tool "$tool" --error-exitcode 42 "$probe" --kernels "$cell"
  done
fi
# Function lookup deliberately requests an absent symbol. Run outside API sanitization.
for case_name in cuda::device::tests::function_identity cuda::memory::tests::zero_checkout; do
  timeout 600 cargo test --release --locked -p nuvec-gpu --features cuda --lib "$case_name" -- --exact |
    grep -F "test $case_name ... ok"
done

if [[ ${TESTS_ONLY:-0} == 1 ]]; then exit 0; fi
timeout 900 cargo build --locked --release -p nuvec-gpu --features cuda --example cuda_bench
echo "== nuvec benchmark (full f32)"
timeout 900 ./target/release/examples/cuda_bench 2>&1 | grep -E '^\{|panicked|Error'
echo "== nuvec f32, TF32"
NUVEC_CUDA_TF32=1 timeout 600 ./target/release/examples/cuda_bench gemm f32 2>&1 | grep -E '^\{|panicked|Error'
echo "== tile sweep (4096 and 8192)"
sweep() { # sweep <dtype> <env> <tiles...>
  local d=$1 env=$2; shift 2
  for t in "$@"; do for n in 4096 8192; do
    env ${env:+"$env"} NUVEC_CUDA_GEMM_TILES="$t" timeout 300 ./target/release/examples/cuda_bench sweep "$d" "$n" 2>&1 \
      | grep -E '"Gemm"|panicked|Error' | sed "s/^/$t $d ${env:-} /"
  done; done
}
sweep f16 "" 128,128,32 128,64,32 64,128,32 128,128,16 64,64,32
sweep f32 "NUVEC_CUDA_TF32=1" 64,64,32 64,128,32 128,64,32 128,128,16 64,64,16
sweep f32 "" 64,64,32 64,128,32 128,64,32 128,128,16 64,64,16
echo "== MLX benchmark (full f32)"
timeout 120 python3 -m venv /root/mlx >/dev/null
timeout 600 /root/mlx/bin/pip install -q 'mlx[cuda13]==0.33.0' 2>&1 | tail -2
MLX_ENABLE_TF32=0 timeout 900 /root/mlx/bin/python scripts/bench_cuda.py --gemm all
echo "== MLX, TF32 enabled"
MLX_ENABLE_TF32=1 timeout 600 /root/mlx/bin/python scripts/bench_cuda.py --gemm float32
