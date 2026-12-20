#!/usr/bin/env bash
# Build and test a CUDA wheel, or check the same bytes with or without a driver.
set -euo pipefail
fail() { echo "$*" >&2; exit 1; }
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
destination=
wheel=
mode=${1:-}
target=$(bash "$(dirname "${BASH_SOURCE[0]}")/stage-cuda.sh" --version)
if [[ $# == 3 && ( $mode == --driver-only || $mode == --no-driver ) ]]; then
    name=${2##*/}
    [[ $name =~ ^nuvec-[0-9]+\.[0-9]+\.[0-9]+\+cu13-cp[0-9]+-abi3-manylinux_2_28_x86_64\.whl$ ]] || fail "expected a +cu13 manylinux_2_28_x86_64 nuvec wheel"
    [[ -f $2 && ! -L $2 ]] || fail "expected a regular wheel file"
    [[ ${name%%-cp*} == "nuvec-$target" ]] || fail "expected workspace version $target"
    wheel="$out/$name"
    limit=2147483648
    size=$(wc -c < "$2")
    (( size <= limit )) || fail "wheel exceeds size limit"
    head -c "$limit" < "$2" > "$wheel"
    (( $(wc -c < "$wheel") == size )) || fail "wheel changed size during copy"
    actual=$(sha256sum < "$wheel")
    [[ ${actual%% *} == "$3" ]] || fail "wheel SHA-256 mismatch"
    for tool in nvcc tileiras ptxas; do
        if command -v "$tool" >/dev/null; then fail "CUDA toolkit detected ($tool)"; fi
    done
    if compgen -G '/usr/local/cuda*' >/dev/null || [[ -d /opt/cuda ]]; then
        fail "CUDA toolkit directory detected"
    fi
elif [[ $# == 2 && $1 == --output ]]; then
    [[ -n $2 && ! -e $2 ]] || fail "choose a new output directory"
    destination="$PWD/$2"
    if [[ $2 == /* ]]; then destination=$2; fi
elif (( $# != 0 )); then
    fail "usage: bash python/check-cuda.sh [--output NEW_DIR | --driver-only WHEEL SHA256 | --no-driver WHEEL SHA256]"
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $mode != --no-driver ]]; then
    nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
fi
python3 -m venv "$out/env"
export PATH="$out/env/bin:$PATH"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PYTEST_ADDOPTS
python -m pip install -q --only-binary=:all: "numpy>=1.26" pytest
if [[ -z ${wheel:-} ]]; then
    export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-$(sed -n 's/^channel = "\(.*\)"/\1/p' rust-toolchain.toml)}"
    rustc --version
    python -m pip install -q "maturin>=1.16,<2" ziglang==0.14.1 auditwheel
    bash python/stage-cuda.sh "$out/source"
    export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
    maturin build --release --locked -m "$out/source/python/Cargo.toml" --features cuda --zig --auditwheel check --compatibility manylinux_2_28 -i python --out "$out"
    wheels=("$out"/nuvec-"$target"-cp*-abi3-manylinux_2_28_x86_64.whl)
    [[ ${#wheels[@]} == 1 && -f ${wheels[0]} ]] || fail "expected one manylinux_2_28_x86_64 wheel"
    wheel=${wheels[0]}
    auditwheel show "$wheel"
fi
sha256sum "$wheel"
python -m pip install --no-deps --no-index "$wheel"
export NUVEC_CUDA_TF32=0
unset NUVEC_CUDA_GEMM_TILES
expected=no_device
if [[ $mode == --no-driver ]]; then
    expected=driver_error
fi
if CUDA_VISIBLE_DEVICES="" python -m nuvec --check cuda --json > "$out/hidden.json"; then
    fail "CUDA check passed with devices hidden"
else
    [[ $? == 1 ]] || fail "CUDA check did not report unavailability"
fi
CUDA_VISIBLE_DEVICES="" python -m pytest -p no:cacheprovider -q python/tests/test_cli.py::test_packed_check
python -m nuvec --check cpu --json
CUDA_VISIBLE_DEVICES="" python - "$expected" "$out/hidden.json" "$target" <<'PY'
import json
from importlib.metadata import version
import sys
import nuvec as nv
assert nv.__version__ == version("nuvec") == sys.argv[3]
assert nv.__version__.endswith("+cu13")
reports = nv.device_report()
with open(sys.argv[2]) as stream:
    hidden = json.load(stream)
assert hidden["devices"] == [r._asdict() for r in reports], hidden
assert hidden["check"] == {"backend": "cuda", "status": "unavailable"}, hidden
report = reports[2]
print(report)
assert report.array_support and report.status == sys.argv[1], report
try:
    with nv.device("cuda"):
        raise AssertionError("CUDA selected without a device")
except RuntimeError as err:
    assert report.status in str(err) and report.action in str(err)
    assert "Still using 'cpu'." in str(err)
assert nv.current_device() == "cpu"
assert (nv.array([2.0]) * 3).item() == 6.0
PY
# Require both failure modes before installing the optional provider.
unset NUVEC_REQUIRE_GPU
python -I -c 'from importlib.util import find_spec; assert find_spec("ml_dtypes") is None'
bf16_cli=python/tests/test_bfloat16.py::test_installed_bfloat16_check
CUDA_VISIBLE_DEVICES="" python -m pytest -p no:cacheprovider -q "$bf16_cli"
python -m pip install -q --only-binary=:all: "${wheel}[bf16]"
python -m pip check
python -I -c 'import ml_dtypes, numpy, sys; print(sys.version, numpy.__version__, ml_dtypes.__version__)'
CUDA_VISIBLE_DEVICES="" python -m pytest -p no:cacheprovider -q "$bf16_cli"
if [[ $mode == --no-driver ]]; then
    python -m pytest -p no:cacheprovider -q python/tests
    exit 0
fi
python -m nuvec --check cuda --json
python -m nuvec --check cuda --workload packed --json
python -m nuvec --check cuda --workload bf16 --json
NUVEC_REQUIRE_GPU=1 python -m pytest -p no:cacheprovider -q python/tests/test_cuda.py python/tests/test_cli.py::test_packed_check \
    python/tests/test_bfloat16.py::test_bfloat16_projection \
    python/tests/test_nuvec.py::test_device_report \
    python/tests/test_nuvec.py::test_causal_gqa \
    python/tests/test_nuvec.py::test_report_names_round_trip
if [[ $mode != --driver-only ]]; then
    NUVEC_REQUIRE_GPU=1 python -m pytest -p no:cacheprovider -q \
        'python/tests/test_bfloat16.py::test_pending_device_scalar[cuda]' \
        'python/tests/test_bfloat16.py::test_numpy_out_float[cuda]' \
        python/tests/test_bfloat16.py::test_cuda_half_product
fi
if [[ -n $destination ]]; then
    mkdir -- "$destination"
    cp "$wheel" "$destination/"
fi
