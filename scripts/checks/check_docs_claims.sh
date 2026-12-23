#!/usr/bin/env bash
# Rejected phrases in the public docs: claims the code does not keep (weights of
# unaligned checkpoints are copied once, and quantization has no 7-bit width).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if git grep --untracked -n -E 'Zero-copy weights\.|Weights are memory-mapped, not copied|1–8 bit' \
    -- README.md javascript/README.md python/README.md 'crates/*/src/lib.rs' site/content site/templates site/data; then
    echo "✗ rejected claims in the docs (above)" >&2
    exit 1
else
    status=$?
    # Only exit code 1 means no matches.
    if (( status != 1 )); then exit "$status"; fi
fi
# Zola displays rustdoc's hidden setup lines literally. Shell comments stay intact.
awk '
    /^```rust(,|$)/ { rust = 1; next }
    /^```/ { rust = 0 }
    rust && /^# / { print FILENAME ":" FNR ": invalid Rust example: " $0; bad = 1 }
    END { exit bad }
' site/content/docs/*.md
echo "✓ docs claims"
