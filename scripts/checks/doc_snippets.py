# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Build every Rust snippet of the getting-started and neural-network guides in a fresh
Cargo project that depends on the workspace crates, and run those not marked `no_run`.

    python3 scripts/checks/doc_snippets.py
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ("getting-started", "neural-networks")
CRATES = ("nuvec",)
FENCE = re.compile(r"^```rust([^\n]*)\n(.*?)^```", re.M | re.S)


def snippets(doc):
    """(name, code, run) for each Rust block of `doc`; `ignore` blocks are skipped."""
    text = (ROOT / f"site/content/docs/{doc}.md").read_text()
    for n, m in enumerate(FENCE.finditer(text), 1):
        attrs = {a.strip() for a in m[1].split(",") if a.strip()}
        if "ignore" in attrs:
            continue
        code = m[2]
        if not re.search(r"^fn main\(", code, re.M):
            # A fragment: its statements (and items) run inside `main`.
            code = "fn main() {\n" + code + "}\n"
        yield f"{doc.replace('-', '_')}_{n}", code, "no_run" not in attrs


def main():
    found = [s for doc in DOCS for s in snippets(doc)]
    with tempfile.TemporaryDirectory() as name:
        project = Path(name)
        deps = "\n".join(f'{c} = {{ path = "{ROOT / "crates" / c}" }}' for c in CRATES)
        (project / "Cargo.toml").write_text(
            f'[package]\nname = "snippets"\nversion = "0.0.0"\nedition = "2024"\npublish = false\n\n'
            f"[dependencies]\n{deps}\n\n[workspace]\n"
        )
        (project / "src").mkdir()
        (project / "src/lib.rs").write_text("")
        (project / "examples").mkdir()
        shutil.copyfile(ROOT / "Cargo.lock", project / "Cargo.lock")
        for name, code, _ in found:
            (project / f"examples/{name}.rs").write_text(code)
        env = {**os.environ, "CARGO_TARGET_DIR": str(ROOT / "target/doc-snippets"), "RUSTFLAGS": "-A warnings"}
        cargo = ["cargo", "--quiet"]
        subprocess.run([*cargo, "build", "--examples"], cwd=project, env=env, check=True)
        for name, _, run in found:
            if run:
                subprocess.run([*cargo, "run", "--example", name], cwd=project, env=env, check=True,
                               stdout=subprocess.DEVNULL)
    ran = sum(run for *_, run in found)
    print(f"✓ doc snippets: {len(found)} built, {ran} ran")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"doc snippets: {' '.join(map(str, e.cmd))} failed")
