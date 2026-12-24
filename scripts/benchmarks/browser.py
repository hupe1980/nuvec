# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright==1.56.0"]
# ///
"""Qwen3-0.6B in one Chrome page: nuvec, WebLLM and Transformers.js, greedy, alternating runs.

    bash javascript/scripts/pack.sh 0.27.0 /tmp/pack
    uv run scripts/benchmarks/browser.py /tmp/pack/nuvec-0.27.0.tgz SNAPSHOT

SNAPSHOT holds `model.safetensors` and `tokenizer.json` of mlx-community/Qwen3-0.6B-4bit.
The peers come from npm, and their models from Hugging Face into Chrome's cache. The table lists
median milliseconds: the first token of a prompt, and each of the 64 tokens after it.
"""

import argparse
import functools
import hashlib
import http.server
import io
import pathlib
import tarfile
import tempfile
import threading
import urllib.request

from playwright.sync_api import sync_playwright

# Package, version, archive digest, module and model.
PEERS = {
    "WebLLM": (
        "@mlc-ai/web-llm",
        "0.2.89",
        "26cfeff1c687dbe3257a6e41db86a1ea454644e05a928e05c66f6fc7cafffd4a",
        "lib/index.js",
        "Qwen3-0.6B-q4f16_1-MLC",
    ),
    "Transformers.js": (
        "@huggingface/transformers",
        "4.3.2",
        "5414fb47b11ae2a8c10a3aac68f833e6fb6e9bde03e9e612ad7da3ea9e9d2663",
        "dist/transformers.min.js",
        "onnx-community/Qwen3-0.6B-ONNX",
    ),
}
RUN = """async ([peers, rounds]) => {
  const { loadDecoder } = await import("./package/lm.js");
  const { checkpoints } = await import("./checkpoint.js");
  const { CreateMLCEngine } = await import("./WebLLM.js");
  const { AutoModelForCausalLM, AutoTokenizer } = await import("./Transformers.js");
  const blob = async path => (await fetch(path)).blob();
  const weights = await blob("model.safetensors"), tokenizer = await blob("tokenizer.json");
  const decoder = await loadDecoder({ weights, tokenizer, checkpoint: checkpoints.find(c => c.bytes === weights.size) });
  const engine = await CreateMLCEngine(peers["WebLLM"][4], {}, { context_window_size: 4096 });
  const onnx = peers["Transformers.js"][4];
  const tokenize = await AutoTokenizer.from_pretrained(onnx);
  const network = await AutoModelForCausalLM.from_pretrained(onnx, { dtype: "q4f16", device: "webgpu" });
  const sides = {
    async nuvec(prompt, maxTokens) {
      const start = performance.now();
      const { tokens, promptTokens } = await decoder.generate(prompt, { maxTokens });
      return [performance.now() - start, tokens.length, promptTokens];
    },
    async webllm(prompt, max_tokens) {
      await engine.resetChat();
      const start = performance.now();
      const { usage } = await engine.completions.create(
        { prompt, max_tokens, temperature: 0, ignore_eos: true });
      return [performance.now() - start, usage.completion_tokens, usage.prompt_tokens];
    },
    async transformers(prompt, count) {
      const start = performance.now();
      const inputs = tokenize(prompt);
      const output = await network.generate(
        { ...inputs, max_new_tokens: count, min_new_tokens: count, do_sample: false });
      const tokens = inputs.input_ids.dims[1];
      return [performance.now() - start, output.dims[1] - tokens, tokens];
    },
  };
  const median = a => a.sort((x, y) => x - y)[a.length >> 1];
  const rows = [];
  for (const repeats of [0, 12, 47, 136, 273]) {
    const text = "The river runs past the old mill and the road. ".repeat(repeats)
      + "The capital of France is";
    // Transformers.js does not finish a prompt of 3,008 tokens.
    const names = Object.keys(sides).filter(side => side !== "transformers" || repeats < 273);
    const times = Object.fromEntries(names.map(side => [side, [[], []]]));
    const prompts = new Set();
    for (let round = 0; round < rounds; round++) {
      for (let i = 0; i < names.length; i++) {
        const side = names[(i + round) % names.length];
        const [first, one, prompt] = await sides[side](text, 1);
        const [all, many] = await sides[side](text, 65);
        prompts.add(prompt);
        times[side][0].push(first);
        times[side][1].push((all - first) / (many - one));
      }
    }
    if (prompts.size !== 1) throw Error("the prompts differ in tokens");
    rows.push([[...prompts][0], names.map(side => times[side].map(median))]);
  }
  const { vendor, architecture } = (await navigator.gpu.requestAdapter()).info;
  return [`${vendor} ${architecture}`, rows];
}"""


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        # The profile outlives a run. Cached modules would measure an older build.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=pathlib.Path)
    parser.add_argument("snapshot", type=pathlib.Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument(
        "--profile", default="~/.cache/nuvec-bench-browser", help="Chrome profile"
    )
    args = parser.parse_args()
    example = pathlib.Path(__file__).parents[2] / "javascript/examples/qwen3"
    with tempfile.TemporaryDirectory() as work, sync_playwright() as p:
        root = pathlib.Path(work)
        with tarfile.open(args.package) as tar:
            tar.extractall(root, filter="data")
        for name, (package, version, digest, module, _) in PEERS.items():
            url = f"https://registry.npmjs.org/{package}/-/{package.split('/')[1]}-{version}.tgz"
            archive = urllib.request.urlopen(url).read()
            if hashlib.sha256(archive).hexdigest() != digest:
                raise SystemExit(f"unexpected {package} archive")
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                source = tar.extractfile(f"package/{module}").read()
            (root / f"{name.removesuffix('.js')}.js").write_bytes(source)
        (root / "checkpoint.js").write_bytes((example / "checkpoint.js").read_bytes())
        (root / "index.html").write_text("<!doctype html><title>bench</title>")
        for name in ["model.safetensors", "tokenizer.json"]:
            (root / name).symlink_to((args.snapshot / name).resolve())
        # The origin keys WebLLM's model cache, so the port stays the same.
        server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 8932), functools.partial(Handler, directory=root)
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        profile = pathlib.Path(args.profile).expanduser()
        chrome = p.chromium.launch_persistent_context(profile, channel="chrome")
        page = chrome.new_page()
        page.set_default_timeout(0)
        page.goto("http://127.0.0.1:8932/")
        version = page.evaluate("navigator.userAgent").split("Chrome/")[1].split()[0]
        adapter, rows = page.evaluate(RUN, [PEERS, args.rounds])
        chrome.close()
        server.shutdown()
    peers = ", ".join(f"{name} {peer[1]} {peer[4]}" for name, peer in PEERS.items())
    print(f"Chrome {version}, {adapter}, {peers}\n")
    names = ["nuvec", *PEERS]
    print("| Prompt |", " | ".join(f"{n} first | {n} token" for n in names), "|")
    print("|---" * (1 + 2 * len(names)) + "|")
    for prompt, sides in rows:
        cells = [f"{first:.1f} | {token:.2f}" for first, token in sides]
        cells += ["– | –"] * (len(names) - len(cells))
        print(f"| {prompt} |", " | ".join(cells), "|")


if __name__ == "__main__":
    main()
