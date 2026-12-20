# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright>=1.50,<2", "nuvec==0.25.0", "numpy"]
# ///
"""Exercise the built Pages tree with local Chrome and Playwright Firefox."""
import base64
import hashlib
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright
from verify import labels, packed_scores, scores_for

root = Path(os.environ.get("NUVEC_SITE_ROOT", Path(__file__).resolve().parents[1] / "public")).resolve()
base = "https://hupe1980.github.io/nuvec/"


MAP_TRACE = """
              const map = GPUBuffer.prototype.mapAsync;
              GPUBuffer.prototype.mapAsync = function(mode, ...args) {
                if (mode === GPUMapMode.READ) console.log("packed-read", this.size);
                return map.call(this, mode, ...args);
              };
            """


def test_pad(page, requests):
    pad = page.locator("#pad")
    result = page.locator("#comparison")

    def guess():
        page.locator("#guess").click()
        page.wait_for_function("!document.querySelector('#guess').disabled", timeout=25000)
        return page.locator("#status").text_content()

    assert "larger" in guess()
    pad.scroll_into_view_if_needed()
    box = pad.bounding_box()
    x, y = box["x"] + 96, box["y"] + 96
    page.mouse.move(x, y - 70)
    page.mouse.down()
    for i in range(1, 33):
        a = i * math.pi / 16
        page.mouse.move(x + 43 * math.sin(a), y - 70 * math.cos(a))
    page.mouse.up()
    assert "test files" in guess()
    status = guess()
    print("Circle", status)
    assert "After LoRA 0" in status
    assert page.locator("#label").text_content() == "Model input"
    assert page.locator("#gallery").is_hidden()
    page.click("#clear")
    assert result.is_hidden()
    assert "larger" in guess()
    pad.focus()
    for key in ["ArrowUp"] * 4 + ["Space"] + ["ArrowDown"] * 8 + ["Space"]:
        pad.press(key)
    # Clearing while the worker is running must invalidate its completion.
    page.evaluate("""() => {
        document.querySelector('#guess').click();
        document.querySelector('#clear').click();
    }""")
    page.wait_for_function("!document.querySelector('#guess').disabled")
    assert result.is_hidden()
    assert "larger" in guess()
    pad.focus()
    for key in ["Space", "ArrowUp", "ArrowUp", "ArrowUp", "Space"]:
        pad.press(key)
    assert "After LoRA" in guess()
    assert not any("test.bin" in u for u in requests)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.click("#clear")


def test_touch(page):
    page.locator("#pad").scroll_into_view_if_needed()
    box = page.locator("#pad").bounding_box()
    client = page.context.new_cdp_session(page)
    client.send("Emulation.setTouchEmulationEnabled", {"enabled": True})
    for i in range(10):
        client.send("Input.dispatchTouchEvent", {
            "type": "touchStart" if i == 0 else "touchMove",
            "touchPoints": [{"x": box["x"] + 96, "y": box["y"] + 24 + i * 16}],
        })
    client.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    client.send("Emulation.setTouchEmulationEnabled", {"enabled": False})
    client.detach()
    page.click("#guess")
    page.wait_for_function("!document.querySelector('#guess').disabled")
    assert page.locator("#comparison").is_visible()
    page.click("#clear")
    assert page.locator("#comparison").is_hidden()


def compare_scores(page, device):
    observed = page.evaluate("""async device => {
      const nv = await import("./adapter/runtime/lazy.js");
      const data = new Uint8Array(await (await fetch("./adapter/test.bin")).arrayBuffer());
      const input = nv.array(Array.from({length: 1797}, (_, i) =>
        Array.from(data.subarray(i * 65, i * 65 + 64), x => x / 16)));
      const output = [];
      for (const name of ["base", "adapted"]) {
        const response = await fetch("./adapter/" + name + ".safetensors");
        const state = nv.loadSafetensors(new Uint8Array(await response.arrayBuffer()));
        const layer = new nv.nn.Linear(state.get("weight"), state.get("bias"));
        output.push(Array.from(await layer.forward(input).eval({device})));
      }
      return output;
    }""", device)
    error = np.max(np.abs(np.asarray(observed).reshape(reference.shape) - reference))
    print("Maximum score error", error)
    assert error <= 1e-4


def test_packed(page, requests, gpu):
    requests.clear()
    page.goto(base + "docs/javascript/index.html")
    panel = page.locator("#packed")
    panel.scroll_into_view_if_needed()
    assert not any("/runtime/" in u or u.endswith((".safetensors", "test.bin")) for u in requests)

    def run(device):
        button = panel.locator(f'button[value="{device}"]')
        button.press("Enter", timeout=5000)
        page.wait_for_function("!document.querySelector('#packed button').disabled", timeout=25000)
        return panel.locator("[role=status]").inner_text()

    page.route("**/classifier.safetensors", lambda route: route.fulfill(status=404), times=1)
    assert "verify" in run("cpu")
    corrupt = bytearray((root / "adapter/classifier.safetensors").read_bytes())
    corrupt[-1] ^= 1
    page.route("**/classifier.safetensors", lambda route: route.fulfill(body=bytes(corrupt)), times=1)
    assert "verify" in run("cpu")
    wrong = (root / "adapter/classifier.safetensors").read_bytes().replace(b"hidden.", b"absent.")
    integrity = "sha256-" + base64.b64encode(hashlib.sha256(wrong).digest()).decode()
    original = panel.get_attribute("data-model")
    panel.evaluate("(el, hash) => el.dataset.model = hash", integrity)
    page.route("**/classifier.safetensors", lambda route: route.fulfill(body=wrong), times=1)
    assert "Expected hidden and digits" in run("cpu")
    panel.evaluate("(el, hash) => el.dataset.model = hash", original)
    if not gpu:
        # Simulate a stalled asset and let the actual fetch deadline expire.
        page.evaluate("""() => {
          const fetch = window.fetch;
          window.fetch = (url, opts) => {
            if (!String(url).endsWith("test.bin")) return fetch(url, opts);
            window.fetch = fetch;
            return new Promise((_, reject) => opts.signal.addEventListener("abort",
              () => reject(opts.signal.reason), {once: true}));
          };
        }""")
        panel.locator('button[value="cpu"]').tap()
        assert panel.locator("#sample").is_disabled()
        page.wait_for_function("!document.querySelector('#sample').disabled", timeout=15000)
        assert "verify" in panel.locator("[role=status]").inner_text()
    requests.clear()
    assert panel.locator("#mistakes").is_hidden()
    assert not any(u.endswith("cpu.wasm") for u in requests)
    # Instrument the actual worker only in this test, after the landing page run.
    maps = []
    if gpu and not cpu_only:
        def trace_worker(route):
            worker = root / "adapter/runtime/webgpu/worker.js"
            route.fulfill(content_type="text/javascript", body=MAP_TRACE + worker.read_text())

        page.route("**/webgpu/worker.js", trace_worker)
        page.on("console", lambda msg: maps.append(int(msg.text.split()[1]))
                if msg.text.startswith("packed-read ") else None)
    def check_reads(rows):
        # Each unscoped evaluation opens a session. Its scalar startup probe
        # and final ten-class scores both include 32 guard floats.
        assert maps == [4 * (1 + 32), 4 * (rows * 10 + 32)], maps
        maps.clear()

    reference = packed_scores()
    expected_classes = reference.argmax(axis=1)
    missed = np.flatnonzero(expected_classes != labels)
    for device in (["gpu", "cpu"] if gpu and not cpu_only else ["cpu"]):
        status = run(device)
        print("Packed", status)
        assert f"{len(labels) - len(missed)} of 1797 correct" in status, status
        assert ("WebGPU" if device == "gpu" else "Wasm CPU") in status
        if device == "gpu":
            assert not any(u.endswith("cpu.wasm") for u in requests)
            check_reads(len(labels))
        for i in missed[:2]:
            assert panel.locator("#mistakes span").inner_text() == (
                f"Image #{i+1} · Actual {labels[i]} · Predicted {expected_classes[i]}"
            )
            panel.locator("#mistakes button").click()
        observed = page.evaluate("""async device => {
          const model = await import("../../adapter/packed.js");
          return Array.from(await model.scores(device));
        }""", device)
        if device == "gpu":
            check_reads(len(labels))
        actual = np.asarray(observed).reshape(reference.shape)
        np.testing.assert_allclose(actual, reference, rtol=0, atol=2e-5)
        np.testing.assert_array_equal(actual.argmax(axis=1), expected_classes)
        print("Packed maximum score error", np.max(np.abs(actual - reference)))
        panel.locator("#sample").select_option("1")
        assert "Image #2" in panel.locator("#sample option:checked").inner_text()
        verdict = "Correct" if expected_classes[1] == labels[1] else "Incorrect"
        assert run(device).endswith(" · " + verdict)
        if device == "gpu":
            check_reads(1)
        assert panel.locator("#mistakes span").inner_text() == (
            f"Image #2 · Actual {labels[1]} · Predicted {expected_classes[1]}"
        )
        assert panel.locator("#mistakes button").is_hidden()
        panel.locator("#sample").select_option("all")
        assert sum(u.endswith(".safetensors") for u in requests) == 1
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    if not gpu:
        # Hold a real prediction past cancellation, then deliver it after a retry.
        panel.locator("#sample").select_option("1")
        page.evaluate("""() => {
          const Native = window.Worker;
          window.Worker = class extends Native {
            constructor(...args) {
              super(...args);
              window.Worker = Native;
              this.addEventListener("message", event => {
                if (event.data?.id > 0) {
                  event.stopImmediatePropagation();
                  const deliver = this.onmessage;
                  window.releasePrediction = () => deliver(event);
                }
              });
            }
          };
        }""")
        assert "Could not run" in run("cpu")
        assert panel.locator("#mistakes").is_hidden()
        panel.locator("#sample").select_option("all")
        success = run("cpu")
        assert "1797 correct" in success
        page.evaluate("window.releasePrediction()")
        assert panel.locator("[role=status]").inner_text() == success
    page.route("**/webgpu/worker.js", lambda route: route.abort())
    assert "Try Wasm CPU" in run("gpu")
    assert panel.locator("#mistakes").is_hidden()
    assert "correct" in run("cpu")


def check(browser, width, gpu):
    page = browser.new_page(has_touch=width == 375, viewport={"width": width, "height": 900})
    requests = []
    page.on("request", lambda request: requests.append(request.url))
    unexpected = []

    def local(route):
        url = route.request.url
        if (request := route.request).method != "GET" or request.post_data is not None:
            unexpected.append(url)
        if "?" in url and not (
            url == base + "adapter/runtime/wasm/worker.js?no-inline"
            or re.fullmatch(r"(style.css|copy.js|workloads.js|search.js)\?h=[a-f0-9]+", url.removeprefix(base))
        ):
            unexpected.append(url)
        if not url.startswith(base):
            return route.abort()
        path = root / (url[len(base):].split("?")[0] or "index.html")
        if path.resolve().is_relative_to(root) and path.is_file():
            return route.fulfill(path=path)
        route.abort()

    page.route("**/*", local)
    page.goto(base + "#adapter")
    assert not any("/runtime/" in u or u.endswith((".safetensors", "test.bin")) for u in requests)
    page.route("**/adapted.safetensors", lambda route: route.fulfill(path=root / "adapter/base.safetensors"), times=1)

    def run():
        page.locator("#run").press("Enter", timeout=5000)
        page.wait_for_function("!document.querySelector('#run').disabled", timeout=25000)
        return page.locator("#status").text_content()

    test_pad(page, requests)
    if gpu:
        test_touch(page)
    page.route("**/test.bin", lambda route: route.fulfill(body="bad"), times=1)
    assert "test files" in run()
    for device in (["cpu"] if cpu_only else ["gpu", "cpu"]):
        page.select_option("#device", device)
        assert page.locator("#comparison").is_hidden()
        status = run()
        print(width, device, status)
        # A missing adapter is expected on some hosts. Worker or shader failures are bugs.
        if device == "gpu" and not gpu and status.startswith(
            ("WebGPU is unavailable", "No compatible WebGPU adapter")
        ):
            assert "Select Wasm CPU and retry" in status
            continue
        assert "After LoRA" in status, status
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        actual = page.evaluate("""() => {
          const el = id => document.getElementById(id);
          const results = [];
          for (const option of el('group').options) {
            if (option.disabled) continue;
            el('group').value = option.value;
            el('group').dispatchEvent(new Event('change'));
            const count = Number(el('position').textContent.split(' ')[2]);
            for (let i = 0; i < count; ++i) {
              results.push([Number(el('position').textContent.split('#')[1]),
                Number(el('label').textContent.split(' ')[1]),
                Number(el('before').textContent), Number(el('after').textContent)]);
              el('next').click();
            }
          }
          return results;
        }""")
        assert sorted(actual) == expected
        compare_scores(page, device)
    test_packed(page, requests, gpu)
    assert not unexpected, unexpected
    assert all(url.startswith((base, "blob:https://hupe1980.github.io/")) for url in requests)
    browser.close()


def browser_worker(route, batch, package):
    """Time in the page, excluding Playwright serialization. Trace a separate execution."""
    import json
    from urllib.parse import urlparse

    from verify import assets, observation, serve

    package = package.resolve()
    reference = packed_scores()[:batch]
    model = (assets / "classifier.safetensors").read_bytes()
    fixture = (assets / "test.bin").read_bytes()
    maps = []
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.suffix in (".js", ".wasm", ".json") and path.is_file():
            digest.update(path.relative_to(package).as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", args=["--enable-precise-memory-info"]
        )

        def prepare(trace):
            page = browser.new_page(service_workers="block")

            def local(request):
                url = urlparse(request.request.url)
                if url.netloc != "localhost":
                    return request.abort()
                headers = {"Cross-Origin-Embedder-Policy": "require-corp"}
                if url.path == "/":
                    return request.fulfill(
                        content_type="text/html",
                        body="<title>Classifier</title>",
                        headers={
                            "Cross-Origin-Opener-Policy": "same-origin",
                            **headers,
                        },
                    )
                path = (package / url.path.lstrip("/")).resolve()
                if not path.is_relative_to(package) or not path.is_file():
                    return request.abort()
                if trace and url.path == "/webgpu/worker.js":
                    return request.fulfill(
                        content_type="text/javascript",
                        headers=headers,
                        body=MAP_TRACE + path.read_text(),
                    )
                request.fulfill(path=path,headers=headers)

            page.route("**/*", local)
            page.on(
                "console",
                lambda msg: (
                    maps.append(int(msg.text.split()[1]))
                    if msg.text.startswith("packed-read ")
                    else None
                ),
            )
            page.goto("http://localhost/")
            meta = page.evaluate(
                """async ([route, batch, weights, rows]) => {
              if (!crossOriginIsolated) throw Error("coarse browser clock");
              const nv = await import("/lazy.js");
              const bytes = Uint8Array.fromBase64(weights);
              const x = nv.array(Float32Array.from(Uint8Array.fromBase64(rows).filter((_,i)=>i%65!==64),v=>v/16),[batch,64]);
              const start = performance.now();
              const layers = nv.nn.QuantizedLinear.loadMany(bytes,{bits:4,groupSize:64});
              const model = new nv.nn.Sequential(layers.get("hidden"), new nv.nn.ReLU(), layers.get("digits"));
              const ns = t => Math.round((performance.now()-t)*1e6);
              const load_ns = ns(start);
              const gpu = route === "webgpu";
              const adapter = gpu && await navigator.gpu?.requestAdapter();
              if (gpu && (!adapter || adapter.info.isFallbackAdapter)) return {missing:true};
              let scope;
              window.predict = async () => {
                const start = performance.now();
                if (!scope) {
                  await new Promise((resolve,reject) => {
                    window.session = nv.withDevice(gpu?"gpu":"cpu", device=>{
                      scope = device;
                      resolve();
                      return new Promise(end=>window.finish=end);
                    });
                    session.catch(reject);
                  });
                }
                if (scope.backend !== route) throw Error("wrong route");
                const result = await model.forward(x).eval({device:scope});
                return [ns(start), new Uint8Array(result.buffer,result.byteOffset,result.byteLength).toBase64()];
              };
              return {load_ns, adapter:gpu ? adapter.info.vendor+"/"+adapter.info.architecture : "wasm-simd"};
            }""",
                [
                    route,
                    batch,
                    base64.b64encode(model).decode(),
                    base64.b64encode(fixture[: batch * 65]).decode(),
                ],
            )
            return page, meta

        page, meta = prepare(False)
        if meta.get("missing"):
            print(json.dumps(meta), flush=True)
            return
        meta.update(
            version=json.loads((package / "package.json").read_text())["version"],
            build=digest.hexdigest(),
            backend=route,
            runtime=browser.version,
            readbacks=1,
            maps=maps,
        )

        def predict():
            ns, values = page.evaluate("predict()")
            return ns, np.frombuffer(base64.b64decode(values), dtype="<f4").reshape(
                batch, 10
            )

        serve(
            meta,
            reference,
            predict,
            lambda: page.evaluate("performance.memory.usedJSHeapSize"),
        )
        page.evaluate("finish(); session")
        page.close()
        # A separate page keeps trace overhead out of the first and warm predictions.
        if route == "webgpu":
            trace, _ = prepare(True)
            _, values = trace.evaluate("predict()")
            observation(
                np.frombuffer(base64.b64decode(values), dtype="<f4").reshape(batch, 10),
                reference,
            )
            trace.evaluate("finish(); session")
            trace.close()
            meta["readbacks"] = len(maps) - 1
        browser.close()
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    cpu_only = "--cpu-only" in sys.argv
    reference = np.stack([scores_for("base"), scores_for("adapted")])
    expected = [
        [i, int(y), int(a), int(b)]
        for i, (y, a, b) in enumerate(zip(labels, *reference.argmax(axis=2)), 1)
    ]
    with sync_playwright() as pw:
        check(pw.chromium.launch(channel="chrome"), 1120, True)
        if not cpu_only:
            check(pw.firefox.launch(), 375, False)
