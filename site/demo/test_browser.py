# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright>=1.50,<2", "nuvec==0.22.0", "numpy"]
# ///
"""Exercise the built Pages tree with local Chrome and Playwright Firefox."""
import math
import re
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright
from verify import labels, scores_for

root = Path(__file__).resolve().parents[1] / "public"
base = "https://hupe1980.github.io/nuvec/"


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


def check(browser, width, gpu):
    page = browser.new_page(viewport={"width": width, "height": 900})
    requests = []
    page.on("request", lambda request: requests.append(request.url))
    unexpected = []

    def local(route):
        url = route.request.url
        if (request := route.request).method != "GET" or request.post_data is not None:
            unexpected.append(url)
        if "?" in url and not (
            url == base + "adapter/runtime/wasm/worker.js?no-inline"
            or re.fullmatch(r"(style.css|copy.js|workloads.js)\?h=[a-f0-9]+", url.removeprefix(base))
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
    assert not unexpected, unexpected
    assert all(url.startswith((base, "blob:https://hupe1980.github.io/")) for url in requests)
    browser.close()


cpu_only = "--cpu-only" in sys.argv
reference = np.stack([scores_for("base"), scores_for("adapted")])
expected = [[i, int(y), int(a), int(b)] for i, (y, a, b) in
            enumerate(zip(labels, *reference.argmax(axis=2)), 1)]
with sync_playwright() as pw:
    check(pw.chromium.launch(channel="chrome"), 1120, True)
    if not cpu_only:
        check(pw.firefox.launch(), 375, False)
