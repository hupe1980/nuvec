"""nuvec's own services: least squares, language models, device reports and CUDA checks."""

import itertools
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import nuvec as nv
from nuvec import _native
from nuvec._device import _use


@pytest.mark.parametrize("rhs", [1, 3])
@pytest.mark.parametrize("duplicate", [True, False])
def test_fit(rhs, duplicate):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(1024, 6))
    if duplicate:
        a[:, 1] = a[:, 2]
    y = rng.normal(size=(1024, rhs)) if rhs > 1 else rng.normal(size=1024)
    x, _r, rank, s = np.linalg.lstsq(a, y, rcond=None)
    fit = nv.linalg.lstsq(a, y)
    assert fit.rank == rank and fit.is_full_rank != duplicate
    assert fit.coefficients.dtype is nv.float64
    np.testing.assert_allclose(fit.coefficients, x, atol=1e-12)
    np.testing.assert_allclose(fit.singular_values, s, atol=1e-12)
    np.testing.assert_allclose(fit.residuals, np.atleast_1d(((y - a @ x) ** 2).sum(axis=0)))
    if duplicate:
        with pytest.raises(ValueError, match="numerical rank"):
            nv.linalg.lstsq(a, y, require_full_rank=True)


@pytest.mark.parametrize("cols", [None, 3])
def test_sample_weight(cols):
    rng = np.random.default_rng(42)
    a = rng.normal(size=(52, 4))
    b = rng.normal(size=52 if cols is None else (52, cols))
    w = rng.uniform(size=52)
    w[::3] = 0
    scale = np.sqrt(w)
    x, rss, rank, s = np.linalg.lstsq(a * scale[:, None], (b.T * scale).T, rcond=None)
    fit = nv.linalg.lstsq(a, b, sample_weight=nv.array(w[::-1], dtype=nv.float64)[::-1])
    assert fit.rank == rank
    for actual, expected in zip(
        (fit.coefficients, fit.residuals, fit.singular_values), (x, rss, s), strict=True
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_weight_validation():
    for w in (1, [[1], [1]], [1], [-1, 1], [np.nan, 0], [1, np.inf], [0, 0]):
        with pytest.raises(ValueError, match="weight"):
            nv.linalg.lstsq([[1], [1]], [1, 2], sample_weight=w)
    with pytest.raises((TypeError, ValueError)):
        nv.linalg.lstsq([[1]], [1], sample_weight=[1j])
    with pytest.raises(ValueError, match="finite"):
        nv.linalg.lstsq([[1], [np.inf]], [1, 2], sample_weight=[1, 0])


def test_lm(tmp_path):
    base = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/qwen3_f32"
    for file in ("config.json", "model.safetensors"):
        shutil.copy(base / file, tmp_path / file)
    assert nv.lm.inspect(tmp_path).text == "Missing"
    (tmp_path / "tokenizer.json").write_text(
        '{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":3,"b":27,"Ċ":77},"merges":[]}}'
    )
    (tmp_path / "chat_template.jinja").write_text("a")
    assert nv.lm.inspect(tmp_path).text == "Ready"
    from nuvec.__main__ import main

    assert main(["--check", "cpu", "--model", str(tmp_path)]) == 0
    model = nv.lm.LocalModel(tmp_path)
    chunks = []
    reply = model.generate("hi", chat=True, max_tokens=1, on_text=chunks.append)
    assert reply.text == "b" and chunks == ["b"] and reply.finish_reason == "length"
    assert reply.prompt_tokens == reply.generated_tokens == 1
    assert model.generate("aaa", max_tokens=1).prompt_tokens == 3
    assert reply.first_text_time >= reply.first_token_time >= 0
    hidden = model.generate("a", stop="b", max_tokens=1)
    assert (
        hidden.prompt_tokens == hidden.generated_tokens == 1
        and hidden.text == ""
        and hidden.finish_reason == "stop"
        and hidden.first_text_time is None
    )
    with pytest.raises(ValueError, match="64"):
        model.generate("a", stop=itertools.repeat("end"))

    def fail(_):
        raise LookupError("cancel")

    with pytest.raises(LookupError, match="cancel"):
        model.generate("a", on_text=fail)
    assert model.generate("a", max_tokens=1).text == "b"


def test_mlx_lm_api(tmp_path):
    base = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/qwen3_f32"
    for file in ("config.json", "model.safetensors"):
        shutil.copy(base / file, tmp_path / file)
    (tmp_path / "tokenizer.json").write_text(
        '{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":3,"b":27,"Ċ":77},"merges":[]}}'
    )
    (tmp_path / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m.content }}{% endfor %}{% if flag %}a{% endif %}"
    )
    model, tokenizer = nv.lm.load(tmp_path)
    assert tokenizer.encode("ab") == [3, 27] and tokenizer.decode([3, 27]) == "ab"
    messages = [{"role": "user", "content": "b"}]
    assert tokenizer.apply_chat_template(messages, tokenize=False, flag=True) == "ba"
    assert tokenizer.apply_chat_template(messages, add_generation_prompt=True) == [27]

    responses = list(nv.lm.stream_generate(model, tokenizer, "a", max_tokens=4))
    assert [r.finish_reason for r in responses] == [None, None, None, "length"]
    assert [r.generation_tokens for r in responses] == [1, 2, 3, 4]
    assert all(r.prompt_tokens == 1 and r.peak_memory >= 0 for r in responses)
    text = "".join(r.text for r in responses)
    assert text == tokenizer.decode([r.token for r in responses])
    assert nv.lm.generate(model, tokenizer, [3], max_tokens=4) == text
    # The bias moves greedy decoding off its first token.
    banned = responses[0].token
    biased = nv.lm.make_logits_processors(logit_bias={banned: -1e4})
    first = next(nv.lm.stream_generate(model, tokenizer, "a", logits_processors=biased))
    assert first.token != banned
    sampled = nv.lm.make_sampler(temp=1.0, top_k=2)
    runs = [
        [r.token for r in nv.lm.stream_generate(model, tokenizer, "a", 8, sampler=sampled, seed=3)]
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    with pytest.raises(TypeError, match="make_sampler"):
        next(nv.lm.stream_generate(model, tokenizer, "a", sampler=lambda x: x))


def test_rust_errors_pass_through(tmp_path):
    corpus = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/errors.txt"
    expected = next(
        line.split(": ", 1)[1]
        for line in corpus.read_text().splitlines()
        if line.startswith("no config.json: ")
    )
    with pytest.raises(Exception) as caught:
        nv.lm.load(tmp_path)
    assert str(caught.value) == expected.replace("<dir>/nuvec-errors-no-config", str(tmp_path))


def test_threads():
    x = nv.arange(64, dtype=nv.float32)
    y = x * x
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: np.array(y), range(16)))
    assert all(np.array_equal(a, np.arange(64) ** 2) for a in results)


def test_device_report():
    before = nv.device_report()
    assert tuple(r.backend for r in before) == ("cpu", "metal", "cuda")
    assert sum(r.selected for r in before) == 1
    cpu, metal, cuda = before
    assert cpu.status == "ready" and cpu.action is None
    assert (metal.status == "ready") == nv.is_available(nv.gpu)
    assert (cuda.action is None) == cuda.is_ready
    with _use("cpu"):
        assert nv.device_report()[0].selected
        assert nv.default_device() == nv.Device(nv.cpu)
    assert nv.device_report() == before
    with pytest.raises(AttributeError):
        cpu.status = "unsupported"


def test_metal_module(tmp_path):
    mx = pytest.importorskip("mlx.core")
    public = {n for n in dir(mx.metal) if not n.startswith("_")}
    assert public <= set(dir(nv.metal)), public - set(dir(nv.metal))
    assert nv.metal.is_available() == nv.is_available(nv.gpu)
    assert isinstance(nv.metal.is_nax_available(), bool)
    nv.metal.stop_capture()  # nothing runs: no effect
    assert nv.metal.profile_report(reset=True) == []  # NUVEC_PROFILE unset: nothing recorded
    if not nv.metal.is_available():
        return
    info, expected = nv.metal.device_info(), mx.device_info()
    for key in ("device_name", "architecture", "memory_size", "max_buffer_length"):
        assert info[key] == expected[key], key
    with pytest.raises(RuntimeError):  # capture needs MTL_CAPTURE_ENABLED=1 or Xcode
        nv.metal.start_capture(str(tmp_path / "run.gputrace"))


def test_metal_kernel(capfd):
    mx = pytest.importorskip("mlx.core")
    if not nv.metal.is_available():
        pytest.skip("no Metal device")
    x = np.random.default_rng(0).normal(size=(4, 16)).astype(np.float32)

    def run(m, **options):
        exp = m.fast.metal_kernel(
            name="myexp",
            input_names=["inp", "scale"],
            output_names=["out", "hits"],
            source="""
                uint elem = thread_position_in_grid.x;
                T tmp = inp[elem];
                atomic_store_explicit(&out[elem], metal::exp(tmp) * scale, memory_order_relaxed);
                atomic_fetch_add_explicit(&hits[0], N, memory_order_relaxed);
            """,
            atomic_outputs=True,
            **options,
        )
        return exp(
            inputs=[m.array(x), 2.0],
            template=[("T", m.float32), ("N", 3), ("unused", True)],
            grid=(x.size, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[x.shape, (1,)],
            output_dtypes=[m.float32, m.int32],
            init_value=0,
        )

    for options in ({}, {"compile_options": {"math_mode": "fast"}}):
        got, want = run(nv, **options), run(mx, **options)
        np.testing.assert_allclose(np.array(got[0]), np.array(want[0]), rtol=1e-6)
        assert np.array(got[1]).tolist() == np.array(want[1]).tolist() == [3 * x.size]
    k = nv.fast.metal_kernel("k", ["a"], ["b"], "b[0] = a[0];")
    k(
        inputs=[nv.array([1.0])],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[nv.float32],
        verbose=True,
    )[0].item()
    assert "Generated source code for `nuvec_custom_k_" in capfd.readouterr().out
    with pytest.raises(ValueError, match="math_mode"):
        nv.fast.metal_kernel("k", ["a"], ["b"], "", compile_options={"math_mode": "loose"})
    with pytest.raises(TypeError, match="template"):
        k(
            inputs=[nv.array([1.0])],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[nv.float32],
            template=[("T", 1.5)],
        )


def test_validate_shared_outputs():
    nv.validate()
    x = nv.array([2.0])
    y = x + x
    z = y * y
    for _ in range(2):
        nv.validate(y, z, y)
    assert not _native._is_evaluated(y) and not _native._is_evaluated(z)
    nv.eval(y, z)
    nv.validate(z)
    assert z.item() == 16


def test_offline_cuda_profile():
    with _use("cpu"):
        x = nv.array([[1, 2], [3, 4]], dtype=nv.float32)
        y = (x @ x) + x
        assert nv.cuda_profile(y).status == "candidate"
        report = nv.cuda_profile((y, nv.sin(y)))
        assert (report.status, report.operation, report.code) == (
            "unsupported",
            "sin",
            "unsupported_operation",
        )
        assert report.remedy
        assert nv.cuda_profile(x.sum(axis=0)).code == "unsupported_operation"
        assert nv.cuda_profile(nv.array([1], dtype=nv.int16)).code == "unsupported_dtype"
        assert nv.cuda_profile().code == "empty_graph"
        assert not _native._is_evaluated(y)
        assert y.tolist() == [[8, 12], [18, 26]]


def test_gpu_gradients():
    if not nv.is_available(nv.gpu):
        pytest.skip("no GPU")
    with nv.stream(nv.gpu):
        x = nv.array([1.0, 2.0, 3.0])
        y = nv.grad(lambda a: (a * a).sum())(x)
        assert _native._backend(y) == "metal" and y.tolist() == [2, 4, 6]


@pytest.mark.parametrize("backend", ["cpu", "metal"])
@pytest.mark.parametrize("compiled", [False, True])
def test_gradient_step_completes_once(backend, compiled):
    if not any(r.backend == backend and r.is_ready for r in nv.device_report()):
        pytest.skip(f"{backend} unavailable")
    with _use(backend):
        x = nv.ones((4,))
        step = nv.value_and_grad(lambda a, b: (a * b).sum(), argnums=(0, 1))
        single = nv.value_and_grad(lambda a: (a * a).sum())
        if compiled:
            step, single = nv.compile(step), nv.compile(single)
        r = step(x, x + 1)
        pair = single(x)
        assert nv.validate(r, pair) is None
        assert not _native._is_evaluated(r[0]) and not _native._is_evaluated(pair[0])
        assert nv.eval(r, pair, r[0], (x, x)) is None
        assert all(_native._is_evaluated(g) for g in r[1])
        assert r[0].item() == 8
        assert [g.tolist() for g in r[1]] == [[2] * 4, [1] * 4]
        assert pair[0].item() == 4 and pair[1].tolist() == [2] * 4
        assert nv.eval() is None
