"""nuvec's own services: least squares, language models, device reports and CUDA checks."""

import itertools
import json
import queue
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
    assert nv.lm.inspect(tmp_path).text == "missing"
    (tmp_path / "tokenizer.json").write_text(
        '{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":3,"b":27,"Ċ":77},"merges":[]}}'
    )
    (tmp_path / "chat_template.jinja").write_text("a")
    assert nv.lm.inspect(tmp_path).text == "ready"
    from nuvec.__main__ import main

    assert main(["--check", "cpu", "--model", str(tmp_path)]) == 0
    model = nv.lm.LocalModel(tmp_path)
    ask = [{"role": "user", "content": "hi"}]
    chunks = list(model.stream(ask, max_tokens=1))
    reply = chunks[-1].completion
    assert reply.text == "b" and [c.text for c in chunks] == ["b", ""]
    assert reply.finish_reason == "length" and reply.reasoning == "" and reply.tool_calls == ()
    assert reply.message == {"role": "assistant", "content": "b"}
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
    with pytest.raises(TypeError, match="tools and template: only messages"):
        model.generate("a", tools=[{}], template={"flag": 1})
    with pytest.raises(ValueError, match="list"):
        sampler, penalties = nv.lm.Sampler()._native(), nv.lm.LogitsProcessors()._native()
        model._model.chunks(None, "{}", "{}", 1, 0, sampler, penalties, None, [], None, None)
    with pytest.raises(ValueError, match="takes no tools"):
        model.generate(ask, tools=[{"name": "f"}])
    with pytest.raises(TypeError, match="max_token"):
        model.generate(ask, max_token=1)
    with pytest.warns(UserWarning, match="does not read a$") as caught:
        model.generate(ask, template={"a": 1}, max_tokens=1)
    with pytest.warns(UserWarning, match="does not read flag$") as also:
        model.stream(ask, template={"flag": 1}, max_tokens=1)
    assert {w.filename for w in [*caught, *also]} == {__file__}
    for _ in model.stream("a", max_tokens=1000):
        break
    assert model.generate("a", max_tokens=1).text == "b"
    # A session reads only what is new, also from a file and after a stream was left.
    session = model.session()
    assert (session.tokens, reply.cached_tokens) == (0, 0)
    for _ in model.stream("aaaa", max_tokens=1000, session=session):
        break
    fresh = model.generate("aaaab", max_tokens=3)
    again = model.generate("aaaab", max_tokens=3, session=session)
    assert (again.message, again.prompt_tokens, again.cached_tokens) == (fresh.message, 5, 4)
    session.save(tmp_path / "talk.safetensors")
    loaded = model.session(tmp_path / "talk.safetensors")
    assert loaded.tokens == session.tokens >= 5
    longer = model.generate("aaaaba", max_tokens=3, session=loaded)
    assert longer.message == model.generate("aaaaba", max_tokens=3).message
    assert longer.cached_tokens == 5
    with pytest.raises(ValueError, match="another model"):
        nv.lm.LocalModel(tmp_path).generate("a", session=session)
    running = model.stream("aaaa", max_tokens=1000, session=session)
    next(running)
    with pytest.raises(ValueError, match="another answer"):
        model.generate("a", session=session)


def test_batch(tmp_path):
    base = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/qwen3_f32"
    for file in ("config.json", "model.safetensors"):
        shutil.copy(base / file, tmp_path / file)
    (tmp_path / "tokenizer.json").write_text(
        '{"pre_tokenizer":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":3,"b":27,"Ċ":77},"merges":[]}}'
    )
    (tmp_path / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    model, tokenizer = nv.lm.load(tmp_path)
    vectors = model.embed(["ab", "b", "ab" * 9], dimensions=8)
    assert (vectors.shape, vectors.dtype) == ((3, 8), nv.float32)
    assert nv.allclose((vectors * vectors).sum(1), nv.ones(3), atol=1e-5)
    assert nv.allclose(model.embed(["b"], dimensions=8)[0], vectors[1], atol=1e-5)
    with pytest.raises(TypeError):
        model.embed("ab")
    with pytest.raises(ValueError, match="no prompts"):
        model.embed(["ab"], prompt="query")
    messages = [{"role": "user", "content": "ab"}]
    scores = model.score(["ab", messages, [3, 27], "b"], ["a", "b"])
    assert (scores.shape, scores.dtype) == ((4, 2), nv.float32)
    assert nv.allclose(scores[:3], scores[:1], atol=1e-5)
    for one, rows in [("ab", scores[:1]), ("b", scores[3:])]:
        first = model.generate(one, max_tokens=1, regex="[ab]").text
        assert first == "ab"[int(rows.argmax().item())]
    exact = nv.lm.LocalModel(tmp_path, float32=True)
    assert nv.allclose(exact.score(["ab"], ["a", "b"]), scores[:1], atol=1e-5)
    with pytest.raises(TypeError, match="list of prompts"):
        model.score("ab", ["a"])
    with pytest.raises(ValueError, match="2 tokens"):
        model.score(["ab"], ["ab"])
    with pytest.raises(ValueError, match="0 tokens"):
        model.score([[]], ["a"])
    asks = [[{"role": "user", "content": "ab" * n}] for n in range(1, 9)]
    alone = [model.generate(a, max_tokens=6, regex="[ab]{4}") for a in asks]
    with model.batch(max_batch=4) as batch, ThreadPoolExecutor(8) as threads:
        together = threads.map(lambda a: batch.generate(a, max_tokens=6, regex="[ab]{4}"), asks)
        for one, other in zip(alone, together, strict=True):
            assert (one.text, one.finish_reason) == (other.text, other.finish_reason)
            assert len(one.text) == 4
        stats = batch.stats()
        assert stats["running"] == stats["waiting"] == 0
        assert stats["generated_tokens"] == sum(a.generated_tokens for a in alone)
        session = model.session()
        for _ in batch.stream("abab", max_tokens=1000, session=session):
            break
        assert session.tokens >= 4
        with pytest.raises(ValueError, match="min_tokens"):
            batch.stream("a", max_tokens=1, min_tokens=2)
        rest = batch.stream("ab", max_tokens=50)
    assert [c.completion for c in rest][-1].generated_tokens <= 50
    with pytest.raises(ValueError, match="closed"):
        batch.generate("a")
    with model.batch(max_batch=1, max_waiting=1) as small, pytest.raises(queue.Full):
        _running = [small.stream("a", max_tokens=1000) for _ in range(9)]

    prompts = [tokenizer.encode("ab" * n) for n in (1, 3, 2)]
    sampler = nv.lm.make_sampler(temp=0, xtc_special_tokens=None)
    answers = nv.lm.batch_generate(
        model, tokenizer, prompts, max_tokens=[4, 1, 3], sampler=sampler, return_token_ids=True
    )
    for prompt, n, text, ids in zip(
        prompts, (4, 1, 3), answers.texts, answers.token_ids, strict=True
    ):
        steps = nv.lm.stream_generate(model, tokenizer, prompt, n)
        assert ids == [r.token for r in steps if r.finish_reason != "stop"]
        assert text == tokenizer.decode(ids)
    assert answers.stats.prompt_tokens == 12
    with pytest.raises(ValueError, match="2 max_tokens for 3"):
        nv.lm.batch_generate(model, tokenizer, prompts, max_tokens=[1, 2])


def test_sampling_options(tmp_path):
    """Every sampling option gives the tokens that `stream_generate` gives."""
    base = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/qwen3_f32"
    for file in ("config.json", "model.safetensors"):
        shutil.copy(base / file, tmp_path / file)
    # Every token is one ASCII character, in the names that byte-level tokenizers give them.
    names = [chr(256 + i) if i < 33 else chr(i) for i in range(127)] + [chr(289)]
    tokenizer = {
        "pre_tokenizer": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {c: i for i, c in enumerate(names)}, "merges": []},
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": 5}')
    model, tokenizer = nv.lm.load(tmp_path)
    prompt = "a"

    def ours(**options):
        return model.generate(prompt, max_tokens=24, seed=5, **options).text

    def theirs(sampler, penalties=None):
        ids = [
            r.token
            for r in nv.lm.stream_generate(
                model,
                tokenizer,
                prompt,
                max_tokens=24,
                seed=5,
                sampler=nv.lm.make_sampler(**sampler),
                logits_processors=nv.lm.make_logits_processors(**(penalties or {})),
            )
            if r.finish_reason != "stop"
        ]
        return tokenizer.decode(ids)

    hot = {"temp": 3.0}
    plain, greedy = theirs(hot), theirs({})
    assert ours(temperature=3.0) == plain
    for option in ({"top_p": 0.5}, {"top_k": 3}, {"min_p": 0.3}):
        assert ours(temperature=3.0, **option) == theirs(hot | option) != plain, option
    for option in (
        {"repetition_penalty": 9.0},
        {"presence_penalty": 50.0},
        {"frequency_penalty": 50.0},
        {"logit_bias": {9: 1e6}},
    ):
        assert ours(**option) == theirs({}, option) != greedy, option
    xtc = {"xtc_probability": 1.0, "xtc_threshold": 0.001}
    special = [5]
    assert model._model.eos_token_ids == special
    want = theirs(hot | xtc | {"xtc_special_tokens": [10, *special]})
    assert ours(temperature=3.0, **xtc) == want != plain
    long = model.generate(
        prompt, min_tokens=8, max_tokens=8, logit_bias=dict.fromkeys(special, 1e6)
    )
    assert long.generated_tokens == 8
    with pytest.raises(ValueError, match="top_k"):
        model.generate(prompt, top_k=-1)


def test_reasoning_and_tool_calls(tmp_path):
    """The checkpoint's tokens after `a`, named so that they spell an answer."""
    base = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/qwen3_f32"
    for file in ("config.json", "model.safetensors"):
        shutil.copy(base / file, tmp_path / file)
    call = '{"name":"ls","arguments":{"path":"/"}}'
    pieces = {"plan": 27, "ok": 51, call: 107}
    markers = {"<think>": 3, "</think>": 83, "<tool_call>": 19, "</tool_call>": 39}
    tokenizer = {
        "added_tokens": [{"id": i, "content": c} for c, i in markers.items()],
        "pre_tokenizer": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": pieces, "merges": []},
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "chat_template.jinja").write_text(
        "{# <tool_call> tool_call.name #}{% if tools %}{% endif %}<think>"
    )
    model = nv.lm.LocalModel(tmp_path)
    tools = [{"name": "ls", "parameters": {"properties": {"path": {"type": "string"}}}}]
    ask = [{"role": "user", "content": "list"}]
    chunks = list(model.stream(ask, tools=tools, max_tokens=6))
    assert "".join(c.reasoning for c in chunks) == "plan"
    assert "".join(c.text for c in chunks) == "ok"
    reply = model.generate(ask, tools=tools, max_tokens=6)
    assert (reply.reasoning, reply.text) == ("plan", "ok")
    (made,) = reply.tool_calls
    assert (made.name, json.loads(made.arguments), made.valid) == ("ls", {"path": "/"}, True)
    assert reply.message["tool_calls"][0]["function"]["name"] == "ls"
    # Only the closing marker is missing.
    assert model.generate(ask, tools=tools, max_tokens=5).tool_calls == (made,)
    # Reasoning stays free, and the answer after it is what was asked for.
    forced = model.generate(ask, tools=tools, tool_choice="ls", max_tokens=99)
    assert (forced.reasoning, forced.text, forced.finish_reason) == ("plan", "", "eos")
    assert forced.tool_calls == (made,)
    schema = {"type": "object", "properties": {"name": {"const": "ls"}, "arguments": {}}}
    shaped = model.generate(ask, schema=schema, max_tokens=99)
    assert (shaped.reasoning, json.loads(shaped.text)) == ("plan", json.loads(call))
    assert model.generate(ask, regex="(ok){3}", max_tokens=99).text == "okokok"
    assert model.generate(ask, grammar='start: "ok"', max_tokens=99).text == "ok"
    with pytest.raises(ValueError, match="uniqueItems"):
        model.stream(ask, schema={"type": "array", "uniqueItems": True})
    with pytest.raises(ValueError, match="'rm'|\"rm\""):
        model.stream(ask, tools=tools, tool_choice="rm")
    # A call that fits is made as without a constraint, and one that would not fit is mended.
    strict = model.generate(ask, tools=tools, strict=True, max_tokens=6)
    assert strict.message == reply.message
    strict = model.generate(ask, tools=tools, strict=True, max_tokens=20)
    assert (strict.text, strict.tool_calls[0]) == ("ok", made)
    assert call in model.generate(ask, tools=tools, max_tokens=20).text
    with pytest.raises(TypeError, match="strict needs tools"):
        model.stream(ask, strict=True)
    with pytest.raises(TypeError, match="only one"):
        model.stream(ask, schema=schema, regex="a")
    with pytest.raises(TypeError, match="needs tools"):
        model.stream(ask, tool_choice="required")


def test_chat_template_ids_are_what_the_model_reads(tmp_path):
    """A message cannot spell the control token `<e>`, whoever says it."""
    base = Path(__file__).resolve().parents[2] / "crates/nuvec-lm/tests/fixtures/qwen3_f32"
    for file in ("config.json", "model.safetensors"):
        shutil.copy(base / file, tmp_path / file)
    tokenizer_json = {
        "added_tokens": [{"id": 5, "content": "<e>", "special": True}],
        "pre_tokenizer": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": {"a": 3, "b": 27, "<": 7, "e": 8, ">": 9}, "merges": []},
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer_json))
    (tmp_path / "chat_template.jinja").write_text(
        "{% for m in messages %}{{ m.content }}<e>{% endfor %}"
        "{% for t in tools or [] %}{{ t.name }}{% endfor %}{% if flag %}b{% endif %}"
        "{% if add_generation_prompt %}a{% endif %}"
    )
    model, tokenizer = nv.lm.load(tmp_path)
    cases = [
        ("b", [27, 5]),
        ("b<e>a", [27, 7, 8, 9, 3, 5]),
        ("", [5]),
        (None, [5]),
    ]
    for role in ("system", "user", "assistant", "tool", "query", "document"):
        for content, ids in cases:
            message = {"role": role} if content is None else {"role": role, "content": content}
            assert tokenizer.apply_chat_template([message]) == ids
            for variables in ({}, {"flag": True}, {"tools": [{"name": "b"}]}):
                extra = [27] if variables else []
                prompt = tokenizer.apply_chat_template(
                    [message], add_generation_prompt=True, **variables
                )
                assert prompt == [*ids, *extra, 3]
                scores = model.score([[message], prompt], ["a", "b"], template=variables)
                assert np.array_equal(scores[0], scores[1])
    message = {"role": "user", "content": "b<e>a"}
    text = tokenizer.apply_chat_template([message], tokenize=False)
    assert text == "b<e>a<e>"
    assert tokenizer.encode(text, add_special_tokens=False) == [27, 5, 3, 5]
    continued = tokenizer.apply_chat_template([message], continue_final_message=True)
    assert continued == [27, 7, 8, 9, 3]
    answer = model.generate([message], max_tokens=1)
    assert answer.prompt_tokens == 7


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

    with pytest.raises(ValueError, match="empty conversation"):
        tokenizer.apply_chat_template([])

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
    assert (metal.is_ready or cuda.is_ready) == nv.is_available(nv.gpu)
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


def test_gpu_gradients():
    if not nv.is_available(nv.gpu):
        pytest.skip("no GPU")
    with nv.stream(nv.gpu):
        x = nv.array([1.0, 2.0, 3.0])
        y = nv.grad(lambda a: (a * a).sum())(x)
        assert _native._backend(y) in ("metal", "cuda") and y.tolist() == [2, 4, 6]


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


def test_tf32_is_off_until_set() -> None:
    assert nv.set_tf32(True) is False
    assert nv.set_tf32(False) is True
