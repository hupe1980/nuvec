# /// script
# requires-python = ">=3.11"
# dependencies = ["mlx==0.33.0", "mlx-lm==0.32.2"]
# ///
"""Tool-call fixtures: model outputs in every format mlx-lm parses, with mlx-lm's result.

    python scripts/fixtures/tool_calls.py > crates/nuvec-lm/tests/fixtures/tool_calls.json
"""

import importlib
import json
import sys

WEATHER = {
    "city": {"type": "string"},
    "days": {"type": "integer"},
    "scale": {"type": "number"},
    "metric": {"type": "boolean"},
    "where": {"type": "object"},
    "tags": {"type": "array"},
    "note": {"type": ["string", "null"]},
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather",
            "parameters": {"type": "object", "properties": WEATHER},
        },
    },
    {
        "type": "function",
        "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}},
    },
]

VALUES = [
    ("city", "Tōkyō \"2\"\nEast"),
    ("days", 3),
    ("scale", 0.5),
    ("metric", True),
    ("where", {"lat": 1.5, "tags": ["a", None]}),
    ("tags", ["x", "y z"]),
]


def text(value):
    return value if isinstance(value, str) else json.dumps(value)


def tagged(call, param, end, sep="", nl=""):
    body = sep.join(param.format(k=k, v=nl + text(v) + nl) for k, v in VALUES)
    return call + body + end


def gemma(value, mark):
    if isinstance(value, str):
        return mark + value + mark
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{gemma(v, mark)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ",".join(gemma(v, mark) for v in value) + "]"
    return json.dumps(value)


ARGS = json.dumps(dict(VALUES), ensure_ascii=False)
QWEN = tagged(
    "\n<function=get_weather>\n", "<parameter={k}>{v}</parameter>\n", "</function>\n", nl="\n"
)
GLM = "<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>\n"
MINIMAX = tagged(
    '\n<invoke name="get_weather">\n', '<parameter name="{k}">{v}</parameter>\n', "</invoke>\n"
)
MUSE = tagged(
    '\n<atem:invoke name="get_weather">\n',
    '<atem:parameter name="{k}">{v}</atem:parameter>\n',
    "</atem:invoke>\n",
)
K3_KIND = {str: "string", int: "number", float: "number", bool: "boolean", dict: "object", list: "array"}
K3 = (
    '<|open|>call tool="get_weather" index="1"<|sep|>'
    + "".join(
        f'<|open|>argument key="{k}" type="{K3_KIND[type(v)]}"<|sep|>{text(v)}<|close|>argument<|sep|>'
        for k, v in VALUES
    )
    + "<|close|>call<|sep|>"
)
K2 = "<|tool_call_begin|>functions.{n}:{i}<|tool_call_argument_begin|>{a}<|tool_call_end|>"
GEMMA_ARGS = {k: v for k, v in VALUES}

# Per parser: the texts between its markers.
CASES = {
    "json_tools": [
        '\n{"name": "get_weather", "arguments": ' + ARGS + "}\n",
        '{"arguments": {"path": "a </tool> {"}, "name": "ls"}',
        '\n{"name": "ls", "arguments": {}}\n',
    ],
    "qwen3_coder": [QWEN, "\n<function=ls>\n</function>\n"],
    "glm47": [
        "get_weather\n" + tagged("", GLM, ""),
        "ls",
        "ls ",
        '{"name": "ls", "arguments": {"a": 1}}',
        'ls {"a": [1, 2]}',
        "ls path=/tmp depth=2 name='two words'",
        "ls\n{\"a\": 1}",
    ],
    "laguna": ["get_weather" + tagged("", "<arg_key>{k}</arg_key><arg_value>{v}</arg_value>", "")],
    "longcat": [
        "get_weather\n"
        + tagged(
            "", "<longcat_arg_key>{k}</longcat_arg_key>\n<longcat_arg_value>{v}</longcat_arg_value>\n", ""
        ),
        '{"name": "ls", "arguments": {"a": 1}}',
    ],
    "mistral": [
        "get_weather[ARGS]" + ARGS,
        'ls[ARGS]{}get_weather[ARGS]{"days": 2}',
        '[{"name": "get_weather", "arguments": {"city": "Oslo"}, "id": "abc"}, {"name": "ls", "arguments": {}}]',
        '[{"name": "get_weather", "arguments": "{\\"city\\": \\"Oslo\\"}"}]',
    ],
    "gemma4": [
        "call:get_weather" + gemma(GEMMA_ARGS, '<|"|>'),
        "call:ls{}",
        'call:ls{}call:get_weather{days:2,city:<|"|>{a, b}<|"|>}',
    ],
    "function_gemma": ["call:get_weather{city:<escape>Oslo, N<escape>,days:3,metric:true}", "call:ls{}"],
    "kimi_k2": [
        K2.format(n="get_weather", i=0, a=ARGS),
        K2.format(n="ls", i=0, a="{}") + K2.format(n="get_weather", i=1, a='{"days": 1}'),
        'functions.ls:0<|tool_call_argument_begin|>{"a": 1}',
    ],
    "kimi_k3": [
        K3,
        '<|open|>call tool="a&quot;b" index="1"<|sep|><|open|>json type="object"<|sep|>'
        + ARGS
        + "<|close|>json<|sep|><|close|>call<|sep|>" + K3,
    ],
    "minimax_m2": [MINIMAX, '\n<invoke name="ls">\n</invoke>\n' + MINIMAX],
    "minicpm5": [
        '"get_weather">' + tagged("", '<param name="{k}">{v}</param>', ""),
        '"get_weather"><param name="city"><![CDATA[a < b\n& c]]></param><param name="days">4</param>',
        '"ls">',
    ],
    "muse_spark": [MUSE, '<atem:invoke name="ls">\n</atem:invoke>' + MUSE],
    "pythonic": [
        "[get_weather(" + ", ".join(f"{k}={v!r}" for k, v in VALUES) + ")]",
        '[ls(), files.read(path="a, b", opts={"deep": true, "n": null})]',
        "[ls(path=two words, n=2)]",
    ],
}


def main():
    out = []
    for name, texts in CASES.items():
        parser = importlib.import_module(f"mlx_lm.tool_parsers.{name}")
        for body in texts:
            calls = parser.parse_tool_call(body, TOOLS)
            calls = calls if isinstance(calls, list) else [calls]
            out.append(
                {
                    "parser": name,
                    "output": parser.tool_call_start + body + parser.tool_call_end,
                    "calls": [
                        {"id": c.get("id"), "name": c["name"], "arguments": c["arguments"]}
                        for c in calls
                    ],
                }
            )
    json.dump({"tools": TOOLS, "cases": out}, sys.stdout, indent=1, ensure_ascii=False)
    print()


main()
