"""Replacement chat templates must show the model how to call tools when the
harness sends a system message (it always does)."""

from __future__ import annotations

from pathlib import Path

import pytest

jinja2 = pytest.importorskip("jinja2")

from repere_suites.dvv.bench import serve  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "python", "description": "run code",
                                           "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}}]
INSTRUCTION = "Output any function calls within <function_calls></function_calls> XML tags."


def _render(path: Path, messages, tools):
    env = jinja2.Environment()
    env.filters["tojson"] = lambda v, **k: __import__("json").dumps(v)
    return env.from_string(path.read_text()).render(messages=messages, tools=tools,
                                                    add_generation_prompt=True, eos_token="<|endoftext|>")


def _profiles_with_template():
    return [p for p in serve.load_profiles().values() if p.get("chat_template")]


def test_every_listed_template_exists():
    profs = _profiles_with_template()
    assert {p["name"] for p in profs} >= {"olmo3-7b", "olmo3.1-32b"}
    for p in profs:
        assert serve.chat_template(p).is_file()
        assert len(serve.chat_template_sha256(p)) == 64


@pytest.mark.parametrize("prof", _profiles_with_template(), ids=lambda p: p["name"])
def test_tool_instructions_reach_the_model_with_a_system_message(prof):
    path = serve.chat_template(prof)
    msgs = [{"role": "system", "content": "You are a seismologist."}, {"role": "user", "content": "go"}]
    text = _render(path, msgs, TOOLS)
    assert INSTRUCTION in text and '"name": "python"' in text
    # and a past tool call renders in the form the olmo3 parser reads back
    msgs += [{"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "python", "arguments": {"code": "print(1)"}}}]},
             {"role": "tool", "content": "1"}]
    text = _render(path, msgs, TOOLS)
    assert '<function_calls>python(code="print(1)")</function_calls>' in text


@pytest.mark.parametrize("prof", _profiles_with_template(), ids=lambda p: p["name"])
def test_no_tools_unchanged(prof):
    text = _render(serve.chat_template(prof), [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], None)
    assert "function_calls" not in text
