#!/usr/bin/env python3
"""Writes the tool_choice section of tests/program/render_openai_fixture.json from the python oracle.

    python3 tools/render_openai_golden.py [FIXTURE.json]

A request's tool_choice on the MSG path (the oracle's Service._prepare_text: frontend.openai_to_messages, then
frontend.forced_call over its tools, then the render with the thinking kwargs; a forced call's opening ends a
no-thinking prompt) - on a real Service over the mock engine, no pack. "none" leaves the prompt no tools; a choice
the oracle refuses is recorded with its text. The fixture's other sections (cases, refusals, the Gemma-like
template) are the 25.12 driver's and are carried over unchanged.

tests/program/render_openai_golden_test.cpp replays each case through the port's apply_tool_choice and render_chat
and compares the prompt, or the refusal's text, with the oracle's.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.engine.mock import MockEngine  # noqa: E402
from serve import frontend  # noqa: E402
from serve.frontend import forced_call  # noqa: E402
from serve.models.gemma4 import Gemma4  # noqa: E402
from serve.models.qwen import Qwen  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

FIXTURE = ROOT / "tests/program/render_openai_fixture.json"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Погода в городе",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                            "required": ["city"]}}},
         {"type": "function", "function": {"name": "get_time", "description": "Время в городе",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
ASK = "Погода в Москве на 2 дня и время?"
HISTORY = [{"role": "system", "content": "Ты помощник."},
           {"role": "user", "content": ASK},
           {"role": "assistant", "content": None,
            "tool_calls": [{"id": "call_a", "type": "function",
                            "function": {"name": "get_weather", "arguments": "{\"city\": \"Москва\", \"days\": 2}"}}]},
           {"role": "tool", "tool_call_id": "call_a", "content": "+3, дождь"},
           {"role": "user", "content": "А время?"}]
CHOICES = [None, "auto", "none", "required", {"type": "function", "function": {"name": "get_time"}},
           {"type": "tool", "name": "get_time"}, {"type": "any"}, {"type": "auto"}]
THINKING = [{}, {"reasoning_effort": "none"}, {"reasoning_effort": "low"}, {"enable_thinking": False},
            {"chat_template_kwargs": {"enable_thinking": False}}, {"reasoning_effort": "high"}]
REFUSALS = [("sometimes", "an unknown word"), (3, "a number"), ({"type": "banana"}, "an unknown type"),
            ({"type": "function"}, "a named choice with no name"), ({"type": "function", "function": {"name": "nope"}},
             "a tool the request lacks"), ("required", "required with no tools"), ("required", "required with empty tools")]


def oracle(dialect, source, request):
    """The request's template kwargs (what the daemon puts in the MSG body) and either its prompt or the refusal,
    on the oracle's text path."""
    tok = ByteTokenizer()
    engine = MockEngine(tok, "ok", max_context=8192)
    svc = Service(engine, tok, dialect.template(source), dialect=dialect)
    kwargs = {}
    try:
        messages, tools, kw = dialect.openai_to_messages(request)
        # the request's own settings are what the daemon puts in the MSG body (a dialect's own additions - Gemma-4's
        # bos_token and its thinking switch - the port's template_kwargs makes itself)
        _, _, kwargs = frontend.openai_to_messages(request, dialect.late_system)
        tools, force = forced_call(request.get("tool_choice"), tools, dialect.forced_opening)
        kw = svc.thinking_kwargs(kw)
        tail = dialect.nothink_lead + force if force and kw.get("enable_thinking", True) is False else ""
        prompt, _, _ = svc.render_text(messages, tools, kw)
        return {"kwargs": kwargs, "expect": prompt + tail, "oracle_error": ""}
    except (ValueError, NotImplementedError) as e:
        return {"kwargs": kwargs, "expect": "", "oracle_error": f"{type(e).__name__}: {e}"}


def main():
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURE   # where the fixture is written (default: its own place)
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    gemma_like = fixture["gemma_like_template"]
    default = (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
    templates = {"default": default, "gemma_like": gemma_like}
    dialects = [("qwen", "qwen35", Qwen()), ("gemma4", "gemma4", Gemma4())]   # the oracle's template dialects
    cases = []
    for t_name, source in templates.items():
        for d_name, flavor, dialect in dialects:
            for with_tools in (True, False):
                for thinking in THINKING:
                    request = {"messages": HISTORY, **({"tools": TOOLS} if with_tools else {}), **thinking}
                    for choice in CHOICES:
                        req = dict(request, tool_choice=choice) if choice is not None else dict(request)
                        out = oracle(dialect, source, req)
                        label = f"tc {t_name}/{d_name} tools{int(with_tools)} {json.dumps(thinking, ensure_ascii=False)} choice {json.dumps(choice, ensure_ascii=False)}"
                        cases.append({"name": label, "template": t_name, "dialect": d_name, "flavor": flavor,
                                      "request": req, **out})
            for choice, why in REFUSALS:
                for with_tools in (True, False):
                    req = {"messages": HISTORY, **({"tools": TOOLS} if with_tools else {})}
                    if with_tools and why in ("required with no tools", "required with empty tools"):
                        continue
                    if not with_tools and why == "required with empty tools":
                        req["tools"] = []
                    req["tool_choice"] = choice
                    out = oracle(dialect, source, req)
                    cases.append({"name": f"tc refuse {t_name}/{d_name} {why} tools{int(with_tools)}", "template": t_name,
                                  "dialect": d_name, "flavor": flavor, "request": req, **out})
    fixture["tool_choice"] = cases
    dest.write_text(json.dumps(fixture, ensure_ascii=False, indent=1), encoding="utf-8")
    refused = sum(1 for c in cases if c["oracle_error"])
    print(f"{dest}: tool_choice {len(cases)} cases ({refused} refusals)")


if __name__ == "__main__":
    main()
