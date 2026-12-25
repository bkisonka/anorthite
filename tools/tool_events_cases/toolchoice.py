"""tool_choice's forced call (serve/tool_calls.py, the dialects' forced_opening and service.py's continuation):
the refusals word for word, each dialect's opening, the point of a reply the opening goes in at, and the pieces
the pass that stopped there goes on with. The continuation runs on the oracle's own Service._continuation with a
tokenizer that makes one token of every text piece, so the pieces it encodes one by one show in the answer."""
import json

from tool_events_common import FORCED_DIALECT_NAMES, Add  # noqa: E402

TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
         {"name": "get_time"}]
STATES = ("reasoning", "content", "between", "header", "call")
TAILS = ("", "\n", "\n\n", "k>", "\nk", "|\n", "отв")


def add(cases):
    a = Add(cases)
    # test_tool_choice.Parsing - every shape, and the names the wrapper and the flat form spell
    for value, want in ((None, ["auto", None]), ("auto", ["auto", None]), ("none", ["none", None]),
                        ("required", ["required", None]), ({"type": "any"}, ["required", None]),
                        ({"type": "required"}, ["required", None]), ({"type": "auto"}, ["auto", None]),
                        ({"type": "none"}, ["none", None]),
                        ({"type": "function", "function": {"name": "a"}}, ["named", "a"]),
                        ({"type": "function", "name": "a"}, ["named", "a"]),
                        ({"type": "custom", "name": "a"}, ["named", "a"]),
                        ({"type": "function", "function": {"name": ""}, "name": "b"}, ["named", "b"]),
                        ({"type": "function", "function": {"name": None}, "name": "b"}, ["named", "b"]),
                        ({"type": "function", "function": {"name": False}, "name": "x"}, ["named", "x"]),
                        ({"type": "function", "function": {"name": 0}, "name": "z"}, ["named", "z"]),
                        ({"type": "function", "function": "not a dict", "name": "f"}, ["named", "f"]),
                        ({"type": "function", "function": {"name": "n"}, "namespace": ""}, ["named", "n"]),
                        ({"type": "function", "function": {"name": "n"}, "namespace": 5}, ["named", "n"]),
                        ({"type": "function", "namespace": "ns", "name": "a"}, ["named", "ns.a"]),
                        ({"type": "tool", "name": "a"}, ["named", "a"]),
                        ({"type": "function", "function": {"name": "аbc"}}, ["named", "аbc"])):
        a.primitive(f"tc of {json.dumps(value, ensure_ascii=False)[:60]}", "tool_choice_of", [value], expect=want)
    for value in ("sometimes", "", "AUTO", 3, 1.5, True, [], ["required"], {}, {"type": "banana"},
                  {"type": "function"}, {"type": "function", "function": {}}, {"type": "function", "function": "x"},
                  {"type": "tool", "name": ""}, {"type": "tool", "name": None},
                  {"type": "function", "function": {"name": 5}, "name": "x"},
                  {"type": "function", "function": {"name": ""}},
                  {"x": "y" * 200}, ["a long", "list", "of", "things", "that", "goes", "past", 120, "characters"] * 3):
        a.primitive(f"tc of error {json.dumps(value, ensure_ascii=False)[:60]}", "tool_choice_of", [value], error=True)
    # test_forcing - the family's opening where no dialect is named
    a.primitive("fc auto", "forced_call", ["auto", TOOLS], expect=[TOOLS, None])
    a.primitive("fc none", "forced_call", ["none", TOOLS], expect=[None, None])
    a.primitive("fc none no tools", "forced_call", ["none", None], expect=[None, None])
    a.primitive("fc auto no tools", "forced_call", ["auto", None], expect=[None, None])
    a.primitive("fc base required", "forced_call", ["required", TOOLS, "base"], expect=[TOOLS, "<tool_call>\n"])
    a.primitive("fc base required one", "forced_call", ["required", TOOLS[:1], "base"],
                expect=[TOOLS[:1], "<tool_call>\n<function=get_weather>\n"])
    a.primitive("fc required no tools", "forced_call", ["required", None], error=True)
    a.primitive("fc required empty tools", "forced_call", ["required", []], error=True)
    a.primitive("fc named missing", "forced_call", [{"type": "tool", "name": "c"}, TOOLS], error=True)
    a.primitive("fc named missing no tools", "forced_call", [{"type": "function", "function": {"name": "c"}}, None],
                error=True)
    a.primitive("fc named tool without a name", "forced_call", ["named", [{"name": "a"}, {}]], error=True)
    for missing in ("o'clock", 'say "hi"', 'a\'"b', "back\\slash", "tab\there", "line\nbreak", "часы", "x" * 80):
        a.primitive(f"fc named missing {missing!r}", "forced_call",
                    [{"type": "function", "function": {"name": missing}}, TOOLS], error=True)
    a.primitive("fc required two one unnamed", "forced_call", ["required", [{"name": "a"}, {}], "gemma4"],
                expect=[[{"name": "a"}, {}], "<|tool_call>call:"])
    # every dialect's opening: any tool, the only tool, a named one (the dialects' forced_opening)
    for name in FORCED_DIALECT_NAMES:
        d_name = None if name == "base" else name
        for label, choice, tools, want in (
                ("required two", "required", TOOLS, None),
                ("required one", "required", TOOLS[:1], None),
                ("named second", {"type": "function", "function": {"name": "get_time"}}, TOOLS, None),
                ("named first", {"type": "tool", "name": "get_weather"}, TOOLS, None)):
            args = [choice, tools] + ([d_name] if d_name else [])
            a.primitive(f"fc {name} {label}", "forced_call", args)
        a.primitive(f"fc {name} none", "forced_call", ["none", TOOLS] + ([d_name] if d_name else []), expect=[None, None])
    # the point of the reply the opening goes in at: behind a token, and on an end token
    for name in FORCED_DIALECT_NAMES:
        for state0 in STATES:
            for state in STATES:
                for buf in (True, False):
                    for pending in (True, False):
                        a.primitive(f"open point {name} {state0}>{state} buf{int(buf)} pend{int(pending)}",
                                    "forced_open_point", [name, state0, state, buf, pending])
        for state in STATES:
            for buf in (True, False):
                for pending in (True, False):
                    a.primitive(f"open at end {name} {state} buf{int(buf)} pend{int(pending)}",
                                "forced_open_at_end", [name, state, buf, pending])
    # the pieces the pass that goes on reads: every dialect, both reasons it stopped, every parser state and tail
    force = {"base": "<tool_call>\n<function=f>\n", "qwen35": "<tool_call>\n<function=f>\n",
             "qwen4": "<tool_call>\n<function=f>\n", "gemma4": "<|tool_call>call:f{",
             "deepseek41": "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n", "hy4flash": "<tool_calls:opensource><tool_call:opensource>f",
             "inkling2": "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":",
             "mistral5": "[TOOL_CALLS]f[ARGS]", "museglimmer": " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n"}
    for name in FORCED_DIALECT_NAMES:
        for ended in (False, True):
            for state in STATES:
                for tail in TAILS:
                    a.primitive(f"continuation {name} ended{int(ended)} {state} tail {tail!r}", "forced_continuation",
                                [name, state, "", "", tail, force[name], ended])
    # Muse-Glimmer names a recipient in its header: the prefix finishes a header the model left open
    from serve.models.museglimmer import EOM, MESSAGE, ROLE, START  # noqa: E402
    for buf in ("", "assis", ROLE, "assis" + ROLE, " to=use", " to=user" + MESSAGE + "hi"):
        for prefix in ("", START + ROLE, ROLE):
            a.primitive(f"continuation museglimmer header buf {buf!r} prefix {prefix!r}", "forced_continuation",
                        ["museglimmer", "header", buf, prefix, "", force["museglimmer"], False])
    for buf in ("", "<|message|>", " to=tool"):
        a.primitive(f"continuation museglimmer content buf {buf!r}", "forced_continuation",
                    ["museglimmer", "content", buf, START + ROLE, "т\n", force["museglimmer"], False])
