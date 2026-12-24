"""Core corpus: the qwen family (the by-text OutputParser and the by-id Qwen4Parser), the shared primitives, the
ends_in_a_quote probes and the shared JsonCall/JsonPrefix machinery. Lifted from serve/tests:
test_tool_param_decode, test_quoted_call_values, test_tool_tags_in_text, test_call_in_thinking,
test_quoted_think_end, test_content_fences, test_stray_backtick, test_marker_in_a_quote (parser parts),
test_tool_choice (the Parsing primitives), test_tool_order (the parser case)."""
import json

from tool_events_common import Add, chunks, parse_primitive, apply_marks

# --- schemas, verbatim from the tests -------------------------------------------------
NULLABLE = {"anyOf": [{"type": "string", "minLength": 1, "maxLength": 1000}, {"type": "null"}]}
TOOL = {"name": "write_note", "parameters": {"type": "object", "properties": {
    "path": NULLABLE,
    "one": {"oneOf": [{"type": "string"}, {"type": "null"}]},
    "only": {"anyOf": [{"type": "string"}]},
    "listed": {"type": ["string", "null"]},
    "plain": {"type": "string"},
    "mixed": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
    "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    "n": {"type": "integer"},
    "free": {},
}}}
BARE = {"name": "log_visit", "parameters": {"type": "object", "properties": {
    "day": {"anyOf": [{"type": "number"}, {"type": "string"}]},
    "listed": {"type": ["number", "string"]},
    "nullable": {"anyOf": [{"type": "number"}, {"type": ["string", "null"]}]},
    "constrained": {"anyOf": [{"type": "number"}, {"type": "string", "maxLength": 4}]},
}}}
UNION = {"name": "automation", "parameters": {"type": "object", "properties": {},
    "oneOf": [{"$ref": "#/$defs/view"}, {"$ref": "#/$defs/write"}],
    "$defs": {
        "id": {"type": "string"},
        "view": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["view"]},
                                                  "id": {"$ref": "#/$defs/id"}}},
        "write": {"oneOf": [{"$ref": "#/$defs/create"}]},
        "create": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["create"]},
                                                    "name": {"type": "string"}, "every": {"type": "integer"}}},
    }}}
SOS = {"name": "Send", "parameters": {"type": "object", "properties": {"message": {"anyOf": [
    {"type": "string"}, {"oneOf": [
        {"type": "object", "properties": {"type": {"const": "stop"}}},
        {"$ref": "#/$defs/approve"}]}]}},
    "$defs": {"approve": {"type": "object", "properties": {"type": {"const": "approve"}}}}}}
EDIT = {"name": "Edit", "parameters": {"type": "object", "properties": {
    "file_path": {"type": "string"}, "old_string": {"type": "string"},
    "new_string": {"type": "string"}, "replace_all": {"type": "boolean"},
    "count": {"type": "integer"}}}}
WEATHER2 = {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "metric": {"type": "boolean"}}, "required": ["city", "metric"]}}
WRITE = {"name": "write", "parameters": {"properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}
WRITE_META = {"name": "write", "parameters": {"properties": {
    "content": {"type": "string"}, "meta": {"type": "object"}, "path": {"type": "string"},
    "replace_all": {"type": "boolean"}}}}
TIT_TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}}}},
    {"name": "run", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]
BASH_TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
PATH_TOOLS = [{"name": "write", "parameters": {"properties": {"path": {"type": "string"}}}}]
ORDER_TOOLS = [{"type": "function", "function": {"name": n, "parameters": {"type": "object",
                "properties": {"a": {"type": "string"}}}}} for n in ["read", "write", "edit", "bash", "grep", "glob",
                                                                     "fetch", "todo", "task", "ctx7"]][::-1]

CALL_START, CALL_END = "<tool_call>", "</tool_call>"
FUNC_START, FUNC_END = "<function=", "</function>"
PARAM_START, PARAM_END = "<parameter=", "</parameter>"


def call_write(value, schema_tool="write", extra_path=True):
    """A full write call whose content value is `value`, as test_quoted_call_values builds them."""
    head = (f"{CALL_START}\n{FUNC_START}{schema_tool}>\n{PARAM_START}path>\nprobe.txt\n{PARAM_END}\n"
            if extra_path else f"{CALL_START}\n{FUNC_START}{schema_tool}>\n")
    return f"{head}{PARAM_START}content>\n{value}\n{PARAM_END}\n{FUNC_END}\n{CALL_END}"


def tit_call(name, **params):
    """A tags_in_text call: the tags spelled literally (marks are applied per flavor later)."""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"{CALL_START}\n<function={name}>\n{body}</function>\n{CALL_END}"


TIT_OPEN, TIT_CLOSE, TIT_THINK = "\x00open\x00", "\x00close\x00", "\x00think\x00"

TIT_VALUES = {
    "a call close in the value": 's = "</tool_call>"\nprint(s)',
    "a parameter close in the value": 'end = "</parameter>"\nx = 1',
    "a parameter close on its own line": "a\n</parameter>\nb",
    "a function close in the value": 'print("</function>")',
    "a whole call close in the value": 'expected = """\n</parameter>\n</function>\n</tool_call>\n"""\nassert parse(x) == expected',
    "a call open and close in the value": 'x = "<tool_call>"\ny = "</tool_call>"',
}
TIT_PROSE = {
    "inline code": "To call a tool the model writes `<tool_call>` and then the function.",
    "mid-sentence": "The model emits <tool_call> when it wants a tool, then stops.",
    "on its own line": "The format starts with\n<tool_call>\nand ends with </tool_call>.",
    "a fenced example": "Example:\n```\n<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n</function>\n"
                        "</tool_call>\n```\nThat is the format.",
}

QCV_VALUES = {
    "quoted call": f"example transcript:\n{CALL_START}\n{FUNC_START}write>\n{PARAM_START}path>\nx.txt\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\nafter block",
    "quoted call at the end": f"example transcript:\n{CALL_START}\n{FUNC_START}write>\n{PARAM_START}path>\nx.txt\n{PARAM_END}\n{FUNC_END}\n{CALL_END}",
    "heredoc": "python3 - <<'PY'\nprint('''" + CALL_START + "\n" + FUNC_START + "write>\n" + PARAM_START + "path>\nx.txt\n" + PARAM_END + "\n" + FUNC_END + "\n" + CALL_END + "''')\nPY",
    "repeated parameter": f"head part\n{PARAM_END}\n{PARAM_START}content>\ntail part",
    "unclosed opener in prose": "A call starts with `" + FUNC_START + "NAME>` and its parameters follow.",
    "unclosed opener in code": 'opener = "' + FUNC_START + '"\n',
    "unclosed function with parameter": "example:\n" + FUNC_START + "foo>\n" + PARAM_START + "x>\nunfinished",
    "whole close inside": (f"line 1\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\n"
                           "line 5 with \"quotes\" and <tags>\nlast line END"),
    "whole close twice": f"a\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\nb\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\nc",
    "whole close at the end": f"the parser stops at:\n{PARAM_END}\n{FUNC_END}\n{CALL_END}",
}


def add(cases):
    add_primitives(cases)
    add_param_decode(cases)
    add_quoted_call_values(cases)
    add_tags_in_text(cases)
    add_call_in_thinking(cases)
    add_quoted_think_end(cases)
    add_content_fences(cases)
    add_stray_backtick(cases)
    add_probes(cases)
    add_finish_edges(cases)
    add_json_machinery(cases)
    add_order(cases)


def add_primitives(cases):
    a = Add(cases)
    # test_tool_choice.Parsing.test_shapes_of_every_api
    for value, want in ((None, ["auto", None]), ("auto", ["auto", None]), ("none", ["none", None]),
                        ("required", ["required", None]), ({"type": "any"}, ["required", None]),
                        ({"type": "auto"}, ["auto", None]), ({"type": "none"}, ["none", None]),
                        ({"type": "function", "function": {"name": "a"}}, ["named", "a"]),
                        ({"type": "function", "name": "a"}, ["named", "a"]),
                        ({"type": "function", "namespace": "ns", "name": "a"}, ["named", "ns.a"]),
                        ({"type": "tool", "name": "a"}, ["named", "a"])):
        a.primitive(f"tool_choice_of {json.dumps(value)[:40]}", "tool_choice_of", [value], expect=want)
    for value in ("sometimes", 3, [], {"type": "banana"}, {"type": "function"}, {"type": "tool", "name": ""}):
        a.primitive(f"tool_choice_of error {json.dumps(value)[:40]}", "tool_choice_of", [value], error=True)
    # test_forcing
    tools = [{"name": "a"}, {"name": "b"}]
    a.primitive("forced_call auto", "forced_call", ["auto", tools], expect=[tools, None])
    a.primitive("forced_call none", "forced_call", ["none", tools], expect=[None, None])
    a.primitive("forced_call required two", "forced_call", ["required", tools], expect=[tools, CALL_START + "\n"])
    a.primitive("forced_call required one", "forced_call", ["required", tools[:1]],
                expect=[tools[:1], CALL_START + "\n<function=a>\n"])
    a.primitive("forced_call named b", "forced_call", [{"type": "tool", "name": "b"}, tools],
                expect=[tools, CALL_START + "\n<function=b>\n"])
    a.primitive("forced_call required no tools", "forced_call", ["required", None], error=True)
    a.primitive("forced_call named missing", "forced_call", [{"type": "tool", "name": "c"}, tools], error=True)
    a.primitive("forced_call none no tools", "forced_call", ["none", None], expect=[None, None])
    # test_quoted_call_values.test_hold_back_matches_reference_across_edge_cases
    tag_sets = [(), ("", "x"), ("</think>",), ("<tool_call>",),
                ("</think>", "\n\n<tool_call>", "<tool_call>"), ("ababa", "baba", "abc"),
                ["</parameter>", "</function>"]]
    texts = ["", "hello world", "<", "</", "</t", "</think", "</think>",
             "abc\n", "abc\n\n", "abc\n\n<tool_cal", "abc\n\n<tool_call>",
             "zzabab", "zzaba", "zzb", "zz</param", "zz</func"]
    for tags in tag_sets:
        for text in texts:
            a.primitive(f"hold_back {list(tags)!r} {text!r}", "hold_back", [text, list(tags)], expect=None)
    # test_tool_param_decode.test_non_dict_properties_does_not_crash
    for bad in (["a"], "foo", 1, True):
        a.primitive(f"properties_of non-dict {json.dumps(bad)}", "properties_of",
                    [{"name": "f", "parameters": {"type": "object", "properties": bad}}], expect={})


def _pcase(a, name, body, schema, want_args):
    """One parse_tool_call primitive case."""
    a.primitive(name, "parse_tool_call", [body, schema], expect={"name": schema["name"], "arguments": want_args})


def add_param_decode(cases):
    a = Add(cases)

    def call_body(name, value):
        return f"<function=write_note>\n<parameter={name}>\n{value}\n</parameter>\n</function>"

    for name in ("path", "one", "only", "listed", "plain"):
        for v in ("notes/x.txt", "123", "true", '["a"]'):
            _pcase(a, f"parse text stays text {name} {v[:10]}", call_body(name, v), TOOL,
                   {name: v})
    for name in ("path", "one", "listed"):
        _pcase(a, f"parse null is null {name}", call_body(name, "null"), TOOL, {name: None})
    for name in ("only", "plain"):
        _pcase(a, f"parse null stays text {name}", call_body(name, "null"), TOOL, {name: "null"})
    _pcase(a, "parse multiline text", call_body("path", "a\nb"), TOOL, {"path": "a\nb"})
    _pcase(a, "parse count 7", call_body("count", "7"), TOOL, {"count": 7})
    _pcase(a, "parse count null", call_body("count", "null"), TOOL, {"count": None})
    _pcase(a, "parse n 5", call_body("n", "5"), TOOL, {"n": 5})
    _pcase(a, "parse free array", call_body("free", "[1, 2]"), TOOL, {"free": [1, 2]})
    body = ("<function=write_note>\n<parameter=path>\nnotes/x.txt\n</parameter>\n"
            "<parameter=one>\n42\n</parameter>\n</function>")
    _pcase(a, "parse two parameters", body, TOOL, {"path": "notes/x.txt", "one": "42"})

    # LiteralParameterClosers: the value shapes the tool grammar accepts
    metric = "<parameter=metric>\ntrue\n</parameter>\n"
    for value, last in (("ab</parameter> x", False), ("a\n</parameter>\nb", False), ("a</parameter> \t\nb", False),
                        ("ends with the tag\n</parameter>", True), ("<parameter=x>\n</parameter>\n</pre>", True),
                        ("x\n</parameter>\nmore", True), ("x</parameter>\u00a0</function>y", True),
                        ("x</parameter>\u3000<parameter=bogus>y", False),
                        ("x</parameter> \u2028</function>y", True), ("x</parameter>\x1c<parameter=z>y", False)):
        city = f"<parameter=city>\n{value}\n</parameter>\n"
        body = "<function=get_weather>\n" + (metric + city if last else city + metric) + "</function>"
        _pcase(a, f"parse grammar value {value[:24]!r}", body, WEATHER2, {"metric": True, "city": value})
        text = "<tool_call>\n" + body + "\n</tool_call>"
        for step in (1, 7):
            feeds = chunks(text, step)
            a.events(f"stream grammar value {value[:24]!r} w{step}", "text", feeds, thinking=False,
                     tools=[WEATHER2], stream_tools=True)

    # BareTypeUnion
    for name, want_pairs in (("day", (("2026-12-10", "2026-12-10"), ("2026", "2026"), ("1.5", "1.5"), ("null", "null"))),
                             ("listed", (("2026-12-10", "2026-12-10"), ("2026", "2026"), ("1.5", "1.5"), ("null", "null"))),
                             ("nullable", (("2026", "2026"), ("null", None))),
                             ("constrained", (("2026", 2026), ('"2026-12-10"', "2026-12-10")))):
        for v, want in want_pairs:
            body = f"<function=log_visit>\n<parameter={name}>\n{v}\n</parameter>\n</function>"
            _pcase(a, f"parse bare {name} {v[:12]}", body, BARE, {name: want})
            text = "<tool_call>\n" + body + "\n</tool_call>"
            for step in (1, 7):
                a.events(f"stream bare {name} {v[:12]} w{step}", "text", chunks(text, step), thinking=False,
                         tools=[BARE], stream_tools=True)

    # UnionParameters
    body = ("<function=automation>\n<parameter=mode>\ncreate\n</parameter>\n"
            "<parameter=name>\n123\n</parameter>\n<parameter=every>\n8\n</parameter>\n</function>")
    _pcase(a, "parse union create", body, UNION, {"mode": "create", "name": "123", "every": 8})
    body = ("<function=automation>\n<parameter=mode>\nview\n</parameter>\n"
            "<parameter=id>\n42\n</parameter>\n</function>")
    _pcase(a, "parse union view", body, UNION, {"mode": "view", "id": "42"})
    text = ("<tool_call>\n<function=automation>\n<parameter=name>\n123\n</parameter>\n"
            "<parameter=every>\n8\n</parameter>\n</function>\n</tool_call>")
    for step in (1, 7):
        a.events(f"stream union w{step}", "text", chunks(text, step), thinking=False, tools=[UNION],
                 stream_tools=True)

    # StringOrObjectUnion
    def sos_check(label, values, schema):
        params = "".join(f"<parameter=message>\n{v}\n</parameter>\n" for v in values)
        body = f"<function=Send>\n{params}</function>"
        return body, label

    sos_values = ["a\n\n## b", "true", "42", "null", "[1]", "text with {braces}",
                  "{", "{ and } are\nbraces", "{draft} the README is out of date", "{{name}}", ""]
    for v in sos_values:
        body, label = sos_check("", [v], SOS)
        _pcase(a, f"parse sos raw {v[:18]!r}", body, SOS, {"message": v})
        wire = "<tool_call>\n" + body + "\n</tool_call>"
        for step in (1, 7):
            a.events(f"stream sos raw {v[:18]!r} w{step}", "text", chunks(wire, step), thinking=False,
                     tools=[SOS], stream_tools=True)
    body, _ = sos_check("", ['"{text}"'], SOS)
    _pcase(a, "parse sos quoted json", body, SOS, {"message": "{text}"})
    body, _ = sos_check("", ["{draft}", "second"], SOS)
    _pcase(a, "parse sos reopened braces", body, SOS, {"message": "{draft}\n</parameter>\n<parameter=message>\nsecond"})
    body, _ = sos_check("", ['{"type": "stop"}'], SOS)
    _pcase(a, "parse sos object stop", body, SOS, {"message": {"type": "stop"}})
    body, _ = sos_check("", ['{"type": "approve"}'], SOS)
    _pcase(a, "parse sos object approve", body, SOS, {"message": {"type": "approve"}})
    body, _ = sos_check("", ['{"type": "stop"}', '{"type": "approve"}'], SOS)
    _pcase(a, "parse sos two objects", body, SOS, {"message": {"type": "approve"}})
    body, _ = sos_check("", ['{ "type": "stop" }', '{ "type": "approve" }'], SOS)
    _pcase(a, "parse sos two spaced objects", body, SOS, {"message": {"type": "approve"}})
    for ref, name in (("a~1b", "a/b"), ("a~0b", "a~b"), ("a~01b", "a~1b")):
        schema = {"name": "Send", "parameters": {
            "type": "object",
            "$defs": {ref: {"type": "integer"},
                      name: {"type": "object", "properties": {"ok": {"type": "integer"}}}},
            "properties": {"message": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/" + ref}]}}}}
        for v, want in (("42", "42"), ('{"ok": 1}', {"ok": 1})):
            params = f"<parameter=message>\n{v}\n</parameter>\n"
            body = f"<function=Send>\n{params}</function>"
            _pcase(a, f"parse sos ref {ref} {v[:10]}", body, schema, {"message": want})

    # RepeatedNonStringParameters (#523)
    body = ("<function=Edit>\n<parameter=file_path>\n/tmp/a.v\n</parameter>\n"
            "<parameter=old_string>\nx\n</parameter>\n<parameter=new_string>\ny\n</parameter>\n"
            "<parameter=replace_all>\nfalse\n</parameter>\n"
            "<parameter=replace_all>\nfalse\n</parameter>\n"
            "<parameter=count>\n3\n</parameter>\n"
            "<parameter=count>\n3\n</parameter>\n</function>")
    _pcase(a, "parse repeated bool int", body, EDIT,
           {"file_path": "/tmp/a.v", "old_string": "x", "new_string": "y", "replace_all": False, "count": 3})
    text = ("<tool_call>\n<function=Edit>\n<parameter=file_path>\n/tmp/a.v\n</parameter>\n"
            "<parameter=replace_all>\nfalse\n</parameter>\n"
            "<parameter=replace_all>\nfalse\n</parameter>\n</function>\n</tool_call>")
    for step in (1, 7):
        a.events(f"stream repeated bool w{step}", "text", chunks(text, step), thinking=False, tools=[EDIT],
                 stream_tools=True)
    body = ("<function=Edit>\n<parameter=new_string>\na\n</parameter>\n<parameter=new_string>\nb\n</parameter>\n"
            "</function>")
    _pcase(a, "parse string keeps reopened", body, EDIT,
           {"new_string": "a\n</parameter>\n<parameter=new_string>\nb"})

    # StreamedCall checks of test_tool_param_decode
    for name, v, want in (("path", "notes/x.txt", "notes/x.txt"), ("path", "123", "123"), ("path", "null", None),
                          ("plain", "123", "123"), ("n", "5", 5), ("count", "null", None)):
        text = "<tool_call>\n" + call_body(name, v) + "\n</tool_call>"
        for step in (1, 7):
            a.events(f"stream param {name} {v[:10]} w{step}", "text", chunks(text, step), thinking=False,
                     tools=[TOOL], stream_tools=True)


def add_quoted_call_values(cases):
    a = Add(cases)
    for label, value in QCV_VALUES.items():
        body = value
        text = call_write(value)
        for stream in (False, True):
            for size in (1, 7):
                a.events(f"qcv {label} s{int(stream)} w{size}", "text", chunks(text, size), thinking=False,
                         tools=[WRITE], stream_tools=stream)
    # prose between two calls
    first, second = call_write("one"), call_write("two")
    a.events("qcv prose between calls", "text", [first + "\nnow the second:\n" + second], thinking=False,
             tools=[WRITE], stream_tools=True)
    # whole close inside a value then a second call
    value = QCV_VALUES["whole close inside"]
    text = call_write(value) + "\n" + call_write("two")
    for stream in (False, True):
        for size in (1, 7):
            a.events(f"qcv whole close then second s{int(stream)} w{size}", "text", chunks(text, size),
                     thinking=False, tools=[WRITE], stream_tools=stream)
    # prose after a call that never closes again is content
    text = call_write("one") + "\ndone, the file is written."
    for stream in (False, True):
        for size in (1, 7):
            a.events(f"qcv prose after unclosed s{int(stream)} w{size}", "text", chunks(text, size),
                     thinking=False, tools=[WRITE], stream_tools=stream)
    # an unclosed quoted function preserves the following text and calls
    value = QCV_VALUES["unclosed function with parameter"]
    first, second = call_write(value), call_write("two")
    for tail in ("\nafter the call", "\nnow the second:\n" + second):
        text = first + tail
        for stream, tools in ((False, [WRITE]), (True, [WRITE]), (True, None)):
            for size in (1, 7):
                a.events(f"qcv unclosed fn {tail[:16]!r} s{int(stream)} t{int(tools is not None)} w{size}", "text",
                         chunks(text, size), thinking=False, tools=tools, stream_tools=stream)
    # a malformed call falls back to content
    for stream in (False, True):
        a.events(f"qcv malformed s{int(stream)}", "text",
                 [f"{CALL_START}\nnot a function call\n{CALL_END} after"], thinking=False, tools=[WRITE],
                 stream_tools=stream)
    # a missing </tool_call> preserves the parsed arguments
    text = f"{CALL_START}\n{FUNC_START}write_file>\n{PARAM_START}content>\nhello\n{PARAM_END}\n{FUNC_END}"
    a.events("qcv missing closer", "text", [text], thinking=False, tools=[WRITE], stream_tools=True)
    # a large call across many chunks (the 1000-line payload trimmed to 60: the same paths, a bounded fixture)
    big = "line with some code and text 0123456789\n" * 60
    meta = {"items": list(range(50)), "ok": True}
    text = (f"before\n{CALL_START}\n{FUNC_START}write>\n"
            f"{PARAM_START}content>\n{big}\n{PARAM_END}\n"
            f"{PARAM_START}meta>\n{json.dumps(meta)}\n{PARAM_END}\n"
            f"{FUNC_END}\n{CALL_END}\nafter")
    for stream in (False, True):
        a.events(f"qcv big multichunk s{int(stream)}", "text", chunks(text, 7), thinking=False,
                 tools=[WRITE_META], stream_tools=stream)
    # the parity samples of test_stream_tools_event_by_event_parity
    samples = [
        *[call_write(v) for v in QCV_VALUES.values()],
        call_write(QCV_VALUES["whole close inside"]) + "\n" + call_write("two"),
        call_write(QCV_VALUES["unclosed function with parameter"]) + "\nnow the second:\n" + call_write("two"),
        call_write("one") + "\nprose between\n" + call_write("two") + "\ndone.",
        f"plan\n</think>\n\n{CALL_START}\n{FUNC_START}write>\n{PARAM_START}meta>\n"
        f'{{"note": "a {PARAM_END} b {CALL_END} c", "nums": [1, 2, 3]}}\n{PARAM_END}\n'
        f"{PARAM_START}content>\nhello\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\ntail",
        f"{CALL_START}\n{FUNC_START}write>\n{PARAM_START}path>\na.txt\n{PARAM_END}\n"
        f"{PARAM_START}replace_all>\nfalse\n{PARAM_END}\n"
        f"{PARAM_START}replace_all>\nfalse\n{PARAM_END}\n{FUNC_END}\n{CALL_END}",
        f"{CALL_START}\nnot a call\n{CALL_END}\nafter",
        f"{CALL_START}\n{FUNC_START}write>\n{PARAM_START}path>\na.txt\n{PARAM_END}\n{FUNC_END}",
    ]
    for idx, text in enumerate(samples):
        thinking = "</think>" in text
        for tools in ([WRITE_META], None):
            for stream in (False, True):
                for step in (1, 3, 7, 19):
                    a.events(f"parity {idx} t{int(tools is not None)} s{int(stream)} w{step}", "text",
                             chunks(text, step), thinking=thinking, tools=tools, stream_tools=stream)


def add_tags_in_text(cases):
    a = Add(cases)
    from tool_events_common import QWEN4_MARKS

    def tit_case(label, reply_text, flavor, thinking, chars):
        # the test's placeholder tags stand for the model's own tags, in one pass, so a tag written inside a value
        # (a literal, no placeholder) stays text. The by-id flavor receives the Detokenizer's marks, by-text the
        # literals.
        if flavor == "id":
            form = {TIT_OPEN: QWEN4_MARKS["<tool_call>"], TIT_CLOSE: QWEN4_MARKS["</tool_call>"],
                    TIT_THINK: QWEN4_MARKS["</think>"]}
        else:
            form = {TIT_OPEN: CALL_START, TIT_CLOSE: CALL_END, TIT_THINK: "\n</think>\n\n"}
        text = reply_text
        for placeholder, tag in form.items():
            text = text.replace(placeholder, tag)
        feeds = list(text) if chars else [text]
        a.events(f"tit {label} {flavor} th{int(thinking)} c{int(chars)}", flavor, feeds, thinking=thinking,
                 tools=TIT_TOOLS, stream_tools=False)
    for what, value in TIT_VALUES.items():
        reply = "Writing it.\n\n" + tit_call("write_file", path="a.py", content=value)
        for flavor in ("text", "id"):
            for thinking in (False, True):
                reply_full = ("Thinking it over." + TIT_THINK if thinking else "") + reply
                for chars in (False, True):
                    tit_case(what, reply_full, flavor, thinking, chars)
    value = '"</parameter>\\n</function>"'
    reply = tit_call("run", cmd=value)
    for flavor in ("text", "id"):
        for thinking in (False, True):
            reply_full = ("Thinking it over." + TIT_THINK if thinking else "") + reply
            for chars in (False, True):
                tit_case("shell two closes", reply_full, flavor, thinking, chars)
    lead = "I ended up writing a messy draft with unfinished helpers; I will rewrite it cleanly:"
    body = "def answer():\n    return 42"
    reply = lead + tit_call("write_file", content=body, path="answer.py")
    for flavor in ("text", "id"):
        for thinking in (False, True):
            reply_full = ("Thinking it over." + TIT_THINK if thinking else "") + reply
            for chars in (False, True):
                tit_case("glued call", reply_full, flavor, thinking, chars)
    for what, text in TIT_PROSE.items():
        for flavor in ("text", "id"):
            for thinking in (False, True):
                reply_full = ("Thinking it over." + TIT_THINK if thinking else "") + text
                for chars in (False, True):
                    tit_case(f"prose {what}", reply_full, flavor, thinking, chars)
    for flavor in ("text", "id"):
        for thought in ("Hmm, I would emit <tool_call> here, but no tool fits.",
                        "The syntax is `<tool_call>\n<function=run>` then params."):
            reply = thought + TIT_THINK + "Answer."
            for chars in (False, True):
                tit_case(f"thinking quotes {thought[:20]!r}", reply, flavor, True, chars)


def add_call_in_thinking(cases):
    a = Add(cases)
    call = f"{CALL_START}\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n{CALL_END}"
    texts = [
        ("call ends thinking", "let me look\n" + call),
        ("thinking after call", "plan\n" + call + "\nmore\n</think>\n\nanswer"),
        ("two calls in thinking", "plan\n" + call + "\n" + call),
        ("quoted call in fence", "the format is:\n\n```\n" + call + "\n```\n\nthat is how I call it\n</think>\n\n" + call),
        ("quoted call inline span", "a call starts with `<tool_call>` and a name\n</think>\n\nanswer"),
        ("split opener", "plan\n<tool_cl"),
        ("quote earlier line", 'a thought with an open quote: " here\nthe next line is clean\n' + call),
        ("call starts line in string", 'a quoted example: "plan\n' + call + '\nend of the quote"\n'),
        ("call mid-line in string", 'a quoted example: "plan ' + call + ' end"\n'),
        ("call after thinking", "plan\n</think>\n\n" + call),
        ("mid-line mention", "the template reads a `<tool_call>` before its own `</think>`; a call in the middle of"
                             " a sentence is the text it writes about\n</think>\n\nanswer"),
        ("line-start mention no name", "plan\n<tool_call> is how the turn ends\n</think>\n\nanswer"),
        ("mention then real call", "I will use <tool_call> here\n" + call),
    ]
    for label, text in texts:
        for st in (True, False):
            for w in (1, 2, 3, 7, 10 ** 5):
                a.events(f"cit {label} s{int(st)} w{w}", "text", chunks(text, w), thinking=True,
                         tools=BASH_TOOLS, stream_tools=st)


def add_quoted_think_end(cases):
    a = Add(cases)
    texts = [
        "plan\na `</think>` could arrive here\ndone\n</think>\n\nanswer",
        'plan\nthe engine returns "</think>\\n\\n2", no call\ndone\n</think>\n\nanswer',
        "plan\nsplit it on '</think>' first\ndone\n</think>\n\nanswer",
        'she said "yes"</think>\n\nanswer',
        "it is `x`</think>\n\nanswer",
        "it is 'x'</think>\n\nanswer",
        'say "</think>',
        "plan</think>answer",
        "plan\nthe marker `\\n</think>\\n\\n` appears once\ndone\n</think>\n\nanswer",
        'plan\nthe marker "\\n</think>\\n\\n" appears once\ndone\n</think>\n\nanswer',
        "the flag `\\n</think>\n\nanswer",
        "the flag `\\n</think>answer",
        "the marker \\n</think>\\n appears\n</think>\n\nanswer",
        ('Test B2b earlier: "plan\\n<tool_call>\\nand then write the name\\n</think>'
         '\\n\\nanswer" -> in Strata, output resumed at the close, so yes, held.\n\n'
         "the real end follows\n</think>\n\nanswer"),
        'he said "yes" then</think>\n\nanswer',
        "Let me check what's there.</think>\n\nanswer",
        'He said "hello</think>\n\nanswer',
        "It's done, isn't it.</think>\n\nanswer",
        "the flag `\n</think>\n\nanswer",
        'The user said "only."</think>2',
        'plan\nand he wrote "</think>" in the log\ndone\n</think>\n\nanswer',
        'plan\nhe said "</think> again" and more\ndone\n</think>\n\nanswer',
        "We need crontab line: `30 2 * * 0 /opt/backup.sh`</think>```\n30 2 * * 0 /opt/backup.sh\n```",
        "Commands:\n```\nadb shell pm uninstall --user 0 x\n```</think>```\nadb shell pm uninstall --user 0 x\n```",
        "That's it.\n```</think>```bash\nadb shell pm list packages -3\n```",
        "plan\nthe marker `</think>` appears once\ndone\n</think>\n\nanswer",
        "plan\n```</think>```\ncode\n```",
    ]
    for text in texts:
        for w in (1, 2, 3, 7, 10 ** 5):
            a.events(f"qte {text[:28]!r} w{w}", "text", chunks(text, w), thinking=True, tools=None,
                     stream_tools=False)


def add_content_fences(cases):
    a = Add(cases)
    HEAD = "ok</think>\n\n"
    call = "<tool_call>\n<function=write>\n<parameter=path>\nfile.txt\n</parameter>\n</function>\n</tool_call>"
    rm = call.replace("file.txt", "rm -rf build")
    quoted = [f"Format:\n```xml\n{rm}\n```\nDone.", f"Format:\n~~~\n{rm}\n~~~\nDone.",
              f"Use `{rm}` like this.", f"Use `x`, then `\n{rm}`", f"```\n{rm}",
              f"Text\n\n```python\nx = 1\n```\n```\n{call}"]
    real = [call, f"Let me do it.\n\n{call}", f"Let me do it. {call}", f"```\ncode\n```\n{call}",
            f"`a` and `b` {call}", f"~~~\nx\n~~~\n\n{call}", call + "\n" + call]
    mention = ["A tag like <tool_call> opens a call.", "plan\n<tool_call> is how the turn ends\nDone.",
               "Doing it.\n<tool_call> ...", "<tool_call>\nnot a call\n"]
    bodies = [(f"quoted {i}", b) for i, b in enumerate(quoted)] + \
             [(f"real {i}", b) for i, b in enumerate(real)] + \
             [(f"mention {i}", b) for i, b in enumerate(mention)] + \
             [("opener at end", "Doing it.\n<tool_call>"),
              ("inherited fence call", "Let me sketch:\n```python\nx = 1\n</think>\nSure, running bash now:\n" + call),
              ("inherited fence closed",
               "looking at the loop\n```python\nif t in self.stop_ids:\n</think>\n    break\n```\n\n"
               "That is how it ends.\n\n" + call),
              ("inherited fence quoted", "looking at it\n```\n" + call + "\n```\n</think>\n\nDone."),
              ("own block replaces", "Let me sketch:\n```python\nx = 1\n</think>\nHere is the snippet:\n```python\n"
                                     "print('hi')\n```\nNow running bash:\n" + call),
              ("own block quoted", "sketch:\n```python\nx = 1\n</think>\nformat example:\n```xml\n" + call + "\n```\nDone."),
              ("cut thinking then call",
               "the check becomes\n```python\nif is_scalar(other):\n   \n\nI have thought about this long enough."
               "</think>No network, so I build it by hand." + call),
              ("answer block then call",
               "so far\n```python\nx = 1\n</think>\n\nThe plan:\n```\nstep one\n```\n\n" + call),
              ("closing fence last line", "the loop\n```python\nbreak\n```</think>\n\n" + call),
              ("closing fence then quoted", "the loop\n```python\nbreak\n```</think>\n\nFor example:\n```\n" + rm + "\n```\n"),
              ("open backticks quoted example", "so far\n```\nx = 1\n</think>\n\nExample:\n~~~text\n" + rm + "\n~~~\nDone."),
              ("open backticks fence example", "so far\n```\nx = 1\n</think>\n\nExample:\n```\n" + rm + "\n```\nDone."),
              ("open backticks blank example", "so far\n```\nx = 1\n</think>\n\nExample:\n\n```\n" + rm + "\n```\nok"),
              ("open tildes then fence", "so far\n~~~\nx = 1\n</think>\n\n```python\n" + rm + "\n```\nok")]
    for label, body in bodies:
        text = HEAD + body
        for st in (True, False):
            for w in (1, 2, 3, 7, None, 10 ** 5):
                a.events(f"fence {label} s{int(st)} w{w if w is not None else 'rnd'}", "text",
                         chunks(text, w), thinking=True, tools=PATH_TOOLS, stream_tools=st)
    a.events("fence without thinking", "text", chunks("```\n" + rm + "\n```", 1), thinking=False,
             tools=PATH_TOOLS, stream_tools=True)


def add_stray_backtick(cases):
    a = Add(cases)
    HEAD = "ok</think>\n\n"
    call = "<tool_call>\n<function=write>\n<parameter=path>\nfile.txt\n</parameter>\n</function>\n</tool_call>"
    indented = call.replace("\n", "\n    ")
    bodies = [
        ("stray same line", "Let me use `write to save it.\n" + call),
        ("stray earlier line", "I have a `typo here and keep talking,\nthen I do it.\n" + call),
        ("two strays", "The `first and the `second, then:\n" + call),
        ("wrapped span closed", "a `span that stays\nopen until here`\n" + call),
        ("span still open", "look at this `\n" + call + "\n"),
        ("indented block", f"The format is:\n\n    {indented}\n\nDone."),
        ("4-fence holds 3", "````\n```\n" + call + "\n````\n\nDone."),
        ("6-backtick fence", "``````\n```\n" + call + "\n``````\n\nDone."),
        ("6-tilde fence", "~~~~~~\n~~~\n" + call + "\n~~~~~~\n\nDone."),
        ("info string no close", "```\n```python\n" + call + "\n```\n\nDone."),
        ("closed fence then call", "```\ncode\n```\n\n" + call),
        ("normal inline spans", "`a` and `b` " + call),
    ]
    for label, body in bodies:
        text = HEAD + body
        for st in (True, False):
            for w in (1, 2, 3, 7, None, 10 ** 5):
                a.events(f"stray {label} s{int(st)} w{w if w is not None else 'rnd'}", "text",
                         chunks(text, w), thinking=True, tools=PATH_TOOLS, stream_tools=st)


def add_probes(cases):
    a = Add(cases)
    table = [("it extracts `", True), ("it extracts `<|im_end|>", False), ("it extracts `x`", False),
             ("a fence:\n```", False), ('he said "', True), ('he said "yes"', False),
             ("it is '", True), ("it is 'x'", False), ("", False), ("plain answer", False),
             ('"one line.\nthe last line."', False), ("'Ready?\nGo!'", False),
             ('"I bought the 55" TV.\nIt fits the wall."', False), ("'Is it\nreally?'", False),
             ("'Roses are red,\nviolets are blue.'", False), ("Run it.`", True),
             ('"* one\n* two"', False), ('"* one\n* two\n"', False),
             ('"Type \\" to quote\nand the end"', False), ('say "a\\"b"', False),
             ('"Use rstrip("\\\\") here\nand the end"', False), ("print(f'", True),
             ('it said "yes".\nthe marker is "', True), ('set stop="', True), ('{"eos_token":"', True),
             ('print(f"', True), ('QUOTE = \'"\'\nprint(f"', False)]
    for thought, want in table:
        for step in (1, 3, 10 ** 5):
            a.probe(f"probe {thought[-24:]!r} w{step}", chunks(thought, step), want)
    for before in (" ", "\t", "(", "[", "{", ":", "=", ","):
        a.probe(f"probe opener before {before!r}", ["QUOTE = '\"'\nx" + before + '"'], True)
    for thinking, text in ((True, 'He said "hi.</think>\n\n"* one\n* two"'),
                           (False, '"* one\n* see the <tool_call> tag"')):
        a.probe(f"probe own quotes {text[-20:]!r}", [text], False)
    for text in ("It's called 'strata'", 'He said "yes"', "the value 'x^2'", "don't rewrite 'x'"):
        a.probe(f"probe apostrophe {text[-16:]!r}", [text], False)
    for text in ("it is '", "He said: '", "print(f'", '\u4ed6\u56de\u7b54\uff1a"'):
        a.probe(f"probe opens {text[-16:]!r}", [text], True)


def add_finish_edges(cases):
    a = Add(cases)
    call = f"{CALL_START}\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n{CALL_END}"
    # a call cut at the token cap: no text, no partial call
    a.events("capped cut inside second call", "text",
             chunks("answer text.\n\n" + call + "\nsecond call:\n" + call[:34], 5), thinking=False,
             tools=BASH_TOOLS, stream_tools=True, capped=True)
    a.events("capped cut inside first call", "text", chunks("answer text.\n\n" + call[:40], 5), thinking=False,
             tools=BASH_TOOLS, stream_tools=True, capped=True)
    # an unterminated call flushes as content
    a.events("finish unterminated call", "text",
             [f"{CALL_START}\n<function=write>\n"] + ["chunk "] * 5, thinking=False, tools=[WRITE],
             stream_tools=False)
    # qwen4: a held call of the thinking whose close arrives later (the holding path)
    a.events("qwen4 holding then close", "id", ["plan\n", CALL_START + "\n<function=f>\n</function>\n"],
             thinking=True, tools=BASH_TOOLS, stream_tools=True)
    a.events("qwen4 holding capped", "id", ["plan\n", CALL_START + "\n<function=f>\n</function>\n"],
             thinking=True, tools=BASH_TOOLS, stream_tools=True, capped=True)
    # qwen4: the orphan closing sequence flushes to nothing
    orphan = "\n</parameter>\n</function>\n" + "\U000F0E07"
    a.events("qwen4 orphan finish", "id", ["Done.\n" + orphan], thinking=False, tools=BASH_TOOLS,
             stream_tools=True)
    # qwen4: no tools offered - a native call opener stays text
    a.events("qwen4 no tools opener", "id",
             [apply_marks("id", "<tool_call>\n<function=f>\n</function>\n</tool_call>")],
             thinking=False, tools=None, stream_tools=True)
    # mistral5: a call cut at the cap is dropped
    a.events("mistral5 capped call", "mistral5",
             chunks("[THINK]plan[/THINK]answer\n[TOOL_CALLS]f[ARGS]{\"a\": 1}", 3), thinking=False,
             tools=[{"name": "f", "parameters": {"type": "object", "properties": {}}}], stream_tools=True,
             capped=True)


def add_json_machinery(cases):
    a = Add(cases)
    # JsonPrefix: safe prefixes, closers and states
    a.json_prefix("jp object", ['{"a": 1, "b": {"c": [1, 2}]'], )
    a.json_prefix("jp string escapes", ['{"s": "a\\"b\\\\c\\nd', 'e"}'])
    a.json_prefix("jp unicode escape", ['{"s": "x\\u00', 'e9"}'])
    a.json_prefix("jp number split", ['{"n": 1', '2.5}'])
    a.json_prefix("jp literal split", ['{"v": tr', 'ue}'])
    a.json_prefix("jp bad state", ['{"a": @'])
    a.json_prefix("jp top scalar", ['12', '3'])
    a.json_prefix("jp empty container", ['[', ']'])
    a.json_prefix("jp dangling key", ['{"a"'])
    a.json_prefix("jp nested empty obj", ['{"o": {}', '}'])
    # JsonCall: streamed arguments, the name from the JSON, cut-off calls
    a.json_call("jc streamed args", ['{"name": "f", ', '"arguments": {"a": ', '1, "b": "x"}'], end_mode="end")
    a.json_call("jc whole one feed", ['{"name": "f", "arguments": {"a": 1}}'], end_mode="end")
    a.json_call("jc name at end", ['{"args": {"a": 1}, ', '"name": "f"}'], given_name="", end_mode="end")
    a.json_call("jc given name", ['{"args": {"a": [1, 2], "s": "\\", x"}'], given_name="f", end_mode="end")
    a.json_call("jc cut whole", ['{"name": "f", "args": {"k": tr', 'ue}}'], end_mode="cut_off")
    a.json_call("jc cut dangling key", ['{"name": "f", "args": {"a": 1, ', '"b"'], end_mode="cut_off")
    a.json_call("jc cut partial literal", ['{"name": "f", "args": {"n": 1.', ''], end_mode="cut_off")
    a.json_call("jc cut no name yet", ['{"args": {"a": 1'], end_mode="cut_off")
    a.json_call("jc no args key", ['{"name": "f"}'], end_mode="end")
    a.json_call("jc no function named", ['{"k": 1}'], end_mode="end")
    a.json_call("jc unicode args", ['{"name": "f", "args": {"s": "caf\\u00e9 \xe9x"}}'], end_mode="end")
    a.json_call("jc args_key custom", ['{"name": "f", "args": {"a": 1}}'], args_key="args", end_mode="end")


def add_order(cases):
    a = Add(cases)
    # test_tool_order.test_call_parsing_maps_names: a reversed tool list still parses its call
    text = ("<tool_call>\n<function=grep>\n<parameter=a>\nfoo\n</parameter>\n</function>\n</tool_call>")
    a.events("order reversed tools", "text", [text], thinking=False, tools=ORDER_TOOLS, stream_tools=False)
