"""Inkling 2 corpus: the dialect's output parser (Inkling2Parser), that is the _Blocks block parser, the JSON call
blocks read through frontend.JsonCall, and the calls the model writes as XML in its answer text
(_XmlCalls/parse_xml). Lifted from serve/tests/test_inkling2_dialect.py (the Parse class) and
test_inkling2_calls.py (the Native, Xml and JsonText classes, with the parser side of the no-tools cases); the
service, HTTP-route, template-rendering, grammar and token-ban tests are not parser cases and are skipped. The
block markers are the dialect's literal tags, imported from serve.models.inkling2; the flavor feeds no marks.
Width matrix: the whole reply in one feed, then 1, 3 and 7 characters."""
import json

from tool_events_common import Add, chunks
from serve.models.inkling2 import END, END_TURN, HEADER, TEXT, THINK, TOOL_ERROR, TOOL_TEXT, TOOL_JSON

WIDTHS = (None, 1, 3, 7)        # None feeds the whole reply as one delta
ARGS = {"path": "src/app.py", "old_string": 'x = "a"\n    y = 1', "new_string": "x = 'b'\n    y = 2 < 3"}
ARGS_TEXT = json.dumps(ARGS, separators=(",", ":"))
EDIT_TOOLS = [{"name": "edit_file", "description": "Edit a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"},
                                     "new_string": {"type": "string"}, "count": {"type": "integer"}}}}]
NAME_TOOLS = [{"name": n} for n in ("search", "get_weather", "f", "get_time")]


def wfeeds(text, width):
    """The feed list: the whole reply in one delta, or fixed-width deltas."""
    return [text] if width is None else chunks(text, width)


def wn(width):
    """The width as it appears in a case name."""
    return "all" if width is None else str(width)


def envelope(args=ARGS):
    """A headerless native call: the marker, then the name inside its JSON."""
    return TOOL_JSON + '{"name":"edit_file","args":' + json.dumps(args, separators=(",", ":")) + "}"


def invoke(args=ARGS, string=False):
    """The call written as XML: <invoke name=...> with one <parameter name=...> per value."""
    attr = ' string="true"' if string else ""
    return ('<invoke name="edit_file">'
            + "".join(f'<parameter name="{k}"{attr}>{v}</parameter>' for k, v in args.items()) + "</invoke>")


def wrapped(inner):
    """The XML call inside both wrappers."""
    return "<tool_call><function_calls>" + inner + "</function_calls></tool_call>"


def ncall(name, args):
    """A native call block with the name in its header, closed with the block's end."""
    return HEADER + name + TOOL_JSON + '{"name":"' + name + '","args":' \
        + json.dumps(args, separators=(",", ":")) + "}" + END


def add(cases):
    add_blocks(cases)
    add_native_calls(cases)
    add_xml_calls(cases)
    add_json_text_calls(cases)
    add_cut_off_streams(cases)
    add_no_tools_and_streams(cases)


def add_blocks(cases):
    a = Add(cases)
    # test_reasoning_then_text
    reply = HEADER + THINK + "Let me see." + END + HEADER + TEXT + "Four." + END
    for w in WIDTHS:
        for st in (True, False):
            a.events(f"ink2 think then text w{wn(w)} s{int(st)}", "inkling2", wfeeds(reply, w), stream_tools=st)
    # test_calls_after_the_text: two native calls after the text block
    reply = (HEADER + THINK + "Search twice." + END + HEADER + TEXT + "On it." + END
             + ncall("search", {"q": "one"}) + ncall("search", {"q": "two"}))
    for w in WIDTHS:
        for st in (True, False):
            a.events(f"ink2 two calls after text w{wn(w)} s{int(st)}", "inkling2", wfeeds(reply, w),
                     tools=NAME_TOOLS, stream_tools=st)
    # test_every_split_gives_the_same_events: markers split anywhere, angle brackets in the block text
    reply = (HEADER + THINK + "a<b" + END + HEADER + TEXT + "x <|end y" + END + HEADER + "get_weather" + TOOL_JSON +
             '{"name":"get_weather","args":{"city":"Paris","n":[1,2]}}' + END)
    for w in WIDTHS:
        for st in (True, False):
            a.events(f"ink2 split markers in text w{wn(w)} s{int(st)}", "inkling2", wfeeds(reply, w),
                     tools=NAME_TOOLS, stream_tools=st)
    # test_text_outside_a_block_is_content
    for w in (None, 1):
        a.events(f"ink2 text outside blocks w{wn(w)}", "inkling2", wfeeds("plain words", w))
    # the end-of-turn marker after the last block is text as written
    reply = HEADER + TEXT + "done" + END + END_TURN
    for w in (None, 3, 7):
        a.events(f"ink2 end turn marker w{wn(w)}", "inkling2", wfeeds(reply, w))
    # the tool error and tool text blocks read as content
    for tag, label in ((TOOL_ERROR, "tool error"), (TOOL_TEXT, "tool text")):
        reply = HEADER + tag + "raw block" + END + HEADER + TEXT + "ok" + END
        a.events(f"ink2 {label} block", "inkling2", [reply])
    # thinking=False: the same replies, the flag does not change the block parse
    for label, reply, tools in (("text", HEADER + THINK + "Let me see." + END + HEADER + TEXT + "Four." + END, None),
                                ("calls", HEADER + THINK + "Search twice." + END + ncall("search", {"q": "one"}),
                                 NAME_TOOLS)):
        for w in (None, 3):
            a.events(f"ink2 think off {label} w{wn(w)}", "inkling2", wfeeds(reply, w), thinking=False, tools=tools)
    # finish flushes: a header alone is nothing, an unclosed name is text, held marker prefixes flush as text
    a.events("ink2 finish header only", "inkling2", [HEADER])
    a.events("ink2 finish header partial think", "inkling2", [HEADER + "<|content_thin"])
    a.events("ink2 finish name not closed", "inkling2", [HEADER + "search"], tools=NAME_TOOLS)
    a.events("ink2 finish name blank", "inkling2", [HEADER + "  "], tools=NAME_TOOLS)
    a.events("ink2 finish held end prefix", "inkling2", ["Hi <|end_me"])
    a.events("ink2 finish held end short", "inkling2", ["Hi <|end"])
    a.events("ink2 finish held split prefix", "inkling2", ["Hi ", "<|end_m"])
    a.events("ink2 finish held text end prefix", "inkling2", [HEADER + TEXT + "answer <|end_messa"])
    a.events("ink2 finish held reasoning end prefix", "inkling2", [HEADER + THINK + "think <|end_me"])


def add_native_calls(cases):
    a = Add(cases)
    env = envelope()
    # test_a_header_with_no_name and its no-end variant: the name only in the JSON
    for label, reply in (("closed", HEADER + env + END), ("open", HEADER + env)):
        for w in WIDTHS:
            for st in (True, False):
                a.events(f"ink2 headerless {label} w{wn(w)} s{int(st)}", "inkling2", wfeeds(reply, w),
                         tools=EDIT_TOOLS, stream_tools=st)
    # test_a_bare_marker: the call marker with no header at all
    for label, reply in (("closed", env + END), ("open", env)):
        for w in (None, 3):
            for st in (True, False):
                a.events(f"ink2 bare marker {label} w{wn(w)} s{int(st)}", "inkling2", wfeeds(reply, w),
                         tools=EDIT_TOOLS, stream_tools=st)
    # test_after_text_and_a_stray_end
    for label, reply in (("after text", HEADER + TEXT + "On it." + END + HEADER + env + END),
                         ("stray end first", END + HEADER + env + END),
                         ("prose then marker", "Sure." + env + END)):
        for w in (None, 1, 7):
            a.events(f"ink2 call after {label} w{wn(w)}", "inkling2", wfeeds(reply, w), tools=EDIT_TOOLS)
    a.events("ink2 call after text s0", "inkling2", chunks(HEADER + TEXT + "On it." + END + HEADER + env + END, 3),
             tools=EDIT_TOOLS, stream_tools=False)
    # test_a_block_left_open: the next block opens without closing the previous one
    named = ncall("edit_file", {"path": "a"})
    for opened, kind in ((TEXT + "On it.", "text"), (THINK + "Edit it.", "think")):
        for label, body in (("named", named), ("headerless", HEADER + env + END)):
            for w in (None, 3):
                a.events(f"ink2 {kind} left open {label} w{wn(w)}", "inkling2", wfeeds(HEADER + opened + body, w),
                         tools=EDIT_TOOLS)
    # test_the_closing_brace_and_the_whitespace_after_it_stay_out_of_the_arguments
    head = HEADER + "edit_file" + TOOL_JSON + '{"name":"edit_file","args":{"path":"a"}}'
    for label, feeds in (("closed", [head, "\n ", END]), ("open", [head, "\n ", ""])):
        for st in (True, False):
            a.events(f"ink2 brace then whitespace {label} s{int(st)}", "inkling2", feeds, tools=EDIT_TOOLS,
                     stream_tools=st)
    # test_a_marker_that_names_nothing_is_text
    for label, body in (("no name", '{"args":{"q":"one"}}'), ("cut json", '{"nam'), ("not json", "not json")):
        for tail, tlabel in ((END, "closed"), ("", "open")):
            for w in (None, 3):
                for st in (True, False):
                    a.events(f"ink2 nameless marker {label} {tlabel} w{wn(w)} s{int(st)}", "inkling2",
                             wfeeds(TOOL_JSON + body + tail, w), tools=EDIT_TOOLS, stream_tools=st)
    # test_a_call_cut_off_inside_its_arguments_is_not_a_call
    for label, reply in (("named", HEADER + "edit_file" + TOOL_JSON + '{"name":"edit_file","args":{"path":"a'),
                         ("headerless", env[:-9])):
        for st in (True, False):
            a.events(f"ink2 native cut off {label} s{int(st)}", "inkling2", [reply], tools=EDIT_TOOLS,
                     stream_tools=st)
    # test_name_state_handles_end_and_header_before_later_tool_json
    call_block = HEADER + "edit_file" + env + END
    for label, reply in (("after end", HEADER + "Plain text." + END + call_block),
                         ("no end", HEADER + "Plain text." + call_block)):
        for w in (None, 3):
            a.events(f"ink2 name state {label} w{wn(w)}", "inkling2", wfeeds(reply, w), tools=EDIT_TOOLS)


def add_xml_calls(cases):
    a = Add(cases)
    forms = (("bare", invoke()), ("string true", invoke(string=True)), ("wrapped", wrapped(invoke())),
             ("wrapped string", wrapped(invoke(string=True))),
             ("wrapped spaced", "<tool_call>\n<function_calls>\n" + invoke() + "\n</function_calls>\n</tool_call>"),
             ("function calls only", "<function_calls>" + invoke() + "</function_calls>"))
    # test_every_form_is_a_call_whole_and_streamed: inside the answer block, and bare with no block
    for label, body in forms:
        for rlabel, reply in (("in block", HEADER + TEXT + body + END), ("bare", body)):
            for w in WIDTHS:
                a.events(f"ink2 xml {label} {rlabel} w{wn(w)} s1", "inkling2", wfeeds(reply, w), tools=EDIT_TOOLS)
            a.events(f"ink2 xml {label} {rlabel} w1 s0", "inkling2", wfeeds(reply, 1), tools=EDIT_TOOLS,
                     stream_tools=False)
    # the bare form's other reply shapes: right after a header, in a block never closed
    bare = invoke()
    for rlabel, reply in (("after header", HEADER + bare + END), ("block unclosed", HEADER + TEXT + bare)):
        for w in WIDTHS:
            a.events(f"ink2 xml bare {rlabel} w{wn(w)}", "inkling2", wfeeds(reply, w), tools=EDIT_TOOLS)
    # test_text_around_the_call_stays
    body = wrapped(invoke())
    for label, text in (("lead", "I'll edit it.\n\n" + body), ("mid", "I'll edit it. " + body + "\n\nDone."),
                        ("trail", body + "\nDone.")):
        for w in (None, 1, 7):
            a.events(f"ink2 xml text around {label} w{wn(w)}", "inkling2", wfeeds(HEADER + TEXT + text + END, w),
                     tools=EDIT_TOOLS)
    # test_parallel_calls
    second = invoke({"path": "b.py", "old_string": "1", "new_string": "2"})
    for label, inner in (("one wrap", wrapped(invoke() + second)), ("bare two", invoke() + second),
                         ("two wraps", wrapped(invoke()) + wrapped(second))):
        for w in (None, 3, 7):
            a.events(f"ink2 xml parallel {label} w{wn(w)}", "inkling2", wfeeds(HEADER + TEXT + inner + END, w),
                     tools=EDIT_TOOLS)
    # test_typed_parameters: typed, undeclared, and string-flagged values together
    body = ('<invoke name="edit_file"><parameter name="path">a.py</parameter><parameter name="count">3</parameter>'
            '<parameter name="note" string="true">7</parameter>'
            '<parameter name="flag" string="false">true</parameter></invoke>')
    for w in WIDTHS:
        a.events(f"ink2 xml typed params w{wn(w)}", "inkling2", wfeeds(body, w), tools=EDIT_TOOLS)
    a.events("ink2 xml typed params w3 s0", "inkling2", chunks(body, 3), tools=EDIT_TOOLS, stream_tools=False)
    # test_a_close_inside_a_value_is_the_value
    args = {"path": "a.xml", "old_string": "<a>1</parameter>\nmore", "new_string": "x</invoke> y"}
    body = HEADER + TEXT + wrapped(invoke(args)) + END
    for w in WIDTHS:
        a.events(f"ink2 xml close in value w{wn(w)}", "inkling2", wfeeds(body, w), tools=EDIT_TOOLS)
    # test_talk_about_the_tags_is_text: mentions, code, unknown tools and half-written calls stay text
    talk = (("mention invoke", 'Use <invoke name="edit_file"> to call it.'),
            ("mention wrappers", 'Wrap calls in <tool_call> and <function_calls> tags.'),
            ("fenced example", "```xml\n" + wrapped(invoke()) + "\n```\nlike that."),
            ("backticked invoke", "Write `" + invoke() + "` for a call."),
            ("tilde fenced invoke", "~~~\n" + invoke() + "\n~~~"),
            ("undeclared tool", invoke().replace("edit_file", "rm_rf")),
            ("unclosed invoke", invoke()[:-len("</invoke>")]),
            ("wrapped cut off", wrapped(invoke())[:30]),
            ("invoke no parameters", '<invoke name="edit_file">no parameters here, just prose'),
            ("open close no call", "<tool_call>not a call</tool_call>"))
    for label, text in talk:
        for w in (None, 3, 7):
            a.events(f"ink2 xml talk {label} w{wn(w)}", "inkling2", wfeeds(HEADER + TEXT + text + END, w),
                     tools=EDIT_TOOLS)
    for label, text in talk[:2]:
        a.events(f"ink2 xml talk {label} w3 s0", "inkling2", chunks(HEADER + TEXT + text + END, 3), tools=EDIT_TOOLS,
                 stream_tools=False)
    # test_without_tools_it_is_text: no tools in the request, the XML call is text in either spelling
    body = HEADER + TEXT + wrapped(invoke()) + END
    for tl, tools in (("none", None), ("empty", [])):
        a.events(f"ink2 xml no tools {tl} w7", "inkling2", chunks(body, 7), tools=tools)
    a.events("ink2 xml no tools none wall", "inkling2", [body], tools=None)
    # test_reasoning_is_never_a_call: the XML notation inside a thinking block stays reasoning
    body = HEADER + THINK + wrapped(invoke()) + END
    for w in (None, 3):
        a.events(f"ink2 xml in thinking w{wn(w)}", "inkling2", wfeeds(body, w), tools=EDIT_TOOLS)
    a.events("ink2 xml in thinking w3 s0", "inkling2", chunks(body, 3), tools=EDIT_TOOLS, stream_tools=False)
    # test_a_call_then_a_native_call_keep_their_order
    body = HEADER + TEXT + wrapped(invoke()) + END + ncall("edit_file", {"path": "z"})
    for w in WIDTHS:
        a.events(f"ink2 xml then native w{wn(w)}", "inkling2", wfeeds(body, w), tools=EDIT_TOOLS)
    a.events("ink2 xml then native w3 s0", "inkling2", chunks(body, 3), tools=EDIT_TOOLS, stream_tools=False)
    # test_prose_xml_openers_do_not_stall_streaming_without_gt: the text flushes while the opener is prose
    for label, opener, follow in (("tool call opener", "<tool_call>", " tags in prose without angle brackets"),
                                  ("function calls opener", "<function_calls>", " in prose without angle brackets"),
                                  ("invoke opener", '<invoke name="edit_file">', " is how you invoke it")):
        text = HEADER + TEXT + "Use " + opener + follow
        a.events(f"ink2 xml prose opener {label}", "inkling2", chunks(text, 1), tools=EDIT_TOOLS)
    # test_zero_arg_xml_call_and_trailing_prose_without_gt
    body = '<invoke name="edit_file"></invoke>'
    for w in WIDTHS:
        a.events(f"ink2 xml zero args w{wn(w)}", "inkling2", wfeeds(HEADER + TEXT + body + END, w), tools=EDIT_TOOLS)
    a.events("ink2 xml zero args then prose", "inkling2", [HEADER + TEXT + body, " Done now."], tools=EDIT_TOOLS)


def add_json_text_calls(cases):
    a = Add(cases)

    def body(key="arguments"):
        return json.dumps({"name": "edit_file", key: ARGS}, separators=(",", ":"))

    # test_a_json_call_is_a_call_whole_and_streamed: bare, wrapped, after prose, both argument keys
    for key in ("arguments", "args"):
        for label, text in (("bare", body(key)), ("wrapped", "<tool_call>\n" + body(key) + "\n</tool_call>"),
                            ("after prose", "On it.\n\n" + body(key))):
            for w in WIDTHS:
                a.events(f"ink2 json text {key} {label} w{wn(w)}", "inkling2", wfeeds(text, w), tools=EDIT_TOOLS)
    for key in ("arguments", "args"):
        for label, text in (("bare", body(key)), ("wrapped", "<tool_call>\n" + body(key) + "\n</tool_call>")):
            a.events(f"ink2 json text {key} {label} wall s0", "inkling2", [text], tools=EDIT_TOOLS,
                     stream_tools=False)
    # test_a_json_call_inside_the_answer_block
    for w in (None, 3):
        a.events(f"ink2 json text in block w{wn(w)}", "inkling2", wfeeds(HEADER + TEXT + body() + END, w),
                 tools=EDIT_TOOLS)
    # test_the_functions_dot_form
    fbody = ("<functions.edit_file>"
             + "".join(f'<parameter name="{k}" string="true">{v}</parameter>' for k, v in ARGS.items())
             + "</functions.edit_file>")
    for w in WIDTHS:
        a.events(f"ink2 functions dot form w{wn(w)}", "inkling2", wfeeds(fbody, w), tools=EDIT_TOOLS)
    a.events("ink2 functions dot form w3 s0", "inkling2", chunks(fbody, 3), tools=EDIT_TOOLS, stream_tools=False)
    # test_an_object_that_is_not_a_call_stays_text
    notcall = (("other tool", body("args").replace('"edit_file"', '"other_tool"')),
               ("arguments only", json.dumps(ARGS, separators=(",", ":"))),
               ("prose json", 'The args are {"path": "a"} so we go.'))
    for label, text in notcall:
        for w in (None, 3, 7):
            a.events(f"ink2 json text stays {label} w{wn(w)}", "inkling2", wfeeds(text, w), tools=EDIT_TOOLS)
    # test_a_json_call_cut_off_is_text
    for w in (None, 3):
        a.events(f"ink2 json text cut off w{wn(w)}", "inkling2",
                 wfeeds('{"name":"edit_file","arguments":{"path":"a', w), tools=EDIT_TOOLS)


def add_cut_off_streams(cases):
    a = Add(cases)
    # test_a_cut_off_call_streams_valid_json: at finish the streamed arguments close into valid JSON; a dangling
    # key, separator, partial literal or escape is dropped, a string cut mid-way keeps its text
    head = HEADER + "f" + TOOL_JSON + '{"name":"f","args":'
    cuts = (("string cut", '{"s": "hel'), ("string whole then separator", '{"s": "hello", '),
            ("number whole then separator", '{"n": 42, '), ("partial true", '{"s": "a", "n": tr'),
            ("dangling key", '{"s": "a", "k'), ("dangling key colon", '{"s": "a", "k":'),
            ("trailing escape", '{"s": "a\\'), ("partial unicode escape", '{"s": "\\u00e'),
            ("list cut", '{"l": [1, 2'), ("nested whole", '{"o": {"p": [{"q": null}'), ("partial number", '{"n": 4'),
            ("space only", ' '), ("empty", ''))
    for label, cut in cuts:
        for w in (None, 1):
            a.events(f"ink2 cut off {label} w{wn(w)}", "inkling2", wfeeds(head + cut, w), tools=NAME_TOOLS)
    for label, cut in cuts[:6]:
        a.events(f"ink2 cut off {label} w3", "inkling2", chunks(head + cut, 3), tools=NAME_TOOLS)
    for idx in (3, 4, 8):       # partial true, dangling key, list cut
        label, cut = cuts[idx]
        a.events(f"ink2 cut off {label} w3 s0", "inkling2", chunks(head + cut, 3), tools=NAME_TOOLS,
                 stream_tools=False)


def add_no_tools_and_streams(cases):
    a = Add(cases)
    # the parser side of the no-tools cases: the native call block as text (the literal_call path), whole and cut
    call = "get_weather" + TOOL_JSON + '{"name":"get_weather","args":{"city":"Paris"}}'
    bare = call[len("get_weather"):]
    for label, reply in (("after thinking", HEADER + THINK + "Look it up." + END + HEADER + call + END),
                         ("after text", HEADER + TEXT + "On it." + END + HEADER + call + END),
                         ("headerless", HEADER + bare + END), ("bare", bare), ("cut off", HEADER + call[:-12])):
        for w in (None, 3):
            a.events(f"ink2 no tools native {label} w{wn(w)}", "inkling2", wfeeds(reply, w), tools=None)
    for label, reply in (("bare", bare), ("cut off", HEADER + call[:-12])):
        a.events(f"ink2 no tools native {label} empty w3", "inkling2", chunks(reply, 3), tools=[])
    # test_disabled_native_call_preserves_its_payload_and_boundaries: markers in a JSON string are data until the
    # literal block closes
    call = "  f  " + TOOL_JSON + '{"name":"f","args":{"example":"' + HEADER + THINK + '"}}'
    for label, tail in (("closed then text", END + HEADER + TEXT + "after" + END), ("open", ""),
                        ("end prefix", END[:3])):
        for w in (None, 1, 3):
            a.events(f"ink2 literal payload {label} w{wn(w)}", "inkling2",
                     wfeeds(HEADER + THINK + "before" + END + HEADER + call + tail, w), tools=[])
    # test_zero_arg_and_spaced_args_streaming_emit_valid_tool_args
    for label, reply in (("zero args", HEADER + "get_time" + TOOL_JSON + '{"name":"get_time"}' + END),
                         ("spaced args", HEADER + "get_weather" + TOOL_JSON +
                          '{"name":"get_weather","args" : {"city":"NYC"}}' + END)):
        for w in (None, 1, 3, 7):
            a.events(f"ink2 args stream {label} w{wn(w)}", "inkling2", wfeeds(reply, w), tools=NAME_TOOLS)
        a.events(f"ink2 args stream {label} wall s0", "inkling2", [reply], tools=NAME_TOOLS, stream_tools=False)
    # test_a_whole_call_streams_its_arguments_alone: nested values, escaped quote, spaces around the JSON
    reply = HEADER + "f" + TOOL_JSON + '{"name":"f","args": {"a": [1, "x\\"y"], "b": {"c": true}} }' + END
    for w in WIDTHS:
        a.events(f"ink2 args whole call w{wn(w)}", "inkling2", wfeeds(reply, w), tools=NAME_TOOLS)
    a.events("ink2 args whole call w3 s0", "inkling2", chunks(reply, 3), tools=NAME_TOOLS, stream_tools=False)
