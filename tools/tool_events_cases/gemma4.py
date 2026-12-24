"""Gemma4 corpus: the dialect's output parser (Gemma4Parser) over the reply's thinking, answer and calls, whole and
streamed in pieces. Lifted from serve/tests/test_gemma4_dialect.py: the parser-level cases of Parse and Tokens
(the forced opening). The template, controls, service run and vision material stays in the serve suite - they drive
a full Service, not the parser. The flavor's markers are literal text: no marks are applied to the feeds."""
from tool_events_common import Add, chunks
from serve.models.gemma4 import CALL, CALL_END, CHANNEL, CLOSE, Gemma4, HEAD, QUOTE, RESPONSE

TOOLS = [{"name": "get_weather", "description": "Get weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City"},
                                                          "n": {"type": "integer"}}, "required": ["city"]}},
         {"name": "f", "description": "A function"}]

WIDTHS = (10 ** 5, 1, 3, 8)    # 10**5: the whole reply as one feed (the tests' chunk None)


def call(name, body):
    """A call as the model writes it (test_gemma4_dialect.call)."""
    return CALL + "call:" + name + "{" + body + "}" + CALL_END


def q(s):
    """A string value wrapped as the model wraps it."""
    return QUOTE + s + QUOTE


def gcase(a, name, text, widths=WIDTHS, rnd=False, **kw):
    """One reply under the bounded widths (`whole`, 1, 3, 8); rnd adds the tests' random split (chunks' seed-7 run).
    The defaults mirror the serve test's parse(): thinking off, both tools offered."""
    kw.setdefault("thinking", False)
    kw.setdefault("tools", TOOLS)
    for w in widths:
        a.events(f"g4 {name} {'whole' if w >= 10 ** 5 else f'w{w}'}", "gemma4", chunks(text, w), **kw)
    if rnd:
        a.events(f"g4 {name} rnd", "gemma4", chunks(text, None), **kw)


def add(cases):
    a = Add(cases)
    add_thinking(a)
    add_not_marker(a)
    add_empty_thought(a)
    add_unoffered(a)
    add_calls(a)
    add_values(a)
    add_stream_flags(a)
    add_cut_off(a)
    add_nonsense(a)
    add_strings(a)
    add_long(a)
    add_forced(a)


def add_thinking(a):
    gcase(a, "plain answer", "Four.")
    gcase(a, "think then answer", HEAD + "Let me see.\nTwo and two." + CLOSE + "Four.", thinking=True)
    # the serve test's parse() helper leaves reply_opens_think off: thinking starts at once, no HEAD in the reply
    gcase(a, "think prompt opened", "Got it." + CLOSE + "Sunny.", thinking=True)
    # reply_opens_think on: the parser waits for the thought opening (the grammar path of parser_for_prompt);
    # text that is not one falls to content, a real one opens the reasoning
    gcase(a, "think rot no opening", "Got it." + CLOSE + "Sunny.", thinking=True, reply_opens_think=True)
    gcase(a, "think rot real opening", HEAD + "hm" + CLOSE + "Four.", thinking=True, reply_opens_think=True)
    gcase(a, "think empty channel th1", HEAD + CLOSE + "Four.", thinking=True)
    gcase(a, "think empty channel th0", HEAD + CLOSE + "Four.", thinking=False)
    gcase(a, "think unasked", HEAD + "hm" + CLOSE + "Four.")
    gcase(a, "think cut off", HEAD + "still thinking <chan", thinking=True, widths=(10 ** 5, 3, 8))


def add_not_marker(a):
    gcase(a, "markup html", "a <b> and <|chan")
    gcase(a, "markup channel word", CHANNEL + "other\nx")
    gcase(a, "markup compare", "1 < 2 " + CHANNEL + "tho")
    gcase(a, "markup call opener no tools", "why " + CALL + "x", tools=None)


def add_empty_thought(a):
    """test_an_empty_thought_without_a_newline: the channel header missing its newline, every option."""
    header = HEAD.rstrip("\n")
    weather = call("get_weather", "city:" + q("Paris"))
    for label, kw in (("th0", {"thinking": False}), ("th1", {"thinking": True}),
                      ("th1 rot", {"thinking": True, "reply_opens_think": True})):
        gcase(a, f"thought no nl open {label}", header + weather, **kw)
        gcase(a, f"thought no nl open close {label}", header + CLOSE + weather, **kw)
        gcase(a, f"thought no nl call end {label}", header + CALL_END, **kw)
    gcase(a, "thought no nl after text", "On it." + header + weather, thinking=False)


def add_unoffered(a):
    """test_an_empty_thought_keeps_unoffered_calls_as_text."""
    header = HEAD.rstrip("\n")
    gcase(a, "unoffered call opener", header + CALL + "x", tools=None)
    gcase(a, "unoffered stray key", header + "s\nx")
    gcase(a, "unoffered space close", header + " " + CLOSE)
    gcase(a, "unoffered partial tag", header + "<|too")


def add_calls(a):
    gcase(a, "one call", HEAD + "Search." + CLOSE + call("get_weather", "city:" + q("Paris") + ",n:3"),
          thinking=True, rnd=True)
    gcase(a, "text then call", "On it." + call("get_weather", "city:" + q("Rome")), rnd=True)
    gcase(a, "several calls", "Two lookups." + call("get_weather", "city:" + q("Oslo")) + call("f", "") +
          call("get_weather", "city:" + q("Lima") + ",n:null") + RESPONSE, rnd=True)
    gcase(a, "call no braces", CALL + "call:f" + CALL_END)
    gcase(a, "call missing end", CALL + "call:f{a:1}")
    gcase(a, "call no name", CALL + "call:{a:1}" + CALL_END + "After.")
    gcase(a, "marker not call", CALL + "other stuff")


def add_values(a):
    """test_every_kind_of_value and the object-key and json-quoted regressions of #2791."""
    body = ("s:" + q("a, b} ") + ",i:-12,f:1.5,e:2e3,t:true,u:false,z:null,"
            "l:[1," + q("x") + ",[true,null],{k:2}],o:{p:{q:[]},r:" + q("t") + ",w:{}},e1:[],e2:{},q:"
            + q('"quoted" \\ and \n newline'))
    gcase(a, "every value kind", call("f", body), rnd=True)
    gcase(a, "keys wrapped", call("f", "o:{" + q("a b") + ":1,c:" + q("d") + "}"))
    for label, body in (("plain array", "tool_names:[" + q("m365read__check_new_unread") + "]"),
                        ("spaced array", "tool_names: [" + q("a") + ", " + q("b") + "]"),
                        ("json object", 'o:{"k": ["v1", "v2"]}'),
                        ("json unicode", r'o:{"caf\u00e9": ["r\u00E9sum\u00e9"]}'),
                        ("json surrogates", r'tool_names:["\uD83D\ude00"]')):
        gcase(a, f"json quoted {label}", call("enable_tools", body),
              rnd=label in ("spaced array", "json surrogates"))


def add_stream_flags(a):
    gcase(a, "string streamed", call("f", "a:" + q("one two")), widths=(1,))
    gcase(a, "no stream only call", call("f", "a:1"), stream_tools=False)
    for label, tools in (("none", None), ("empty", [])):
        gcase(a, f"no tools {label}", "Look." + call("get_weather", "city:" + q("Paris")), tools=tools)


def add_cut_off(a):
    """test_a_cut_off_call_is_not_a_call_and_streams_valid_json: every cut, the whole reply and width 3."""
    head = CALL + "call:f{"
    cuts = (("hel", 's:' + QUOTE + "hel"), ("hello comma", 's:' + q("hello") + ","), ("n 42 comma", "n:42,"),
            ("n tr", 's:' + q("a") + ",n:tr"), ("dangling k", 's:' + q("a") + ",k"),
            ("k colon", 's:' + q("a") + ",k:"), ("array cut", "l:[1,2"), ("object cut", "o:{p:[{q:null}"),
            ("n 4", "n:4"), ("empty", ""), ("pipe in string", 's:' + QUOTE + "x<|"))
    for label, cut in cuts:
        gcase(a, f"cut {label}", head + cut, widths=(10 ** 5, 3))


def add_nonsense(a):
    """test_a_call_that_makes_no_sense_is_dropped_and_the_answer_goes_on: every malformed body."""
    for label, body in (("bogus value", "a:1,b:what"), ("semicolon array", "a:[1;2]"), ("space pair", "a:1 b:2"),
                        ("object no comma", "a:{x 1}"), ("junk after value", "a:" + q("x") + " junk"),
                        ("bad hex", r'a:"\u12zz"'), ("short hex", r'a:"\u12"')):
        gcase(a, f"nonsense {label}", "Before." + call("f", body) + "After.",
              rnd=label in ("junk after value", "bad hex"))


def add_strings(a):
    gcase(a, "tags in string", call("f", "a:" + QUOTE + "x" + CALL_END + CALL + "y" + QUOTE), rnd=True)
    gcase(a, "unicode string", call("f", "a:" + q("naïve 日本語 😀")))


def add_long(a):
    """test_long_string_tool_argument_streamed_in_chunks (payload trimmed to 40 repeats) and
    test_truncated_and_aborted_long_string_tool_argument."""
    payload = 'line "one" \\ 中文 😀\n' * 40
    gcase(a, "long string", call("f", "text:" + QUOTE + payload + QUOTE + ",n:7"), widths=(10 ** 5, 5))
    payload = "chunk-" * 400
    for label, tail in (("clean", ""), ("pipe", "<|"), ("quote", '<|"')):
        feeds = [CALL + "call:f{s:" + QUOTE] + chunks(payload, 7) + ([tail] if tail else [])
        a.events(f"g4 truncate {label}", "gemma4", feeds, thinking=False, tools=TOOLS)
    gcase(a, "truncate then malformed", "Pre." + call("f", "s:" + QUOTE + payload + QUOTE + " bad") + "Post.",
          widths=(11,))


def add_forced(a):
    """Tokens.test_a_forced_opening_is_read_as_the_start_of_that_call: both name variants."""
    dialect = Gemma4()
    for label, name, rest in (("named", "f", "a:" + q("x") + "}" + CALL_END), ("no name", None, "f{a:1}" + CALL_END)):
        opening = dialect.forced_opening(name)
        for w in (10 ** 5, 3):
            a.events(f"g4 forced {label} {'whole' if w >= 10 ** 5 else f'w{w}'}", "gemma4",
                     [opening] + chunks(rest, w), thinking=False, tools=TOOLS)
