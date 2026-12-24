"""Mistral 5 corpus: the dialect's output parser (Mistral5Parser) in both flavors - the plain text markers and the
Detokenizer's marks (the parser built with marked=True; the feeds carry U+000F2700/U+000F2701 where the model wrote
[TOOL_CALLS]/[ARGS], and tool_events_common.apply_marks puts each mark whole in one delta). The markers of thinking,
[THINK]/[/THINK], stay literal text in both flavors. Lifted from serve/tests: test_mistral5_dialect (ParserTests),
test_mistral5_calls (the reply shapes at parser level) and test_mistral5_literal_markers (the markers quoted inside
a call's arguments). The service, HTTP, template-render and vision parts of those suites are not parser cases."""
import json

from tool_events_common import Add, apply_marks, chunks

CALL, ARGS = "[TOOL_CALLS]", "[ARGS]"
THINK, THINK_END = "[THINK]", "[/THINK]"
FLAVORS = ("mistral5", "mistral5_marked")
PREFIX = {"mistral5": "m5 ", "mistral5_marked": "m5m "}
WIDTHS = (1, 3, 7, None)      # per character, across the markers, and random 1-9 pieces like the tests' seed-7 runs
WHOLE = 10 ** 5               # the whole reply as one delta

# --- the replies, verbatim from the tests -------------------------------------------------
SPLIT = '[THINK]let me think[/THINK]\n\nHello there[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]f[ARGS]{}'
ANSWER = "[THINK]Easy.[/THINK]It is 4."
ONE = '[THINK]The user wants the weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
TWO = ONE + '[TOOL_CALLS]time[ARGS]{}'
LOOK = '[THINK]ok[/THINK]Looking.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
HEAD, WEATHER = "[THINK]t[/THINK]Looking.", '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
QUOTING = 'CALL = "[TOOL_CALLS]"; ARGS = "[ARGS]"; a path "C:\\\\x" and a \\" quote then [TOOL_CALLS]'
SERVED = THINK + "Think." + THINK_END + CALL + "get_weather" + ARGS + json.dumps({"city": QUOTING})
SPLIT_LITERAL = CALL + "f" + ARGS + '{"a": "x[TOOL_C'      # fed as two deltas, the literal marker cut in half
UNFINISHED = CALL + "f" + ARGS + '{"a": "unfinished [TOOL_CALLS]'
OUTSIDE = CALL + "f" + ARGS + '{"a": 1' + CALL + "g" + ARGS + "{}"
SWALLOW = CALL + "get_weather" + ARGS + '{"wait":"300}' + CALL + "get_weather" + ARGS
BAD_HEADER = CALL + "get_weather" + ARGS + '{"city":"x' + CALL + "time" + ARGS + '{}"' + CALL + "time" + ARGS + "{}"
FINITE = '{"value":-1.25e2,"city":"NaN"}'                  # a finite exponent and a quoted NaN stay a call
BAD_RAW = (  # the arguments that do not parse, from test_mistral5_calls
    ('{"wait": "20}', "unclosed value"),
    ('{"}', "bare braces"),
    ('{" }', "spaced braces"),
    ('["Paris"]', "array"),
    ('', "empty"),
    ('{"x":NaN,"x":0}', "nan duplicate key"),
    ('{"x":Infinity}', "infinity"),
    ('{"x":-Infinity}', "negative infinity"),
    ('{"x":[1e999]}', "overflow in array"),
)


def raw_call(name, args_text):
    """One call written the model's way: [TOOL_CALLS]name[ARGS] then the arguments as they came."""
    return CALL + name + ARGS + args_text


def call_text(name, **params):
    """One call whose arguments are one JSON object, as the literal-markers test builds them."""
    return raw_call(name, json.dumps(params))


def feeds_of(flavor, text, width):
    """The feed list for one reply: the marks applied first (the Detokenizer hands each mark whole), then the split."""
    return chunks(apply_marks(flavor, text), width)


def wl(width):
    """A width as it reads in a case name."""
    return "rnd" if width is None else ("whole" if width == WHOLE else str(width))


def add(cases):
    add_splits(cases)
    add_leading_newlines(cases)
    add_cap_cuts(cases)
    add_stop_edges(cases)
    add_bad_arguments(cases)
    add_quoted_markers(cases)
    add_marks_vs_text(cases)


def add_splits(cases):
    """Reasoning the model opens itself, the answer, and one or two calls, cut at every width and in both stream
    modes (ParserTests.test_reasoning_content_and_calls_split_at_any_cut, the calls test's reply shapes)."""
    a = Add(cases)
    for flavor in FLAVORS:
        for label, text, widths in (
            ("split", SPLIT, WIDTHS),
            ("one call", ONE, WIDTHS),
            ("two calls", TWO, WIDTHS),
            ("answer", ANSWER, (1, None)),
            ("answer then call", LOOK, (1, 7, None)),
        ):
            for w in widths:
                for st in (True, False):
                    a.events(f"{PREFIX[flavor]}{label} w{wl(w)} s{int(st)}", flavor, feeds_of(flavor, text, w),
                             stream_tools=st)


def add_leading_newlines(cases):
    """The newlines before the answer are the format: the parser's first content event drops them, before text and
    before a call alike."""
    a = Add(cases)
    for flavor in FLAVORS:
        for label, text in (
            ("lead after think", THINK + "t" + THINK_END + "\n\nIt is 4."),
            ("lead plain", "\n\nplain answer, no thinking first."),
            ("lead before call", "\n\n" + CALL + "f" + ARGS + "{}"),
        ):
            for w in (1, None):
                a.events(f"{PREFIX[flavor]}{label} w{wl(w)}", flavor, feeds_of(flavor, text, w))


def add_cap_cuts(cases):
    """A call the token cap cuts is dropped - no text, no partial call, and cut before its name not even announced;
    a call whole at the cap and the calls before a cut one are kept (ParserTests
    .test_a_call_the_token_cap_cuts_is_dropped_not_text, the calls test's cap runs)."""
    a = Add(cases)
    for flavor in FLAVORS:
        for end in (len(CALL), WEATHER.index("ather"), WEATHER.index("{"), WEATHER.index("Paris") + 2, len(WEATHER) - 1):
            for w in (1, 7):
                for st in (True, False):
                    a.events(f"{PREFIX[flavor]}cap cut {end} w{w} s{int(st)}", flavor,
                             feeds_of(flavor, HEAD + WEATHER[:end], w), stream_tools=st, capped=True)
        for st in (True, False):
            a.events(f"{PREFIX[flavor]}cap whole call s{int(st)}", flavor, feeds_of(flavor, HEAD + WEATHER, WHOLE),
                     stream_tools=st, capped=True)
        for w in (None, 3):
            a.events(f"{PREFIX[flavor]}cap second call cut w{wl(w)}", flavor,
                     feeds_of(flavor, HEAD + WEATHER + CALL + "f" + ARGS + '{"a": ', w), capped=True)
        for w in (WHOLE, 3):
            a.events(f"{PREFIX[flavor]}cap before the name w{wl(w)}", flavor,
                     feeds_of(flavor, HEAD + CALL + "get_weat", w), capped=True)


def add_stop_edges(cases):
    """End of generation at a stop, no cap: arguments that do not parse stay the text as written, an announced call
    without [ARGS] is the content with the call prefix, and a marker cut in half is held back and flushed as it
    stands (ParserTests, the calls test's malformed runs)."""
    a = Add(cases)
    for flavor in FLAVORS:
        for label, text, widths, streams in (
            ("stop partial args", HEAD + WEATHER[:-3], (1, None), (True, False)),
            ("no args after header", CALL + "get_weather", (WHOLE, 1, 3), (True,)),
            ("no args after think", THINK + "x" + THINK_END + CALL, (WHOLE, 1), (True,)),
            ("partial args marker", CALL + "f" + ARGS[:-1], (WHOLE, 3), (True,)),
            ("partial call marker", CALL + "f" + CALL[:4], (1,), (True,)),
        ):
            for w in widths:
                for st in streams:
                    a.events(f"{PREFIX[flavor]}{label} w{wl(w)} s{int(st)}", flavor, feeds_of(flavor, text, w),
                             stream_tools=st)


def add_bad_arguments(cases):
    """Arguments that do not parse - a missing quote, junk, a non-finite number even inside an array or shadowed by
    a duplicate key - fall back to the text as written, in a stream and out of one; a finite exponent and a quoted
    NaN stay a call, and a valid call after invalid arguments still streams (test_mistral5_calls)."""
    a = Add(cases)
    for flavor in FLAVORS:
        for raw, label in BAD_RAW:
            for w in (WHOLE, 1):
                a.events(f"{PREFIX[flavor]}bad args {label} w{wl(w)}", flavor,
                         feeds_of(flavor, raw_call("get_weather", raw), w))
        for raw, label in (BAD_RAW[5], BAD_RAW[6], BAD_RAW[4]):
            a.events(f"{PREFIX[flavor]}bad args {label} buffered", flavor,
                     feeds_of(flavor, raw_call("get_weather", raw), WHOLE), stream_tools=False)
        for w in (WHOLE, 1, 3):
            a.events(f"{PREFIX[flavor]}finite exponent w{wl(w)}", flavor,
                     feeds_of(flavor, raw_call("get_weather", FINITE), w))
        for st in (True, False):
            a.events(f"{PREFIX[flavor]}valid call after invalid wwhole s{int(st)}", flavor,
                     feeds_of(flavor, raw_call("get_weather", '{"city":') + CALL + "time" + ARGS + "{}", WHOLE),
                     stream_tools=st)
        a.events(f"{PREFIX[flavor]}valid call after invalid w3", flavor,
                 feeds_of(flavor, raw_call("get_weather", '{"city":') + CALL + "time" + ARGS + "{}", 3))
        a.events(f"{PREFIX[flavor]}valid call after invalid w1", flavor,
                 feeds_of(flavor, raw_call("get_weather", '{"city":') + CALL + "time" + ARGS + "{}", 1))


def add_quoted_markers(cases):
    """A call's arguments may quote the markers: inside a JSON string they are the arguments' own text, an escaped
    quote does not end the string, a header swallowed by an unclosed string is left as text (the _EMBEDDED_CALL
    guard), and a marker outside a string still separates calls (test_mistral5_literal_markers)."""
    a = Add(cases)
    for flavor in FLAVORS:
        for label, text, widths in (
            ("quoting args", call_text("send_message", body=QUOTING, to="x"), (1, 3, 7, WHOLE)),
            ("escaped quote", call_text("f", a='say "[TOOL_CALLS]g[ARGS]{}" now'), (1, 4, WHOLE)),
            ("second call after", call_text("send_message", body=QUOTING) + CALL + "g" + ARGS + json.dumps({"k": 1}),
             (1, 6, WHOLE)),
            ("cut in string", UNFINISHED, (5, WHOLE)),
            ("outside separates", OUTSIDE, (3, WHOLE)),
            ("prose then call", "hello " + call_text("f", a="b"), (2, WHOLE)),
            ("swallowed header tight", SWALLOW + '{"}', (WHOLE, 5)),
            ("swallowed header spaced", SWALLOW + '{" }', (WHOLE, 5)),
            ("bad header then call", BAD_HEADER, (WHOLE, 3)),
            ("served quoting", SERVED, (1, WHOLE)),
        ):
            for w in widths:
                a.events(f"{PREFIX[flavor]}{label} w{wl(w)}", flavor, feeds_of(flavor, text, w))
        a.events(f"{PREFIX[flavor]}second call after wwhole s0", flavor,
                 feeds_of(flavor, call_text("send_message", body=QUOTING) + CALL + "g" + ARGS + json.dumps({"k": 1}),
                          WHOLE), stream_tools=False)
        # the literal marker cut in half across two deltas stays inside the string: the same call as whole
        a.events(f"{PREFIX[flavor]}marker split in string", flavor,
                 [apply_marks(flavor, SPLIT_LITERAL), 'ALLS]y"}'])


def add_marks_vs_text(cases):
    """In the marked flavor only the marks start a call: the same bytes arriving as ordinary text stay content, and
    a literal tail after a marked header stays inside the string - the call still runs, without the guard
    (test_mistral5_literal_markers's ordinary-token run against the marked parser)."""
    a = Add(cases)
    prose = 'The model writes [TOOL_CALLS]name[ARGS]{"a": 1} to call a tool; this sentence is the format only.'
    quoted = THINK + "t" + THINK_END + "Example: " + CALL + "f" + ARGS + '{"a": 1} and that is the whole format.'
    for w in (WHOLE, 1, 3):
        a.events(f"m5m literal header in prose w{wl(w)}", "mistral5_marked", chunks(prose, w))
    for w in (WHOLE, 3):
        a.events(f"m5m literal call in answer w{wl(w)}", "mistral5_marked", chunks(quoted, w))
    a.events("m5m literal tail in string", "mistral5_marked",
             [apply_marks("mistral5_marked", CALL + "get_weather" + ARGS + '{"wait":"300}'),
              CALL + "get_weather" + ARGS + '{"}'])
    for text, label in (("planning [TOOL_C", "literal partial at end"), ("planning " + CALL, "literal header at end")):
        a.events(f"m5m {label} w1", "mistral5_marked", chunks(text, 1))
