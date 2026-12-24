"""The DeepSeek-V4.1 corpus: the DeepseekParser fed the DSML markers as literal text (the flavor has no
Detokenizer marks). Lifted from serve/tests/test_deepseek41_dialect.py, the parser-level classes only:
test_plain_answer, test_reasoning_then_answer, test_empty_reasoning, test_empty_close_before_reasoning,
test_whitespace_only_reasoning_is_no_reasoning, test_literal_tag_next_to_punctuation_stays_in_the_answer,
test_spaced_delimiter_resolution, test_empty_close_does_not_publish_a_long_ambiguous_prefix (the 1024 repeats
bounded to 100: the same pending path, a payload under the cap),
test_empty_close_literals_and_normal_streaming, test_empty_close_with_calls, test_single_call_after_reasoning,
test_content_then_call, test_call_with_no_closing_think, test_multiple_calls, test_value_types,
test_string_value_keeps_markup_and_newlines, test_union_string_and_escaped_close_tag_in_json_object,
test_unicode_value, test_no_parameters, test_namespaced_name_is_kept,
test_answer_after_the_call_block_is_text, test_tool_events_stream_in_order,
test_cut_off_call_is_closed_without_a_tool_call, test_unfinished_block_header_is_text,
test_parameter_without_invoke_is_neither_a_call_nor_answer_text,
test_malformed_invoke_does_not_stall_or_drop_tail,
test_prose_calls_tag_and_second_block_preserve_text_and_calls,
test_angle_text_is_not_held_forever, test_stream_tools_false_drops_cut_call_and_keeps_complete_call,
Seam.test_forced_openings_parse_back, and the completion text of test_matches_the_encoders_own_parser.
Not lifted from the tests but on the same recorded paths: "opener alone flushes" (the exact-opener variant
of the unfinished-header finish branch), "cut after invoke head" (the finish branch of the cut-off call, the
test cuts mid-value) and "invoke without name" (the prose-opener recovery branch with the head missing its
attribute)."""
from tool_events_common import Add, chunks
from serve.models.deepseek41 import CALLS_END, INVOKE_END, INVOKE_START, PARAM_END, PARAM_START, THINK_END, \
    CALLS_START

# the markers as the tests spell them; the tags come from serve.models.deepseek41, never retyped
CALLS = CALLS_START + "\n"
RUN_TOOLS = [{"name": "run", "parameters": {"type": "object", "properties": {}}}]
TIME_TOOLS = [{"name": "get_time", "parameters": {"type": "object", "properties": {}}}]
WIDTHS = ((None, "full"), (1, "w1"), (3, "w3"), (7, "w7"))

# test_union_string_and_escaped_close_tag_in_json_object: the object branch, the close tag \u-escaped so the
# decoded argument holds the PARAM_END literal while the raw bytes never do (the escape replaces the "<")
SHUTDOWN = ('{"type":"shutdown_response","request_id":"r1","approve":true,'
            '"reason":"keep \\u003c' + PARAM_END[1:] + ' intact"}')
# test_string_value_keeps_markup_and_newlines: a string value holding the invoke close minus its ">"
MARKUP = 'line1\n  <b>"x"</b> \\ tab\t' + INVOKE_END[:-1] + " text\nend"
# test_parameter_without_invoke_is_neither_a_call_nor_answer_text
ORPHAN = CALLS + f'{PARAM_START} name="code">private{PARAM_END}\n{INVOKE_END}\n'
# test_matches_the_encoders_own_parser: the encoder's own two-call reply, minus the EOS the test cuts
ENCODER_COMPLETION = (
    "hmm" + THINK_END + "Looking.\n\n" + CALLS
    + f'{INVOKE_START} name="f">\n'
    + f'{PARAM_START} name="a" string="true">x\ny' + PARAM_END + "\n"
    + f'{PARAM_START} name="b" string="false">[1, {{"c": null}}]' + PARAM_END + "\n"
    + f'{PARAM_START} name="d" string="false">2.5' + PARAM_END + "\n"
    + INVOKE_END + "\n"
    + f'{INVOKE_START} name="g">\n\n' + INVOKE_END + "\n"
    + CALLS_END
)
# Seam.test_forced_openings_parse_back: the forced openings, parsed back
FORCED_GET_TIME = ("\n\n" + CALLS + f'{INVOKE_START} name="get_time">\n'
                   + f'{PARAM_START} name="city" string="true">X' + PARAM_END + "\n"
                   + INVOKE_END + "\n" + CALLS_END)
FORCED_NAMELESS = f'{CALLS_START}\n{INVOKE_START} name="' + 'f">\n' + INVOKE_END + "\n" + CALLS_END


def invoke(name, **params):
    """One invoke element; a parameter is (value, is_string) or a plain string (string by default)."""
    out = f'{INVOKE_START} name="{name}">\n'
    for k, v in params.items():
        value, is_str = v if isinstance(v, tuple) else (v, True)
        flag = "true" if is_str else "false"
        out += f'{PARAM_START} name="{k}" string="{flag}">{value}{PARAM_END}\n'
    return out + INVOKE_END + "\n"


def replay(a, label, text, **kw):
    """One reply under the whole feed and widths 1, 3, 7: the oracle's raw events are the truth."""
    for w, suffix in WIDTHS:
        feeds = [text] if w is None else chunks(text, w)
        a.events(f"ds41 {label} {suffix}", "deepseek41", feeds, **kw)


def add(cases):
    add_reasoning(cases)
    add_calls(cases)
    add_recovery(cases)
    add_variants(cases)


def add_reasoning(cases):
    """Reasoning, content and the second-close paths (the empty close's pending/_after_empty resolution)."""
    a = Add(cases)
    replay(a, "plain answer", "Hello, world!\nWhat's up?", thinking=False)
    replay(a, "reasoning then answer", "I'm\nthinking" + THINK_END + "Hello, world!")
    replay(a, "empty reasoning", THINK_END + "answer")
    replay(a, "close tail partial", THINK_END + "answer</thi")
    replay(a, "close draft close", THINK_END + "draft" + THINK_END + "answer")
    replay(a, "double close", THINK_END + THINK_END + "answer")
    # test_whitespace_only_reasoning_is_no_reasoning: whitespace before the first close is not reasoning
    replay(a, "newline lead draft", "\n" + THINK_END + "draft" + THINK_END + "answer")
    replay(a, "newline lead answer", "\n" + THINK_END + "answer")
    replay(a, "newline lead double close", "\n" + THINK_END + THINK_END + "answer")
    replay(a, "space lead answer", " " + THINK_END + "answer")
    replay(a, "mixed whitespace lead answer", " \t\n" + THINK_END + "answer")
    replay(a, "reasoned then literal close", "\nthought" + THINK_END + "draft" + THINK_END + "answer")
    # test_literal_tag_next_to_punctuation_stays_in_the_answer, test_empty_close_literals_and_normal_streaming
    replay(a, "quoted close before period", THINK_END + "Use " + THINK_END + ".")
    replay(a, "quoted close before question", THINK_END + "Is it " + THINK_END + "?")
    replay(a, "quoted close in parens", THINK_END + "Call (see " + THINK_END + ")")
    replay(a, "standalone close in sentence", THINK_END + "The tag " + THINK_END + " closes thinking.")
    replay(a, "backticked close", THINK_END + "Use `" + THINK_END + "` here")
    replay(a, "double quoted close", THINK_END + 'Print "' + THINK_END + '"')
    replay(a, "quoted close with period", THINK_END + 'Use "' + THINK_END + '." to close')
    replay(a, "think pair in answer", THINK_END + "Example: <think>x</think>")
    # test_spaced_delimiter_resolution: the characters around the second close decide
    replay(a, "spaced close stays literal", THINK_END + "draft " + THINK_END + " answer")
    replay(a, "space then close boundary", THINK_END + "draft " + THINK_END + "answer")
    replay(a, "close then space boundary", THINK_END + "draft" + THINK_END + " answer")
    replay(a, "newline framed close boundary", THINK_END + "draft\n" + THINK_END + "\nanswer")
    replay(a, "close at end after space", THINK_END + "draft " + THINK_END)
    # test_empty_close_does_not_publish_a_long_ambiguous_prefix (1024 repeats bounded to 100)
    replay(a, "long pending then close", THINK_END + "word " * 100 + "end" + THINK_END + "answer")
    # a literal close in a reply that never opened thinking is plain text
    replay(a, "literal close not thinking", "text" + THINK_END + "answer", thinking=False)


def add_calls(cases):
    """The call block: openers from either channel, several invokes, and the value types."""
    a = Add(cases)
    single = CALLS + invoke("get_time", city="Tokyo") + CALLS_END
    replay(a, "thinking into calls", "Let me check\n\n" + single, thinking=True)
    replay(a, "close then calls", "Let me check" + THINK_END + "\n\n" + single, thinking=True)
    replay(a, "content then calls", "Checking.\n\n" + single, thinking=False)
    replay(a, "two invokes", CALLS + invoke("get_time", city="Paris")
           + invoke("get_weather", city="Paris", days=("3", False)) + CALLS_END, thinking=False)
    replay(a, "value types", CALLS + invoke("f", a=('{"k": [1, 2]}', False), b=("true", False), c="12",
                                            d=("null", False), e=("not json", False)) + CALLS_END,
           thinking=False)
    replay(a, "markup in value", CALLS + invoke("write", body=MARKUP) + CALLS_END, thinking=False)
    replay(a, "escaped close in object", CALLS + invoke("SendMessage", to="alice", message=(SHUTDOWN, False))
           + CALLS_END, thinking=False)
    replay(a, "two string values", CALLS + invoke("SendMessage", to="alice", message="line1\nline2")
           + CALLS_END, thinking=False)
    replay(a, "unicode value", CALLS + invoke("f", s="你好 😀") + CALLS_END, thinking=False)
    replay(a, "no parameters", CALLS + invoke("ping") + CALLS_END, thinking=False)
    replay(a, "namespaced name", CALLS + invoke("ns::f", x="1") + CALLS_END, thinking=False)
    replay(a, "tail after calls", CALLS + invoke("f", x="1") + CALLS_END + "tail", thinking=False)
    replay(a, "encoder two calls", ENCODER_COMPLETION, thinking=True)
    # test_empty_close_with_calls: the empty close settles even when the reply goes straight into calls
    replay(a, "close then think end value", THINK_END + "answer\n\n" + CALLS
           + invoke("f", x=THINK_END) + CALLS_END, thinking=True)
    replay(a, "draft close then think end value", THINK_END + "draft" + THINK_END + "answer\n\n" + CALLS
           + invoke("f", x=THINK_END) + CALLS_END, thinking=True)
    # test_tool_events_stream_in_order: one call id, the args JSON assembled from the raw stream
    replay(a, "streamed order int value", CALLS + invoke("f", s="ab", n=("1", False)) + CALLS_END,
           thinking=False)


def add_recovery(cases):
    """The recovery paths: orphans, malformed invokes, prose openers, and what finish() flushes."""
    a = Add(cases)
    # test_cut_off_call_is_closed_without_a_tool_call: no PARAM_END, no CALLS_END, no "tool_call" event
    replay(a, "cut mid value", CALLS + f'{INVOKE_START} name="f">\n'
           + f'{PARAM_START} name="s" string="true">abc', thinking=False)
    replay(a, "cut after invoke head", CALLS + f'{INVOKE_START} name="f">\n', thinking=False)
    # test_unfinished_block_header_is_text, and the exact opener reaching finish() on the same branch
    replay(a, "unfinished header is text", "hello " + CALLS_START[:10], thinking=False)
    replay(a, "opener alone flushes", "hello " + CALLS_START, thinking=False)
    # test_parameter_without_invoke_is_neither_a_call_nor_answer_text: offered tools swallow it, no tools
    # leave it as content
    replay(a, "orphan parameter", ORPHAN, thinking=False, tools=RUN_TOOLS)
    replay(a, "orphan then calls end", ORPHAN + CALLS_END + "After.", thinking=False, tools=RUN_TOOLS)
    replay(a, "orphan without tools", ORPHAN, thinking=False)
    # test_malformed_invoke_does_not_stall_or_drop_tail
    replay(a, "malformed invoke keeps tail", CALLS + f'{INVOKE_START} name="f">\n'
           + f'{PARAM_START} name="x">1{PARAM_END}\nHello after.', thinking=False)
    replay(a, "calls end inside invoke", CALLS + f'{INVOKE_START} name="f">\n' + CALLS_END + "After calls.",
           thinking=False)
    replay(a, "broken invoke then good", CALLS + f'{INVOKE_START} name="broken">\n'
           + invoke("good", x="1") + CALLS_END, thinking=False)
    replay(a, "invoke without name", CALLS + INVOKE_START + ">\n" + INVOKE_END + "\n" + CALLS_END,
           thinking=False, tools=RUN_TOOLS)
    # test_prose_calls_tag_and_second_block_preserve_text_and_calls
    replay(a, "prose calls opener", "Use " + CALLS_START + " to call tools.\n\n" + CALLS
           + invoke("f", x="1") + CALLS_END, thinking=False)
    replay(a, "unclosed block then done", CALLS + invoke("f", x="1") + "Done.", thinking=False)
    replay(a, "trailing partial opener", CALLS + invoke("f", x="1") + CALLS_END + " see " + CALLS_START
           + "\n" + INVOKE_START[:11], thinking=False)
    replay(a, "angle text not held", "a < b and <｜D not a tag", thinking=False)
    # Seam.test_forced_openings_parse_back
    replay(a, "forced opening parses", FORCED_GET_TIME, thinking=False)
    replay(a, "forced nameless parses", FORCED_NAMELESS, thinking=False)


def add_variants(cases):
    """stream_tools=False and an offered tool list, for the paths where either flag changes the events."""
    a = Add(cases)
    # test_stream_tools_false_drops_cut_call_and_keeps_complete_call
    replay(a, "stream off complete call", CALLS + invoke("f", s="abc") + CALLS_END, thinking=False,
           stream_tools=False)
    replay(a, "stream off cut call", CALLS + f'{INVOKE_START} name="f">\n'
           + f'{PARAM_START} name="s" string="true">abc', thinking=False, stream_tools=False)
    replay(a, "stream off two invokes", CALLS + invoke("a") + invoke("b") + CALLS_END, thinking=False,
           stream_tools=False)
    replay(a, "tools offered single call", CALLS + invoke("get_time", city="Tokyo") + CALLS_END,
           thinking=False, tools=TIME_TOOLS)
    replay(a, "tools offered two calls", CALLS + invoke("get_time")
           + invoke("get_weather", city="Paris", days=("3", False)) + CALLS_END, thinking=False,
           tools=TIME_TOOLS)
