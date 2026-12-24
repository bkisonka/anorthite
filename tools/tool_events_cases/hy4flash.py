"""Hy4-flash corpus: the dialect's OUTPUT parser (Hy4Parser) over the official `:opensource` tags, lifted from
serve/tests/test_hy4flash_dialect.py (the Parse class - parser level only). The markers are the template's
literal text tags (no marks): reasoning and content, the tool_calls block with arg_key/arg_value elements,
schema-driven argument decoding, the malformed shapes and their recovery, and every finish() flush. The
template render, the registry, the config and the service tests are not parser-level and stay in the suite."""
from tool_events_common import Add, chunks

from serve.models.hy4flash import OFFICIAL_SUFFIX, Tags

T = Tags(OFFICIAL_SUFFIX)


def call(name, **args):
    """One call element as the model writes it: `<tool_call>NAME` and its `<arg_key>`/`<arg_value>` pairs."""
    out = T.call + name
    for k, v in args.items():
        out += f"{T.key}{k}{T.key_end}{T.value}{v}{T.value_end}"
    return out + T.call_end


def calls(*items):
    """The whole block: `<tool_calls>...</tool_calls>`."""
    return T.calls + "".join(items) + T.calls_end


def tool(name, **props):
    return {"name": name, "parameters": {"type": "object", "properties": props}}


WEATHER = tool("get_weather", city={"type": "string"}, days={"type": "integer"}, note={"type": "string"},
               opt={"anyOf": [{"type": "string"}, {"type": "null"}]}, units={"enum": ["c", "f"]}, free={})

WIDTHS = (None, 1, 3, 7)            # None: random 1-9 pieces, the tests' seed-7 runs


def _matrix(a, name, text, **kw):
    """One reply text under every chunk width and stream_tools flag."""
    for st in (True, False):
        for w in WIDTHS:
            a.events(f"hy4 {name} s{int(st)} w{w if w is not None else 'rnd'}", "hy4flash", chunks(text, w),
                     stream_tools=st, **kw)


def add(cases):
    add_happy(cases)
    add_recovery(cases)
    add_finish(cases)


def add_happy(cases):
    a = Add(cases)
    # test_reasoning_then_answer, test_no_thinking_starts_in_the_answer
    _matrix(a, "reasoning then answer", f"let me think{T.think_end}The answer.", thinking=True)
    _matrix(a, "no thinking answer", "Just the answer.", thinking=False)
    # test_a_call_after_the_answer
    _matrix(a, "answer then calls",
            f"why{T.think_end}Checking.{calls(call('get_weather', city='Paris', days='2'))}", thinking=True,
            tools=[WEATHER])
    # test_the_thinking_may_run_straight_into_the_calls
    _matrix(a, "thinking into calls", f"hmm{calls(call('f', a='1'))}", thinking=True)
    # test_parallel_calls_keep_their_order_and_ids
    _matrix(a, "parallel calls", calls(call("get_weather", city="A"), call("get_weather", city="B")),
            tools=[WEATHER])
    # test_a_call_with_no_arguments
    _matrix(a, "call no args", calls(call("ping")))
    # test_values_follow_the_declared_schema: a string value streams as text, other kinds decode whole
    _matrix(a, "schema values",
            calls(call("get_weather", city="42", days="7", note='say "hi"\nnow', opt="null", units="c",
                       free='[1, "a"]')), tools=[WEATHER])
    # test_without_a_schema_a_value_is_json_when_it_parses (no tools: every value decodes without a schema)
    _matrix(a, "values without schema", calls(call("f", a="3", b="true", c="plain text", d='{"x": 1}')))
    # test_unicode_and_markup_in_values
    _matrix(a, "unicode markup values", calls(call("get_weather", city="Zürich <b>&</b> 你好")),
            tools=[WEATHER])
    # test_text_that_looks_like_a_tag_stays_text (a suffix-less `<tool_calls>` is not the tag)
    _matrix(a, "tag lookalike text", "a < b and <tool_calls> are tags")
    # test_the_answer_after_the_calls
    _matrix(a, "answer after calls", calls(call("ping")) + "done")
    # test_no_split_of_the_stream_changes_what_it_means (the 300-cut loop, bounded to the width matrix)
    big = (f"I think {T.think_end}Let me check."
           f"{calls(call('get_weather', city='Zürich', days='2', note=chr(10) + 'x'), call('ping'))}Done.")
    _matrix(a, "every split same meaning", big, thinking=True, tools=[WEATHER])


def add_recovery(cases):
    a = Add(cases)
    # test_malformed_call_block_recovers_without_stalling_or_dropping_tail
    _matrix(a, "prose after key",
            T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + "oops prose after key",
            tools=[WEATHER])
    _matrix(a, "prose after value",
            T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + T.value + "Oslo" + T.value_end
            + "oops prose", tools=[WEATHER])
    # the block closes before a valid call header: recover to content
    _matrix(a, "close before header",
            T.calls + T.call + "get_weather" + T.calls_end + "After empty calls.", tools=[WEATHER])
    # a key closed by the block's close: recover to content
    _matrix(a, "unclosed key",
            T.calls + T.call + "get_weather" + T.key + "unclosed" + T.calls_end + "After unclosed key.",
            tools=[WEATHER])
    # a call block that is not a block: prose keeps the opener as text, a later real block still parses
    _matrix(a, "opener in prose", f"Use {T.calls} to call tools." + calls(call("ping")))
    # a second opener at the end after an earlier call block: finish hands the held text back as content
    _matrix(a, "trailing opener", calls(call("ping")) + f" see {T.calls}partial")
    # a value holding the value_end tag literal: the value ends at the first tag, the tail recovers to content
    _matrix(a, "value holds value end", calls(call("get_weather", **{"city": "x" + T.value_end + "y"})),
            tools=[WEATHER])
    # a new call opening before the previous ended: skip the broken name
    _matrix(a, "broken name skip",
            T.calls + T.call + "bogus" + T.call + "ping" + T.call_end + T.calls_end)
    # a key with no value: skip it
    _matrix(a, "key with no value",
            T.calls + T.call + "f" + T.key + "a" + T.key_end + T.key + "b" + T.key_end + T.value + "2"
            + T.value_end + T.call_end + T.calls_end)


def add_finish(cases):
    a = Add(cases)
    # test_a_cut_call_is_closed_without_a_tool_call: a value cut off streams what arrived, no tool_call
    _matrix(a, "cut mid value",
            T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + T.value + "Par", tools=[WEATHER])
    # a value finished, the call cut before its close: the streamed arguments close without a tool_call
    _matrix(a, "cut after value",
            T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + T.value + "Oslo" + T.value_end,
            tools=[WEATHER])
    # an unfinished block whose opener was never followed by a call comes back as the content it was
    _matrix(a, "finish opener only", T.calls)
    _matrix(a, "finish name not done", T.calls + T.call + "get_w")
    # an earlier real call, then an unfinished second block: the opener and the name come back as content
    _matrix(a, "finish second block", calls(call("ping")) + T.calls + T.call + "partial")
    # test_a_held_start_that_never_completes_is_text
    _matrix(a, "held start is text", "answer <tool_c")
    # test_a_forced_opening_reads_as_the_model_s_own: the two feeds the service writes for a forced call
    forced = T.calls + T.call + "get_weather"
    rest = f"{T.key}city{T.key_end}{T.value}Oslo{T.value_end}{T.call_end}{T.calls_end}"
    a.events("hy4 forced opening two feeds", "hy4flash", ["", forced, rest], thinking=False, tools=[WEATHER])
    a.events("hy4 forced opening one feed", "hy4flash", [forced + rest], thinking=False, tools=[WEATHER])
