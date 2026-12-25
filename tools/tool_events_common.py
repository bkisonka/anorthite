"""Shared helpers for the tool-events golden corpus sections.

Every `tools/tool_events_cases/*.py` module defines `add(cases)` and appends
case dicts built with the helpers here. The oracle (the python serve package)
runs the case; the C++ port (tests/program/tool_events_test.cpp) replays the
same feeds and must produce the events bit for bit.
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.frontend import OutputParser, ends_in_a_quote, parse_tool_call, hold_back, tool_choice_of, forced_call  # noqa: E402
from serve.tool_calls import _tool_properties  # noqa: E402
from serve.models.qwen4 import MARK as QWEN_MARK  # noqa: E402

# The Detokenizer's marks each by-id flavor feeds on, as the text they replace.
QWEN4_MARKS = {"<think>": QWEN_MARK["<think>"], "</think>": QWEN_MARK["</think>"],
               "<tool_call>": QWEN_MARK["<tool_call>"], "</tool_call>": QWEN_MARK["</tool_call>"]}

FLAVORS = ("text", "id", "gemma4", "deepseek41", "hy4flash", "inkling2", "mistral5", "mistral5_marked", "museglimmer")


def apply_marks(flavor, text):
    """The text as the Detokenizer hands it to a by-id parser: the flavor's control tokens as their marks."""
    if flavor == "id":
        for tag, mark in QWEN4_MARKS.items():
            text = text.replace(tag, mark)
    elif flavor == "museglimmer":
        from serve.models.museglimmer import MARK as G_MARK
        for tag in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"):
            text = text.replace(tag, G_MARK[tag])
    elif flavor == "mistral5_marked":
        text = text.replace("[TOOL_CALLS]", "\U000F2700").replace("[ARGS]", "\U000F2701")
    return text


def make_parser(flavor, thinking, tools, stream_tools, reply_opens_think=False):
    """The oracle parser a flavor's cases run through."""
    if flavor == "text":
        return OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools)
    if flavor == "id":
        from serve.models.qwen4 import Qwen4
        return Qwen4().parser(thinking, tools, stream_tools=stream_tools)
    if flavor == "gemma4":
        from serve.models.gemma4 import Gemma4Parser
        return Gemma4Parser(thinking=thinking, tools=tools, stream_tools=stream_tools,
                            reply_opens_think=reply_opens_think)
    if flavor == "deepseek41":
        from serve.models.deepseek41 import DeepseekParser
        return DeepseekParser(thinking=thinking, tools=tools, stream_tools=stream_tools)
    if flavor == "hy4flash":
        from serve.models.hy4flash import OFFICIAL_SUFFIX, Hy4Flash
        return Hy4Flash().parser(thinking, tools, stream_tools=stream_tools)
    if flavor == "inkling2":
        from serve.models.inkling2 import Inkling2
        return Inkling2().parser(thinking, tools, stream_tools=stream_tools)
    if flavor in ("mistral5", "mistral5_marked"):
        from serve.models.mistral5 import Mistral5Parser
        return Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools,
                              marked=flavor == "mistral5_marked")
    if flavor == "museglimmer":
        from serve.models.museglimmer import MuseGlimmer
        return MuseGlimmer().parser(thinking, tools, stream_tools=stream_tools)
    raise ValueError(f"unknown flavor {flavor!r}")


def events_json(events):
    """Events in fixture form: call ids renamed call_1.. in first-seen order per case."""
    ids, out = {}, []

    def call_json(c):
        if c is None:
            return None
        return {"id": ids.setdefault(c.id, f"call_{len(ids) + 1}"), "name": c.name, "arguments": c.arguments}

    for e in events:
        item = {"kind": e.kind}
        if e.text:
            item["text"] = e.text
        if e.call is not None:
            item["call"] = call_json(e.call)
        out.append(item)
    return out


def chunks(text, width, seed=7):
    """The feed list: one delta of `width` characters, or (width None) random 1-9 pieces like the tests' seed-7 runs."""
    if width is None:
        rnd = random.Random(seed)
        out, i = [], 0
        while i < len(text):
            k = rnd.randint(1, 9)
            out.append(text[i:i + k])
            i += k
        return out
    return [text[i:i + width] for i in range(0, len(text), width)] or [""]


def run_case(flavor, thinking, tools, stream_tools, feeds, capped=False, reply_opens_think=False):
    """The oracle's events for feeds already split (marks must be in the deltas already)."""
    p = make_parser(flavor, thinking, tools, stream_tools, reply_opens_think)
    evs = []
    for f in feeds:
        evs += p.feed(f)
    evs += p.finish(capped=capped) if flavor in ("text", "id", "mistral5", "mistral5_marked") else p.finish()
    return evs


class Add:
    """The case builders one section uses."""

    def __init__(self, cases):
        self.cases = cases
        self._names = set()

    def _unique(self, name):
        n, out = 2, name
        while out in self._names:
            out = f"{name} #{n}"
            n += 1
        self._names.add(out)
        return out

    def events(self, name, flavor, feeds, thinking=True, tools=None, stream_tools=True, capped=False,
               reply_opens_think=False):
        """One replay case: feeds (already marked) -> the oracle's events."""
        feeds = list(feeds)
        evs = run_case(flavor, thinking, tools, stream_tools, feeds, capped, reply_opens_think)
        self.cases.append({"kind": "events", "name": self._unique(name), "flavor": flavor, "thinking": thinking,
                           "tools": tools, "stream_tools": stream_tools, "capped": capped,
                           "reply_opens_think": reply_opens_think, "feeds": feeds, "events": events_json(evs)})

    def matrix(self, name, flavor, text, widths=(1, 2, 3, 7, 10 ** 5), streams=(True, False), **kw):
        """One reply text under every chunk width and stream_tools flag."""
        for w in widths:
            for st in streams:
                feeds = chunks(apply_marks(flavor, text), w)
                self.events(f"{name} w{w} s{int(st)}", flavor, feeds, stream_tools=st, **kw)

    def probe(self, name, feeds, want):
        """An ends_in_a_quote probe: feeds -> the answer's quote state."""
        p = OutputParser(thinking=False)
        for f in feeds:
            p.feed(f)
        self.cases.append({"kind": "probe", "name": self._unique(name), "feeds": list(feeds),
                           "probe": bool(ends_in_a_quote(p))})

    def primitive(self, name, fn, args, expect=None, error=False):
        """A direct primitive call: tool_choice_of / forced_call / hold_back / properties_of / parse_tool_call."""
        self.cases.append({"kind": "primitive", "name": self._unique(name), "fn": fn, "args": args,
                           "expect": expect, "error": bool(error)})

    def json_prefix(self, name, feeds):
        """A JsonPrefix run: the JSON fragments fed one by one; after each feed the safe prefix length, the closer
        and the state are recorded (inkling2's and ergo's shared streaming-JSON machinery)."""
        from serve.output_parser import JsonPrefix
        jp = JsonPrefix()
        expect = []
        for f in feeds:
            jp.feed(f)
            expect.append({"safe": jp.safe, "closer": jp.closer, "state": jp.state})
        self.cases.append({"kind": "json_prefix", "name": self._unique(name), "feeds": list(feeds),
                           "expect": expect})

    def json_call(self, name, feeds, args_key="arguments", given_name="", stream_tools=True, end_mode="end"):
        """A JsonCall run: the object's text fed in pieces, then end() or cut_off(); the events are recorded
        (inkling2's call blocks and ergo's calls run through this)."""
        from serve.output_parser import JsonCall
        jc = JsonCall(given_name, args_key, stream_tools)
        evs = []
        for f in feeds:
            jc.add(f, evs)
        if end_mode == "end":
            jc.end(evs)
        elif end_mode == "cut_off":
            jc.cut_off(evs)
        else:
            raise ValueError(f"unknown end mode {end_mode!r}")
        self.cases.append({"kind": "json_call", "name": self._unique(name), "args_key": args_key,
                           "given_name": given_name, "stream_tools": stream_tools, "end_mode": end_mode,
                           "feeds": list(feeds), "events": events_json(evs)})


FORCED_DIALECT_NAMES = ("base", "qwen35", "qwen4", "gemma4", "deepseek41", "hy4flash", "inkling2", "mistral5", "museglimmer")


def forced_dialect(name):
    """The oracle dialect a forced-call primitive names ('base': the plain chat-template one, no rules of its own).
    The port maps the same names to its reply flavors (tests/program/tool_events_test.cpp)."""
    from serve.models import Dialect
    from serve.models.deepseek41 import DeepSeek41
    from serve.models.gemma4 import Gemma4
    from serve.models.hy4flash import Hy4Flash
    from serve.models.inkling2 import Inkling2
    from serve.models.mistral5 import Mistral5
    from serve.models.museglimmer import MuseGlimmer
    from serve.models.qwen import Qwen
    from serve.models.qwen4 import Qwen4
    return {"base": Dialect(), "qwen35": Qwen(), "qwen4": Qwen4(), "gemma4": Gemma4(), "deepseek41": DeepSeek41(),
            "hy4flash": Hy4Flash(), "inkling2": Inkling2(), "mistral5": Mistral5(),
            "museglimmer": MuseGlimmer()}[name]


class _PieceTokenizer:
    """Every text piece is one "token": the oracle's continuation comes back as the pieces it encodes one by one."""

    def encode(self, text, parse_special=True):
        return [text]


def forced_continuation(args):
    """Service._continuation with a forced call pending, on the oracle itself: [extra, close_n, force, stop]."""
    import contextlib
    import io
    from types import SimpleNamespace
    from serve.service import Service
    from serve.models.museglimmer import GlimmerParser
    name, state, buf, header_prefix, tail, force, ended_thinking = args
    # the one parser whose message_prefix the rule reads; any dialect's `state` and `buf` are plain fields
    parser = GlimmerParser()
    parser.state, parser.buf, parser.header_prefix = state, buf, header_prefix
    stub = SimpleNamespace(dialect=forced_dialect(name), tok=_PieceTokenizer())
    with contextlib.redirect_stdout(io.StringIO()):
        return list(Service._continuation(
            stub, ended_thinking=ended_thinking, wrap=False, resumed=False, quoted=False, force=force, room_left=10 ** 6,
            parser=parser, tail=tail, n=0, thought=0, thinking_n=0, looped=False, asked=False, reopened=False,
            loop_reason="", run_n=0, marker="", answer_lead=None))


def parse_primitive(fn, args):
    """The oracle's answer for a primitive case (the generator records it; the test compares the port's)."""
    if fn == "tool_choice_of":
        return list(tool_choice_of(args[0]))
    if fn == "forced_call":
        opening = forced_dialect(args[2]).forced_opening if len(args) > 2 and args[2] != "base" else None
        return list(forced_call(args[0], args[1], opening))
    if fn == "forced_open_point":
        # service.py, after a token: `parser.state == "content" or (thinks_in_blocks and state0 == "reasoning" and
        # parser.state == "between")`, both behind `not parser.buf and not detok.pending()`
        d = forced_dialect(args[0])
        state0, state, buf, pending = args[1:5]
        return bool(not buf and not pending and
                    (state == "content" or (d.thinks_in_blocks and state0 == "reasoning" and state == "between")))
    if fn == "forced_open_at_end":
        # service.py, on an end token with a forced call pending (its `opens`)
        d = forced_dialect(args[0])
        state, buf, pending = args[1:4]
        return bool(not pending and (
            (d.thinks_in_blocks and not buf and state in ("between", "content"))
            or (d.closes_message_for_call and ((state == "content" and not buf) or state == "header"))))
    if fn == "forced_continuation":
        return forced_continuation(args)
    if fn == "hold_back":
        return hold_back(args[0], tuple(args[1]))
    if fn == "properties_of":
        return _tool_properties(args[0])
    if fn == "parse_tool_call":
        call = parse_tool_call(args[0], args[1])
        return {"name": call.name, "arguments": call.arguments}
    raise ValueError(f"unknown primitive {fn!r}")


def primitive_error(fn, args):
    """The oracle's refusal of a primitive it raises for: the text of its ValueError ("" when it raises none)."""
    try:
        parse_primitive(fn, args)
    except ValueError as e:
        return str(e)
    return ""
