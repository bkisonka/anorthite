"""Muse Glimmer corpus: the GlimmerParser, the parser of the reply's recipient messages. A message opens with
` to=RECIPIENT<|message|>`; recipient self is reasoning, user and commentary content, any other name a tool
call whose body is an <atem:function_calls> block; the message ends at <|eom|> (more messages follow), at
<|eot|>, or at the next header, which may arrive bare (without <|eom|><|start|>assistant, held back by the
incremental lookback, its core capped at 512 characters). The framing tokens reach the parser as the
Detokenizer's marks: mark() substitutes them, and the texts that quote a marker carry their marks inline so
the quoted spelling stays literal text. Lifted from serve/tests/test_museglimmer_dialect.py, the
parser-level cases (Parse, Controls' forced opening, ForcedCall's parser feeds, QuotedMarkers); that file's
template, service, JSON-grammar (the parser's json_answer flag) and registry parts are not parser cases and
are not lifted."""
from tool_events_common import Add, apply_marks, chunks
from serve.models.museglimmer import (CALLS, CALLS_END, EOM, EOT, INVOKE_END, M_EOM, M_EOT, M_MESSAGE, M_START,
                                      MESSAGE, PARAM_END, START, _BARE_HEADER_MAX, MuseGlimmer)

# --- schemas, verbatim from the tests --------------------------------------------------
WEATHER = [{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "n": {"type": "integer"}, "opts": {"type": "object"}}, "required": ["city"]}}]
STRING_ONLY = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}}}}]
MULTI = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "maybe": {"type": ["string", "null"]}, "n": {"type": "integer"}}}}]
TIME_TOOLS = WEATHER + [{"name": "get_time", "description": "t", "parameters": {
    "type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]}}]

WIDTHS = (None, 1, 3, 7)      # None: chunks()' seed-7 random 1-9 pieces; 10 ** 5 (WHOLE): one whole feed
WHOLE = (10 ** 5, 3)


def mark(text):
    """The reply as the Detokenizer hands it over: the framing tokens as the marks the by-id parser reads."""
    return apply_marks("museglimmer", text)


def invoke(name, **params):
    """One Atem invoke: the head naming the tool, each parameter as <atem:parameter>VALUE</atem:parameter>."""
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items())
    return f'<atem:invoke name="{name}">\n{body}{INVOKE_END}\n'


def block(*invokes):
    """The body of a tool message: <atem:function_calls> around the invokes."""
    return CALLS + "\n" + "".join(invokes) + CALLS_END


WEATHER_CALL = block(invoke("get_weather", city="Paris"))
TIME_CALL = block(invoke("get_time", tz="UTC+2"))
PARIS_TAIL = '<atem:parameter name="city">Paris</atem:parameter>\n' + INVOKE_END + "\n" + CALLS_END


def matrix(a, name, text, tools=None, stream_tools=True, thinking=True, widths=WIDTHS):
    """One reply under the bounded width matrix; the framing tokens go to the parser as their marks."""
    body = mark(text)
    for w in widths:
        a.events(f"{name} w{'rnd' if w is None else w}", "museglimmer", chunks(body, w), thinking=thinking,
                 tools=tools, stream_tools=stream_tools)


def matrix_marked(a, name, text, tools=None, stream_tools=True, thinking=True, widths=WIDTHS):
    """One reply that already carries its marks (a quoted marker in it stays literal text) under the widths."""
    for w in widths:
        a.events(f"{name} w{'rnd' if w is None else w}", "museglimmer", chunks(text, w), thinking=thinking,
                 tools=tools, stream_tools=stream_tools)


def whole(a, name, text, tools=None, stream_tools=True, thinking=True):
    """The same reply as one delta (the tests' chunk=None runs)."""
    a.events(f"{name} whole", "museglimmer", [mark(text)], thinking=thinking, tools=tools,
             stream_tools=stream_tools)


def add(cases):
    add_headers(cases)
    add_messages(cases)
    add_calls(cases)
    add_cut_calls(cases)
    add_bare_headers(cases)
    add_bare_negatives(cases)
    add_length_limits(cases)
    add_quoted_markers(cases)
    add_forced(cases)
    add_finish_edges(cases)


def add_headers(cases):
    a = Add(cases)
    # the header's recipient routes the message: self is reasoning, user and commentary content,
    # a tool name a call
    for recipient, body, end in (("self", "Think.", EOM), ("user", "Hi.", EOT),
                                 ("commentary", "Working.", EOT), ("get_weather", WEATHER_CALL, EOT)):
        matrix(a, "muse header " + recipient, " to=" + recipient + MESSAGE + body + end, tools=WEATHER)
        matrix(a, "muse header " + recipient + " constrain",
               " to=" + recipient + " constrain=json" + MESSAGE + body + end, tools=WEATHER)
    matrix(a, "muse header empty recipient", " to=" + MESSAGE + "Hi." + EOT, tools=WEATHER)
    matrix(a, "muse header start assistant user", START + "assistant to=user" + MESSAGE + "Hi." + EOT,
           tools=WEATHER)
    matrix(a, "muse header start assistant tool",
           START + "assistant to=get_weather" + MESSAGE + WEATHER_CALL + EOT, tools=WEATHER)
    # without tools every recipient is content, and a second tool routes by its own name
    matrix(a, "muse no tools recipient body", " to=get_weather" + MESSAGE + "plain body" + EOT, tools=None,
           widths=WHOLE)
    matrix(a, "muse no tools call block", " to=get_weather" + MESSAGE + WEATHER_CALL + EOT, tools=None,
           widths=WHOLE)
    matrix(a, "muse second tool call", " to=get_time" + MESSAGE + TIME_CALL + EOT, tools=TIME_TOOLS,
           widths=WHOLE)


def add_messages(cases):
    a = Add(cases)
    reply = " to=self" + MESSAGE + "Let me see." + EOM + START + "assistant to=user" + MESSAGE + "Four." + EOT
    matrix(a, "muse reasoning then answer", reply)
    whole(a, "muse reasoning then answer", reply)
    a.events("muse reasoning then answer not thinking", "museglimmer", [mark(reply)], thinking=False)
    # a reply with no header at all, and one cut before its turn end, are content (the cut one at finish)
    matrix(a, "muse plain text", "plain words")
    matrix(a, "muse answer cut at finish", " to=user" + MESSAGE + "cut off")
    # eom opens the next message; a turn cut right after an eom still answers both bodies
    matrix(a, "muse eom opens next message",
           " to=user" + MESSAGE + "A" + EOM + START + "assistant to=user" + MESSAGE + "B" + EOM, widths=WHOLE)
    # a commentary update under no grammar goes out with the answer (the json_answer rows need the grammar)
    update = (" to=self" + MESSAGE + "Add them." + EOM + START + "assistant to=commentary" + MESSAGE
              + "Adding." + EOM + START + "assistant to=user" + MESSAGE + '{"n": 5}' + EOT)
    whole(a, "muse commentary update", update)


def add_calls(cases):
    a = Add(cases)
    # a call message: the string value streams as text, non-string values decode through the schema
    typed = (" to=get_weather" + MESSAGE
             + block(invoke("get_weather", city="Paris", n="3", opts='{"a": 1}')) + EOT)
    for stream in (True, False):
        matrix(a, "muse typed values s" + str(int(stream)), typed, tools=WEATHER, stream_tools=stream)
        whole(a, "muse typed values s" + str(int(stream)), typed, tools=WEATHER, stream_tools=stream)
    # the turn end missing: the whole call still arrives (streamed during the feed, via parse_calls at finish)
    unclosed = " to=get_weather" + MESSAGE + WEATHER_CALL
    for stream in (True, False):
        matrix(a, "muse call flushed s" + str(int(stream)), unclosed, tools=WEATHER, stream_tools=stream)
    # the first parameter close wins inside a string value
    reopened = (" to=get_weather" + MESSAGE + CALLS + '<atem:invoke name="get_weather">'
                '<atem:parameter name="city">before</atem:parameter>after'
                + PARAM_END + INVOKE_END + CALLS_END + EOT)
    matrix(a, "muse first param close wins", reopened, tools=STRING_ONLY)
    # several invokes in one block; a nullable parameter decodes to None, a string keeps its verbatim text
    multi = (" to=get_weather" + MESSAGE
             + block(invoke("get_weather", city='A "quoted" \\ path\nnext', maybe="null"),
                     invoke("get_weather", n="3")) + EOT)
    for stream in (True, False):
        matrix(a, "muse several invokes s" + str(int(stream)), multi, tools=WEATHER, stream_tools=stream,
               widths=(None, 3, 7))
    # a tool message holding no whole invoke is text
    matrix(a, "muse no invoke block", " to=get_weather" + MESSAGE + CALLS + "hello" + CALLS_END + EOT,
           tools=WEATHER)
    matrix(a, "muse no invoke body", " to=get_weather" + MESSAGE + "just words" + EOT, tools=WEATHER)


def add_cut_calls(cases):
    a = Add(cases)
    # a call cut in the middle is not text: a streamed value closes at finish, a whole invoke still goes
    # out through parse_calls (stream_tools off), a cut one is dropped
    head = " to=commentary" + MESSAGE + "Looking." + EOM + START + "assistant to=get_weather" + MESSAGE
    ends = (0, 10, WEATHER_CALL.index("Paris") + 2, WEATHER_CALL.index(INVOKE_END),
            WEATHER_CALL.index(INVOKE_END) + len(INVOKE_END))
    for stream in (True, False):
        for end in ends:
            for w in (None, 1, 7):
                a.events(f"muse cut call {end} s{int(stream)} w{'rnd' if w is None else w}", "museglimmer",
                         chunks(mark(head + WEATHER_CALL[:end]), w), tools=WEATHER, stream_tools=stream)
    # the tool_start and the streamed arguments come before the message ends
    open_invoke = mark(" to=get_weather" + MESSAGE + CALLS + '\n<atem:invoke name="get_weather">')
    a.events("muse args stream before end", "museglimmer", [open_invoke, '<atem:parameter name="city">Par'],
             tools=WEATHER)
    a.events("muse args stream closed", "museglimmer",
             [open_invoke, '<atem:parameter name="city">Par',
              "is" + PARAM_END + "\n" + INVOKE_END + "\n" + CALLS_END + M_EOT], tools=WEATHER)


def add_bare_headers(cases):
    a = Add(cases)
    # a bare header (no <|eom|><|start|>assistant before it) opens the next message after a text or
    # a reasoning body
    for opener, kind, body in ((" to=commentary", "content", "Checking."), (" to=self", "reasoning", "Plan.")):
        for sep, glued in ((" ", ""), ("", " glued")):
            text = opener + MESSAGE + body + sep + "to=get_weather" + MESSAGE + WEATHER_CALL + EOT
            matrix(a, "muse bare " + kind + glued, text, tools=WEATHER)
    # bare headers switch the recipient back and forth
    switch = (" to=self" + MESSAGE + "Think." + " to=commentary" + MESSAGE + "Working." + "to=self" + MESSAGE
              + "More." + " to=user" + MESSAGE + "Done." + EOT)
    matrix(a, "muse bare switches recipients", switch)
    whole(a, "muse bare switches recipients", switch)
    # back to back calls across bare headers; the first call goes out before <|eot|>
    c1, c2 = block(invoke("get_weather", city="Paris")), block(invoke("get_weather", city="London"))
    matrix(a, "muse bare back to back calls",
           " to=get_weather" + MESSAGE + c1 + " to=get_weather" + MESSAGE + c2 + EOT, tools=WEATHER)
    matrix(a, "muse bare trailing text",
           " to=get_weather" + MESSAGE + c1 + " to=user" + MESSAGE + "Sunny." + EOT, tools=WEATHER)
    a.events("muse bare call before eot", "museglimmer",
             [mark(" to=get_weather" + MESSAGE + c1 + " to=get_weather" + MESSAGE), mark(c2 + EOT)],
             tools=WEATHER)
    # constrain= on a bare header routes the same way and holds its partial prefix back while it streams
    routing = (" to=commentary" + MESSAGE + "Checking."
               + " to=get_weather constrain=json" + MESSAGE + WEATHER_CALL
               + " to=self constrain=json" + MESSAGE + "Think."
               + " to=commentary constrain=json" + MESSAGE + "Almost."
               + " to=self constrain=json" + MESSAGE + "Again."
               + " to=user constrain=json" + MESSAGE + "Done." + EOT)
    matrix(a, "muse constrain routing", routing, tools=WEATHER)
    for label, partial in (("space", " to=get_weather "), ("c", " to=get_weather c"),
                           ("con", " to=get_weather con"), ("constrain", " to=get_weather constrain"),
                           ("constrain =", " to=get_weather constrain="),
                           ("constrain json", " to=get_weather constrain=json")):
        matrix(a, "muse constrain holds " + label, " to=commentary" + MESSAGE + "Hi." + partial, tools=WEATHER,
               widths=(1, 7, None))


def add_bare_negatives(cases):
    a = Add(cases)
    # text that only looks like a bare header stays text, whole and in pieces
    negatives = (("to be", "I want to go to the shop, to=be or not to be."),
                 ("walk over to", "walk over to"),
                 ("hello to=", "hello to="),
                 ("hello con", "hello to=get_weather con"),
                 ("upstream", "`--set-upstream to=origin`"),
                 ("photo bild", "Photo=Bild und auto=Wagen"),
                 ("dict", "x = dict(to=1)"))
    for label, text in negatives:
        matrix(a, "muse bare negative " + label, text, tools=WEATHER)
    for tail in ("to", "to=", "to=get_weather con"):
        matrix(a, "muse bare tail " + tail, " to=user" + MESSAGE + "end " + tail, tools=WEATHER)
    # a bare header stuck onto a word stays text; the message mark it carries comes back as the
    # literal spelling
    matrix(a, "muse bare glued to word", " to=user" + MESSAGE + "xto=get_weather" + MESSAGE + "nope",
           tools=WEATHER)
    # a header quoted in a reasoning body (its marker the literal spelling, the framing marks inline)
    # stays reasoning
    quoted_user = " to=self" + M_MESSAGE + "Literal to=user" + MESSAGE + " secret" + M_EOT
    matrix_marked(a, "muse quoted bare header user", quoted_user)
    quoted_tool = (" to=self" + M_MESSAGE + " to=get_weather" + MESSAGE + CALLS
                   + '\n<atem:invoke name="get_weather">' + INVOKE_END + CALLS_END + M_EOT)
    matrix_marked(a, "muse quoted bare header tool", quoted_tool, tools=WEATHER, widths=(None, 3, 7))


def add_length_limits(cases):
    a = Add(cases)
    # the bare-header core (the spelled-out <|message|> included) holds at most 512 characters: exact
    # is a header, one more is text, whole and streamed, with and without the leading space
    prefix = "to=user constrain="
    exact_n = _BARE_HEADER_MAX - len(prefix) - len(MESSAGE)
    for lead, lead_label in (("", ""), (" ", " lead")):
        for kind, n in (("exact", exact_n), ("over", exact_n + 1)):
            matrix(a, "muse limit " + kind + lead_label,
                   " to=self" + MESSAGE + "plan." + lead + prefix + "a" * n + MESSAGE + "answer" + EOT,
                   tools=WEATHER)
    # the review counterexample: a 500-character constrain value exceeds the cap in both modes alike
    matrix(a, "muse limit review 500", " to=self" + MESSAGE + "plan. to=user constrain=" + "a" * 500 + MESSAGE
           + "answer" + EOT, tools=WEATHER, widths=(1, None))
    # an overlong false header does not mask the valid short one inside it
    after = " to=a-" + "b" * 500 + "-to=user" + MESSAGE + "ok"
    matrix(a, "muse limit after overlong", " to=self" + MESSAGE + "plan." + after + EOT, tools=WEATHER)
    # the holdback lets go once the core passes the cap; the buffer itself stays bounded
    matrix(a, "muse limit hold releases", " to=self" + MESSAGE + "plan. to=user constrain=" + "a" * 490,
           tools=WEATHER, widths=(3, 7))
    # a header that grows past the cap without its <|message|> falls to content
    matrix(a, "muse header overlong falls", " to=" + "a" * 600, tools=WEATHER, widths=WHOLE)


def add_quoted_markers(cases):
    a = Add(cases)
    # the parser reads the framing tokens by id: a marker written as text keeps its spelling, in the reasoning,
    # the answer and a call value alike
    reasoning = (" to=self" + M_MESSAGE + "format: `<|eom|><|start|>assistant` suffix" + M_EOM + M_START
                 + "assistant to=user" + M_MESSAGE + "OK" + M_EOT)
    matrix_marked(a, "muse quoted markers reasoning", reasoning)
    message = (" to=self" + M_MESSAGE + "the header ends at `<|message|>`" + M_EOM + M_START
               + "assistant to=user" + M_MESSAGE + "OK" + M_EOT)
    matrix_marked(a, "muse quoted message marker", message)
    before_call = (" to=self" + M_MESSAGE + "Key: reasoning_close = EOM + START + ROLE  i.e. "
                   "`<|eom|><|start|>assistant` . That should work?" + M_EOM + M_START
                   + "assistant to=get_weather" + M_MESSAGE + WEATHER_CALL + M_EOT)
    matrix_marked(a, "muse quoted markers before call", before_call, tools=WEATHER, widths=(None, 3, 7))
    value = (CALLS + '\n<atem:invoke name="get_weather">\n<atem:parameter name="city">a<|eom|><|start|>b'
             + PARAM_END + "\n" + INVOKE_END + "\n" + CALLS_END)
    answer_call = (" to=user" + M_MESSAGE + "End the turn with `<|eot|>`, not `<|eom|>`." + M_EOM + M_START
                   + "assistant to=get_weather" + M_MESSAGE + value + M_EOT)
    matrix_marked(a, "muse quoted markers answer call", answer_call, tools=WEATHER, widths=(None, 3, 7))


def add_forced(cases):
    a = Add(cases)
    # the forced opening (tool_choice required) is a header of its own:
    # " to=NAME<|message|><atem:function_calls>..."
    force = MuseGlimmer().forced_opening("get_weather")
    matrix(a, "muse forced opening", force + PARIS_TAIL + EOT, tools=WEATHER)
    # a commentary message still open closes first (eom <|start|> assistant), so the call reads as
    # its own message
    feeds = [mark(" to=commentary" + MESSAGE + "Checking."),
             mark(EOM + START + "assistant" + force + PARIS_TAIL + EOT)]
    a.events("muse forced closes commentary", "museglimmer", feeds, tools=WEATHER)
    a.events("muse forced closes commentary whole", "museglimmer",
             [mark(" to=commentary" + MESSAGE + "Checking." + EOM + START + "assistant" + force
                   + PARIS_TAIL + EOT)], tools=WEATHER)


def add_finish_edges(cases):
    a = Add(cases)
    # a truncated header at finish is dropped, not sent as text; an empty body likewise
    for label, text in (("truncated tool header", " to=get_weather"), ("truncated to", " to="),
                        ("truncated assistant", "assistant"), ("empty self body", " to=self" + MESSAGE)):
        a.events("muse finish " + label, "museglimmer", [mark(text)], tools=WEATHER)
