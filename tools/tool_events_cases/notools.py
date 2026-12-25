"""No-tools corpus: a reply to a request that offered no tools goes through the dialect's parser all the same -
the oracle builds it for every run (serve/service.py: parser_for_prompt), and that parser is what ends the
reasoning by the dialect's own close. The engine's reader built the parser only when tools were offered and split
an offered-nothing reply on `</think>` alone: a Gemma-4 reply that thinks never closed its reasoning (its close is
<channel|>) and the whole answer rode the reasoning channel. Every flavor, thinking on: the reasoning, the close,
the answer, whole and in pieces; a reasoning cut off at the cap; a call opener as plain text; thinking off."""
from tool_events_common import Add  # noqa: E402
from serve.models.gemma4 import CALL, CALL_END, CLOSE, HEAD  # noqa: E402
from serve.models.gemma4 import Gemma4Parser  # noqa: E402
from serve.models.hy4flash import Hy4Flash  # noqa: E402
from serve.models.inkling2 import END, TEXT, THINK  # noqa: E402
from serve.models.mistral5 import THINK_END  # noqa: E402
from serve.models.museglimmer import EOM, MESSAGE, ROLE, START  # noqa: E402

WIDTHS = (10 ** 5, 1, 3, 8)
PLAN, ANSWER = "The user greets. One word is enough.\n", "Привет!"

# the reasoning and its close as each dialect's reply writes them after a prompt that opened the thinking
REPLY = {
    "text": PLAN + "</think>\n\n" + ANSWER,
    "id": PLAN + "</think>\n\n" + ANSWER,
    "gemma4": PLAN.rstrip("\n") + CLOSE + ANSWER,
    "deepseek41": PLAN.rstrip("\n") + "\n</think>" + ANSWER,
    "hy4flash": PLAN.rstrip("\n") + Hy4Flash().reasoning_close + ANSWER,
    "inkling2": THINK + PLAN.rstrip("\n") + END + TEXT + ANSWER,
    "mistral5": PLAN.rstrip("\n") + THINK_END + ANSWER,
    "mistral5_marked": PLAN.rstrip("\n") + THINK_END + ANSWER,
    "museglimmer": PLAN.rstrip("\n") + EOM + START + ROLE + MESSAGE + ANSWER,
}


def add(cases):
    a = Add(cases)
    for flavor, text in REPLY.items():
        a.matrix(f"nt {flavor} think then answer", flavor, text, widths=WIDTHS, streams=(True,), thinking=True, tools=None)
        a.matrix(f"nt {flavor} think cut off", flavor, text[:len(text) // 2], widths=(10 ** 5, 3), streams=(True,),
                 thinking=True, tools=None, capped=True)
        a.matrix(f"nt {flavor} thinking off", flavor, ANSWER + "\nSecond line.", widths=(10 ** 5, 3), streams=(True,),
                 thinking=False, tools=None)
        a.matrix(f"nt {flavor} no tools empty", flavor, "", widths=(10 ** 5,), streams=(True,), thinking=True, tools=None)
    # a call opener the model writes though no tool was offered: text of the channel it is in
    call = "<tool_call>\n<function=f>\n</function>\n</tool_call>"
    a.matrix("nt text opener in answer", "text", PLAN + "</think>\n\n" + call, widths=(10 ** 5, 3), streams=(True,),
             thinking=True, tools=None)
    a.matrix("nt id opener in answer", "id", PLAN + "</think>\n\n" + call, widths=(10 ** 5, 3), streams=(True,),
             thinking=True, tools=None)
    a.matrix("nt gemma4 opener in answer", "gemma4",
             PLAN.rstrip("\n") + CLOSE + CALL + "call:f{}" + CALL_END, widths=(10 ** 5, 3), streams=(True,),
             thinking=True, tools=None)
    a.matrix("nt gemma4 opener in thought", "gemma4", PLAN.rstrip("\n") + CALL + "call:f{}" + CALL_END + CLOSE + ANSWER,
             widths=(10 ** 5, 3), streams=(True,), thinking=True, tools=None)
    # Gemma-4 after a prompt that wrote the thought header itself (a fresh turn with thinking on): the reply
    # starts inside the reasoning without writing the header; the parser's fresh flag takes the opening or none
    a.matrix("nt gemma4 header written by the prompt", "gemma4", "Thought of it." + CLOSE + ANSWER, widths=WIDTHS,
             streams=(True,), thinking=True, tools=None)
    a.matrix("nt gemma4 header in the reply", "gemma4", HEAD + "Thought of it." + CLOSE + ANSWER, widths=WIDTHS,
             streams=(True,), thinking=True, tools=None)
    a.matrix("nt gemma4 empty thought", "gemma4", HEAD + CLOSE + ANSWER, widths=WIDTHS, streams=(True,), thinking=True,
             tools=None)
    a.matrix("nt gemma4 answer without thought", "gemma4", ANSWER + " и точка.", widths=WIDTHS, streams=(True,),
             thinking=True, tools=None)
    a.matrix("nt gemma4 second channel", "gemma4",
             PLAN.rstrip("\n") + CLOSE + "First." + HEAD + "More thought." + CLOSE + "Second.", widths=WIDTHS,
             streams=(True,), thinking=True, tools=None)
    assert Gemma4Parser(thinking=True, tools=None).calls is False
