"""The tool-events golden corpus sections; `SECTIONS` lists their add() hooks in fixture order."""
from tool_events_cases import core

SECTIONS = [core.add]

for _name in ("gemma4", "deepseek41", "hy4flash", "inkling2", "mistral5", "museglimmer", "notools",
              "toolchoice"):
    try:
        SECTIONS.append(getattr(__import__(f"tool_events_cases.{_name}", fromlist=["add"]), "add"))
    except ImportError:
        pass  # a section not written yet: the generator runs with the rest
