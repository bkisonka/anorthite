#!/usr/bin/env python3
"""Regenerates tests/program/tool_events_fixture.json from the python oracle (the serve package).

    python3 tools/tool_events_golden.py [OUT.json]

Each case feeds a parser of the oracle (serve/frontend OutputParser, the Qwen4 by-id parser fed the control-token
marks, or a catalog dialect's parser - one section per dialect under tools/tool_events_cases/) its deltas and
records the events. tests/program/tool_events_test.cpp replays the same feeds through the C++ port and compares
the events bit for bit: order, kind, text, and each call's id, name and arguments. The case inputs are lifted
from the serve test suites.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tool_events_cases import SECTIONS  # noqa: E402
from tool_events_common import parse_primitive, primitive_error  # noqa: E402


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "tests/program/tool_events_fixture.json")
    cases = []
    for add in SECTIONS:
        add(cases)
    # the primitives resolve right here: expect becomes the oracle's answer; a refusal its text
    for c in cases:
        if c["kind"] != "primitive":
            continue
        if c["error"]:
            c["error_text"] = primitive_error(c["fn"], c["args"])
        else:
            c["expect"] = parse_primitive(c["fn"], c["args"])
    fixture = {"oracle": "serve " + ROOT.name, "cases": cases}
    Path(out).write_text(json.dumps(fixture, ensure_ascii=False, indent=1), encoding="utf-8")
    kinds = {}
    flavors = {}
    for c in cases:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
        flavors[c.get("flavor", "-")] = flavors.get(c.get("flavor", "-"), 0) + 1
    print(f"{out}: {len(cases)} cases")
    print("  kinds:", ", ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
    print("  flavors:", ", ".join(f"{k}={v}" for k, v in sorted(flavors.items())))


if __name__ == "__main__":
    main()
