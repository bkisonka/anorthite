// tests/program/tool_args_render_test.cpp - the MSG render's tool-call arguments
// normalization (CPU only): a history call rides the OpenAI wire with
// function.arguments as a JSON string, while templates (Gemma-4 among them)
// raise on a non-mapping - the oracle normalizes before rendering
// (openai_to_messages + _checked_tool_call in serve/frontend.py) and render_chat
// does the same. The synthetic template below carries the Gemma-4 pattern
// (mapping -> inline, none -> empty, else raise_exception); every wire shape of
// arguments renders through the mapping branch - the raise is unreachable.
#include "program/serve/chat_render.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <string>

using basalt::program::serve::render_chat;

namespace {

const char* kTemplate =
    "{%- for message in messages -%}"
    "{%- if message.get('tool_calls') -%}"
    "{%- for tool_call in message.get('tool_calls') -%}"
    "{%- set function = tool_call['function'] -%}"
    "{%- if function['arguments'] is mapping -%}M{{ function['arguments'] | tojson }}"
    "{%- elif function['arguments'] is none -%}N"
    "{%- else -%}{{ raise_exception(\"chat_template: tool_calls[].function.arguments must be a "
    "JSON object (mapping), not a string. Deserialize arguments before passing to the template.\") }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- endfor -%}";

int g_failures = 0;
int g_checks = 0;

std::string body_of(const std::string& calls_json) {
    return "{\"messages\":[{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[" +
           calls_json + "]}]}";
}

void expect(const char* label, const std::string& calls_json, const std::string& want) {
    ++g_checks;
    try {
        auto got = render_chat(kTemplate, nlohmann::ordered_json::parse(body_of(calls_json)));
        if (got != want) {
            ++g_failures;
            std::fprintf(stderr, "%s: rendered\n  %s\nwant\n  %s\n", label, got.c_str(), want.c_str());
        }
    } catch (const std::exception& e) {
        ++g_failures;
        std::fprintf(stderr, "%s: refused: %s\n", label, e.what());
    }
}

void expect_refusal(const char* label, const std::string& calls_json, const char* needle) {
    ++g_checks;
    try {
        auto got = render_chat(kTemplate, nlohmann::ordered_json::parse(body_of(calls_json)));
        ++g_failures;
        std::fprintf(stderr, "%s: rendered «%s», wanted a refusal\n", label, got.c_str());
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(needle) == std::string::npos) {
            ++g_failures;
            std::fprintf(stderr, "%s: refused «%s», wanted «%s»\n", label, e.what(), needle);
        }
    }
}

} // namespace

int main() {
    // the wire form: arguments is a JSON string - parsed, then rendered inline
    expect("wire-string", "{\"type\":\"function\",\"id\":\"call_1\",\"function\":{\"name\":\"f\","
                          "\"arguments\":\"{\\\"city\\\":\\\"Moscow\\\"}\"}}",
           "M{\"city\": \"Moscow\"}");
    // an unparsable string is history like any other: as written, wrapped
    expect("unparsable", "{\"function\":{\"name\":\"f\",\"arguments\":\"{bad json\"}}",
           "M{\"arguments\": \"{bad json\"}");
    // an empty string is an empty mapping
    expect("empty-string", "{\"function\":{\"name\":\"f\",\"arguments\":\"\"}}", "M{}");
    // a JSON array arrives as a string: parsed, then wrapped (not a mapping)
    expect("array-string", "{\"function\":{\"name\":\"f\",\"arguments\":\"[1, 2]\"}}",
           "M{\"arguments\": [1, 2]}");
    // an object rides as is
    expect("object", "{\"function\":{\"name\":\"f\",\"arguments\":{\"a\":1}}}", "M{\"a\": 1}");
    // null and a missing key are empty mappings (the oracle's fn.get -> None -> {})
    expect("null", "{\"function\":{\"name\":\"f\",\"arguments\":null}}", "M{}");
    expect("missing", "{\"function\":{\"name\":\"f\"}}", "M{}");
    // the flat form the oracle also takes (fn = c.get("function", c))
    expect("flat", "{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":1}\"}", "M{\"a\": 1}");
    // the oracle's refusals
    expect_refusal("no-name", "{\"function\":{\"arguments\":\"{}\"}}", "must have a string name");
    expect_refusal("empty-name", "{\"function\":{\"name\":\"\",\"arguments\":\"{}\"}}",
                   "must have a string name");
    expect_refusal("bad-function", "{\"function\":\"f\"}", "each with a \"function\" object");
    expect_refusal("not-object", "\"f\"", "must be a list of objects");

    std::fprintf(stderr, "tool_args_render: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
