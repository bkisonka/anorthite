// tests/program/render_openai_golden_test.cpp - the MSG render's message, tool and
// kwarg preparation against the python oracle (CPU only): a raw OpenAI Chat Completions
// body goes through openai_to_messages, the result ordering, the dialect's tool shape
// and the Gemma-4 style result tying, its kwargs through the oracle's thinking_kwargs +
// template_args (effort_kwargs, minimal_off, the dialect's effort_level and its own
// names), then the template - the fixture holds the oracle's prompts (serve/ of the fork)
// for every case, and the port must render the same bytes; the oracle's refusals (a
// ValueError or TemplateRequestError in serve) are the port's refusals. Three renders per
// case: the repo's default template in the Qwen Jinja dialect (the wrapper shape), the
// same template under the base rules (the flat shape), and a synthetic template carrying
// the Gemma-4 ones - its turn structure (the model continues its turn after the tool
// results), the wrapper tools, an empty properties block gated on truthiness, dictsorted
// arguments, results named after the call whose id they carry, the reasoning channel and
// the thinking switch that is on unless the request turned it off (the pack's own Gemma-4
// template is not redistributed here).
#include "program/serve/chat_render.hpp"
#include "program/serve/reply_dispatch.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using basalt::program::serve::render_chat;
using basalt::program::serve::ChatDialect;
using basalt::program::serve::ToolShape;
using basalt::program::serve::prepare_chat;
using basalt::program::serve::template_kwargs;
using basalt::program::serve::thinking_on;

namespace {

namespace tcall = basalt::program::serve::tcall;

int g_failures = 0;
int g_checks = 0;

std::string read_file(const char* path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

void report(const std::string& label, const std::string& got, const std::string& want) {
    ++g_failures;
    size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    const size_t from = at > 60 ? at - 60 : 0;
    std::fprintf(stderr, "%s: differs at byte %zu of %zu (want %zu)\n  port   ...%s\n  oracle ...%s\n", label.c_str(), at,
                 got.size(), want.size(), got.substr(from, 160).c_str(), want.substr(from, 160).c_str());
}

// the fixture's dialect names as the port's ChatDialect
ChatDialect dialect_named(const std::string& name) {
    ChatDialect d;
    if (name == "qwen") {
        d.tool_shape = ToolShape::Wrapped;
        d.kind = ChatDialect::Kind::Qwen;
    } else if (name == "base") {
        d.tool_shape = ToolShape::Flat;
    } else if (name == "gemma4") {
        d.tool_shape = ToolShape::Wrapped;
        d.kind = ChatDialect::Kind::Gemma4;
        d.thinking_on_by_default = true;
        d.bos_token = "<bos>";
    }
    return d;
}

// the daemon's MSG body (family_pipe_serve in the daemon's proxy): messages and tools as
// sent, the kwargs as given (a tools value of another shape rides too - the render refuses it)
nlohmann::ordered_json msg_body(const nlohmann::ordered_json& req, const nlohmann::ordered_json& kwargs) {
    nlohmann::ordered_json body = nlohmann::ordered_json::object();
    body["messages"] = req.at("messages");
    if (req.contains("tools") && (!req["tools"].is_array() || !req["tools"].empty())) body["tools"] = req["tools"];
    body["add_generation_prompt"] = true;
    if (kwargs.is_object() && !kwargs.empty()) body["kwargs"] = kwargs;
    // basalt fork (tool_choice): the daemon sends the request's tool_choice as it came
    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) body["tool_choice"] = req["tool_choice"];
    return body;
}

// the fixture's flavor names of a forced call as the port's reply flavors
tcall::ToolFlavor forced_flavor(const std::string& name) {
    if (name == "qwen35") return tcall::ToolFlavor::Qwen35;
    if (name == "qwen4") return tcall::ToolFlavor::Qwen4;
    if (name == "gemma4") return tcall::ToolFlavor::Gemma4;
    throw std::runtime_error("unknown forced-call flavor " + name);
}

// the oracle's text after python's "XxxError: " prefix
std::string oracle_text(const std::string& oracle) {
    const size_t colon = oracle.find(": ");
    return colon == std::string::npos ? oracle : oracle.substr(colon + 2);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: render_openai_golden_test <default-template-file> <fixture-json-file>\n");
        return 2;
    }
    const std::string default_src = read_file(argv[1]);
    nlohmann::ordered_json fixture;
    try {
        fixture = nlohmann::ordered_json::parse(read_file(argv[2]));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fixture: %s\n", e.what());
        return 2;
    }
    const std::string gemma_like = fixture.at("gemma_like_template").get<std::string>();

    for (const auto& c : fixture.at("cases")) {
        const std::string label = c.at("name").get<std::string>();
        const std::string& src = c.at("template").get<std::string>() == "default" ? default_src : gemma_like;
        ChatDialect dialect = dialect_named(c.at("dialect").get<std::string>());
        if (c.value("late_system", false)) dialect.late_system = true;
        const std::string want = c.at("expect").get<std::string>();
        const std::string oracle = c.at("oracle_error").get<std::string>();
        ++g_checks;
        try {
            const std::string got = render_chat(src, msg_body(c.at("request"), c.value("kwargs", nlohmann::ordered_json())),
                                                dialect);
            if (!oracle.empty()) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port rendered «%s»; the oracle refused «%s»\n", label.c_str(),
                             got.substr(0, 120).c_str(), oracle.c_str());
            } else if (got != want) report(label, got, want);
        } catch (const std::exception& e) {
            // a refusal on both sides is the same verdict when the oracle's text is in the port's
            const std::string needle = oracle_text(oracle);
            if (needle.empty() || std::string(e.what()).find(needle) == std::string::npos) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port refused «%s»; the oracle %s\n", label.c_str(), e.what(),
                             oracle.empty() ? "rendered" : ("refused «" + oracle + "»").c_str());
            }
        }
    }

    for (const auto& r : fixture.at("refusals")) {
        const std::string label = r.at("name").get<std::string>();
        const std::string oracle = r.at("oracle_error").get<std::string>();
        ++g_checks;
        try {
            const std::string got = render_chat(default_src, msg_body(r.at("request"), nlohmann::ordered_json()),
                                                dialect_named("qwen"));
            ++g_failures;
            std::fprintf(stderr, "%s: the port rendered «%s»; the oracle refused «%s»\n", label.c_str(), got.substr(0, 120).c_str(),
                         oracle.c_str());
        } catch (const std::exception& e) {
            const std::string needle = oracle_text(oracle);
            if (needle.empty() || std::string(e.what()).find(needle) == std::string::npos) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port refused «%s»; the oracle refused «%s»\n", label.c_str(), e.what(), needle.c_str());
            }
        }
    }

    // basalt fork (tool_choice): the MSG reader's apply_tool_choice ahead of the render (protocol.cpp take_msg) -
    // "none" leaves the prompt no tools, a forced call's opening ends a no-thinking prompt (the oracle's
    // Service._prepare_text); a choice the oracle refuses is the port's refusal, text for text
    for (const auto& c : fixture.value("tool_choice", nlohmann::ordered_json::array())) {
        const std::string label = c.at("name").get<std::string>();
        const std::string& src = c.at("template").get<std::string>() == "default" ? default_src : gemma_like;
        const ChatDialect dialect = dialect_named(c.at("dialect").get<std::string>());
        const std::string oracle = c.at("oracle_error").get<std::string>();
        ++g_checks;
        try {
            nlohmann::ordered_json body = msg_body(c.at("request"), c.value("kwargs", nlohmann::ordered_json()));
            std::string tail;
            if (c.at("request").contains("tool_choice")) {
                const nlohmann::ordered_json kwargs = body.contains("kwargs") ? body["kwargs"] : nlohmann::ordered_json();
                nlohmann::ordered_json tools = prepare_chat(body, dialect).tools;
                const tcall::ToolChoice tc = tcall::apply_tool_choice(
                    c.at("request")["tool_choice"], tools, tcall::forced_dialect_of(forced_flavor(c.at("flavor").get<std::string>())),
                    thinking_on(template_kwargs(kwargs, dialect)), true);
                if (tc.none) body.erase("tools");
                tail = tc.tail;
            }
            const std::string got = render_chat(src, body, dialect) + tail;
            if (!oracle.empty()) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port rendered «%s»; the oracle refused «%s»\n", label.c_str(),
                             got.substr(0, 120).c_str(), oracle.c_str());
            } else if (got != c.at("expect").get<std::string>()) report(label, got, c.at("expect").get<std::string>());
        } catch (const std::exception& e) {
            const std::string needle = oracle_text(oracle);
            if (needle.empty() || std::string(e.what()).find(needle) == std::string::npos) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port refused «%s»; the oracle %s\n", label.c_str(), e.what(),
                             oracle.empty() ? "rendered" : ("refused «" + oracle + "»").c_str());
            }
        }
    }

    std::fprintf(stderr, "render_openai_golden: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
