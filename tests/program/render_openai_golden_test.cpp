// tests/program/render_openai_golden_test.cpp - the MSG render's message and tool
// preparation against the python oracle (CPU only): a raw OpenAI Chat Completions
// body goes through openai_to_messages, _order_chat_tool_results, the dialect's tool
// shape and the Gemma-4 style result tying, then the template - the fixture holds
// the oracle's prompts (serve/ of the fork: frontend.openai_to_messages + the
// dialect's renderer) for every case, and the port must render the same bytes; the
// oracle's refusals (a ValueError in serve) are the port's refusals. Three renders
// per case: the repo's default template in the Qwen dialect's wrapper shape, the
// same template in the base dialect's flat shape, and a synthetic template carrying
// the Gemma-4 patterns (wrapper tools, an empty properties block gated on truthiness,
// dictsorted arguments, results named after the call whose id they carry, the
// reasoning channel) - the pack's own Gemma-4 template is not redistributed here.
#include "program/serve/chat_render.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

using basalt::program::serve::render_chat;
using basalt::program::serve::ToolShape;

namespace {

int g_failures = 0;
int g_checks = 0;

std::string read_file(const char* path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

const std::string& visible(std::string s) { return s; }

void report(const std::string& label, const std::string& got, const std::string& want) {
    ++g_failures;
    size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    const size_t from = at > 60 ? at - 60 : 0;
    std::fprintf(stderr, "%s: differs at byte %zu of %zu (want %zu)\n  port   ...%s\n  oracle ...%s\n", label.c_str(), at,
                 got.size(), want.size(), got.substr(from, 160).c_str(), want.substr(from, 160).c_str());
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
        const ToolShape shape = c.at("shape").get<std::string>() == "flat" ? ToolShape::Flat : ToolShape::Wrapped;
        const nlohmann::ordered_json& req = c.at("request");
        // the daemon's MSG body (family_pipe_serve in the daemon's proxy): messages and tools as sent
        nlohmann::ordered_json body = nlohmann::ordered_json::object();
        body["messages"] = req.at("messages");
        if (req.contains("tools") && req["tools"].is_array() && !req["tools"].empty()) body["tools"] = req["tools"];
        body["add_generation_prompt"] = true;
        if (c.contains("kwargs") && c.at("kwargs").is_object() && !c.at("kwargs").empty()) body["kwargs"] = c.at("kwargs");
        const std::string want = c.at("expect").get<std::string>();
        const bool late = c.value("late_system", false);
        ++g_checks;
        try {
            const std::string got = render_chat(src, body, shape, late);
            if (!c.at("oracle_error").get<std::string>().empty()) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port rendered «%s»; the oracle refused «%s»\n", label.c_str(), got.substr(0, 120).c_str(),
                             c.at("oracle_error").get<std::string>().c_str());
            } else if (got != want) report(label, got, want);
        } catch (const std::exception& e) {
            // a refusal on both sides is the same verdict when the oracle's text is in the port's
            // (python's "ValueError: " / "TemplateRequestError: " prefix is dropped)
            const std::string oracle = c.at("oracle_error").get<std::string>();
            const size_t colon = oracle.find(": ");
            const std::string needle = colon == std::string::npos ? oracle : oracle.substr(colon + 2);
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
        nlohmann::ordered_json body = nlohmann::ordered_json::object();
        body["messages"] = r.at("request").at("messages");
        if (r.at("request").contains("tools")) body["tools"] = r.at("request").at("tools");
        try {
            const std::string got = render_chat(default_src, body, ToolShape::Wrapped);
            ++g_failures;
            std::fprintf(stderr, "%s: the port rendered «%s»; the oracle refused «%s»\n", label.c_str(), got.substr(0, 120).c_str(),
                         oracle.c_str());
        } catch (const std::exception& e) {
            // the same refusal in substance: the oracle's text is the tail of the port's
            // (the port names the message; python's "ValueError: " prefix is dropped)
            const std::string needle = oracle.substr(oracle.find(": ") == std::string::npos ? 0 : oracle.find(": ") + 2);
            if (std::string(e.what()).find(needle) == std::string::npos) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port refused «%s»; the oracle refused «%s»\n", label.c_str(), e.what(), needle.c_str());
            }
        }
    }

    std::fprintf(stderr, "render_openai_golden: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
