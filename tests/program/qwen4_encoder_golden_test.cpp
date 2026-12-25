// tests/program/qwen4_encoder_golden_test.cpp - the Qwen4 encoder port against the python
// oracle (CPU only): the MSG body as the daemon's proxy builds it (messages, tools,
// add_generation_prompt, kwargs) goes through prepare_chat and the port of
// serve/models/qwen4_encoding.py, and the result must be the oracle's - the prompt text,
// the byte spans of the data segments (plain) and the byte offsets where tokenizing starts
// afresh (cuts) - for every case of the fixture, which the oracle produced through its own
// service chain (frontend.openai_to_messages, Service.thinking_kwargs + template_args,
// Qwen4Template.render_spans). The oracle's refusals are the port's refusals. What the
// oracle renders but the engine does not serve (a picture's or a video's placeholder: the
// MSG path serves text) the port refuses; where the oracle's own chain falls over on a
// kwarg of an odd type the port refuses cleanly (the fixture's any_refusal).
#include "program/serve/qwen4_encoder.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using basalt::program::serve::ChatDialect;
using basalt::program::serve::encode_qwen4;
using basalt::program::serve::prepare_chat;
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

// the oracle's text after python's "XxxError: " prefix
std::string oracle_text(const std::string& oracle) {
    const size_t colon = oracle.find(": ");
    return colon == std::string::npos ? oracle : oracle.substr(colon + 2);
}

void report(const std::string& label, const std::string& got, const std::string& want) {
    ++g_failures;
    size_t at = 0;
    while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
    const size_t from = at > 60 ? at - 60 : 0;
    std::fprintf(stderr, "%s: differs at byte %zu of %zu (want %zu)\n  port   ...%s\n  oracle ...%s\n", label.c_str(), at,
                 got.size(), want.size(), got.substr(from, 160).c_str(), want.substr(from, 160).c_str());
}

ChatDialect qwen4_dialect() {
    ChatDialect d;
    d.tool_shape = ToolShape::Wrapped;
    d.kind = ChatDialect::Kind::Qwen4;
    return d;
}

// (prompt, plain, cuts) of the port against the fixture's
void compare(const std::string& label, const basalt::program::serve::EncodedPrompt& got, const nlohmann::ordered_json& want) {
    const std::string text = want.at("prompt").get<std::string>();
    if (got.text != text) {
        report(label, got.text, text);
        return;
    }
    ++g_checks;
    std::string got_plain, want_plain, got_cuts, want_cuts;
    for (const auto& s : got.plain) got_plain += std::to_string(s.first) + ":" + std::to_string(s.second) + " ";
    for (const auto& s : want.at("plain")) want_plain += std::to_string(s.at(0).get<size_t>()) + ":" + std::to_string(s.at(1).get<size_t>()) + " ";
    for (const auto& c : got.cuts) got_cuts += std::to_string(c) + " ";
    for (const auto& c : want.at("cuts")) want_cuts += std::to_string(c.get<size_t>()) + " ";
    if (got_plain != want_plain) {
        ++g_failures;
        std::fprintf(stderr, "%s: plain spans differ\n  port   %s\n  oracle %s\n", label.c_str(), got_plain.c_str(), want_plain.c_str());
    }
    ++g_checks;
    if (got_cuts != want_cuts) {
        ++g_failures;
        std::fprintf(stderr, "%s: cuts differ\n  port   %s\n  oracle %s\n", label.c_str(), got_cuts.c_str(), want_cuts.c_str());
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: qwen4_encoder_golden_test <fixture-json-file>\n");
        return 2;
    }
    nlohmann::ordered_json fixture;
    try {
        fixture = nlohmann::ordered_json::parse(read_file(argv[1]));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fixture: %s\n", e.what());
        return 2;
    }
    const ChatDialect dialect = qwen4_dialect();

    for (const auto& c : fixture.at("cases")) {
        const std::string label = c.at("name").get<std::string>();
        const nlohmann::ordered_json& body = c.at("body");
        const std::string oracle = c.at("oracle_error").get<std::string>();
        const bool any_refusal = c.value("any_refusal", false);
        ++g_checks;
        try {
            const basalt::program::serve::PreparedChat chat = prepare_chat(body, dialect);
            const basalt::program::serve::EncodedPrompt got = encode_qwen4(chat, body.value("add_generation_prompt", true));
            if (!oracle.empty()) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port rendered «%s»; the oracle refused «%s»\n", label.c_str(),
                             got.text.substr(0, 120).c_str(), oracle.c_str());
            } else compare(label, got, c.at("expect"));
        } catch (const std::exception& e) {
            // a refusal on both sides is the same verdict when the oracle's text is in the port's
            const std::string needle = oracle_text(oracle);
            if (oracle.empty()) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port refused «%s»; the oracle rendered\n", label.c_str(), e.what());
            } else if (!any_refusal && (needle.empty() || std::string(e.what()).find(needle) == std::string::npos)) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port refused «%s»; the oracle refused «%s»\n", label.c_str(), e.what(), needle.c_str());
            }
        }
    }

    // the calls whose unparsable arguments ride under an `arguments` key: the oracle renders them
    for (const auto& c : fixture.at("wrapped_arguments")) {
        const std::string label = c.at("name").get<std::string>();
        ++g_checks;
        try {
            const basalt::program::serve::PreparedChat chat = prepare_chat(c.at("body"), dialect);
            compare(label, encode_qwen4(chat, c.at("body").value("add_generation_prompt", true)), c.at("expect"));
        } catch (const std::exception& e) {
            ++g_failures;
            std::fprintf(stderr, "%s: the port refused «%s»; the oracle rendered\n", label.c_str(), e.what());
        }
    }

    // both refuse: the oracle's text is in the port's
    for (const auto& r : fixture.at("refusals")) {
        const std::string label = r.at("name").get<std::string>();
        const std::string oracle = r.at("oracle_error").get<std::string>();
        ++g_checks;
        try {
            const basalt::program::serve::PreparedChat chat = prepare_chat(r.at("body"), dialect);
            const basalt::program::serve::EncodedPrompt got = encode_qwen4(chat, r.at("body").value("add_generation_prompt", true));
            ++g_failures;
            std::fprintf(stderr, "%s: the port rendered «%s»; the oracle refused «%s»\n", label.c_str(),
                         got.text.substr(0, 120).c_str(), oracle.c_str());
        } catch (const std::exception& e) {
            const std::string needle = oracle_text(oracle);
            if (needle.empty() || std::string(e.what()).find(needle) == std::string::npos) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port refused «%s»; the oracle refused «%s»\n", label.c_str(), e.what(), needle.c_str());
            }
        }
    }

    // a picture or a video: the oracle's vision pipeline serves it (a placeholder, then the media's rows);
    // the engine's MSG path serves text, so the port refuses rather than render a placeholder nothing fills
    for (const auto& m : fixture.at("media")) {
        const std::string label = m.at("name").get<std::string>();
        ++g_checks;
        try {
            const basalt::program::serve::PreparedChat chat = prepare_chat(m.at("body"), dialect);
            const basalt::program::serve::EncodedPrompt got = encode_qwen4(chat, m.at("body").value("add_generation_prompt", true));
            (void) got;
            ++g_failures;
            std::fprintf(stderr, "%s: the port rendered a media placeholder «%s»\n", label.c_str(), m.at("oracle_prompt").get<std::string>().substr(0, 120).c_str());
        } catch (const std::exception&) {
            // the refusal is the rule
        }
    }

    // the encoder class on its own, as the oracle's on its own: messages that kept their call ids (a caller's
    // view) - here the encoder's own alignment of results by id is live; the kwargs are the encoder's three
    for (const auto& c : fixture.at("direct")) {
        const std::string label = c.at("name").get<std::string>();
        const std::string oracle = c.at("oracle_error").get<std::string>();
        const nlohmann::ordered_json tools = c.contains("tools") && !c.at("tools").is_null() ? c.at("tools") : nlohmann::ordered_json();
        ++g_checks;
        try {
            const basalt::program::serve::EncodedPrompt got = basalt::program::serve::encoded_prompt(
                basalt::program::serve::Qwen4ChatEncoder().encode(c.at("messages"), tools, c.at("add_generation_prompt").get<bool>(),
                                                                  c.at("kwargs")));
            if (!oracle.empty()) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port rendered «%s»; the oracle refused «%s»\n", label.c_str(),
                             got.text.substr(0, 120).c_str(), oracle.c_str());
            } else compare(label, got, c.at("expect"));
        } catch (const std::exception& e) {
            // a refusal on both sides is the same verdict when the oracle's text is in the port's
            const std::string needle = oracle_text(oracle);
            if (oracle.empty() || needle.empty() || std::string(e.what()).find(needle) == std::string::npos) {
                ++g_failures;
                std::fprintf(stderr, "%s: the port refused «%s»; the oracle %s\n", label.c_str(), e.what(),
                             oracle.empty() ? "rendered" : ("refused «" + oracle + "»").c_str());
            }
        }
    }

    std::fprintf(stderr, "qwen4_encoder_golden: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
