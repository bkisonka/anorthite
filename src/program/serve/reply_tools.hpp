// src/program/serve/reply_tools.hpp - the T2 emission filter: one flavor's reply parser behind a
// feed-token/finish interface, the flavor resolved from the pack's meta (tokenizer.chat_protocol, else the
// pre-tokenizer, else the architecture), and the protocol frames the events print as. The reasoning and
// content events ride the F3 frames (RTT/RT), a call opens with TCS <id> <name>, its streamed argument
// pieces ride framed TCA <nbytes> (raw UTF-8, as RT), and TCD closes the call - the argument pieces
// concatenated are the call's valid JSON from there on. Unknown lines stay ignorable downstream (the python
// layer queues them; the daemon's pump journals them), so the protocol grows additively.
#pragma once

#include "deepseek41_parser.hpp"
#include "gemma4_parser.hpp"
#include "hy4flash_parser.hpp"
#include "inkling2_parser.hpp"
#include "mistral5_parser.hpp"
#include "museglimmer_parser.hpp"
#include "output_parser.hpp"
#include "qwen4_parser.hpp"

#include "basalt/program/utf8_tail.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::program::serve {
namespace tcall {

/// The T2 acceptance trace (LH_REPLY_TOOLS_TRACE): where the chain flavor -> tools -> parser -> feed
/// stands. The frames themselves print without it.
inline bool rt2_trace() {
    static const bool on = [] {
        const char* v = std::getenv("LH_REPLY_TOOLS_TRACE");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
}

enum class ToolFlavor {
    None,       // no parser: the reply rides raw text (the F3 split stays)
    Qwen4,      // by id: the control tokens' marks
    Qwen35,     // by text (the qwen family without the qwen4 protocol)
    Gemma4,
    Deepseek41,
    Hy4flash,
    Inkling2,
    Mistral5,   // by id: the [TOOL_CALLS]/[ARGS] marks
    Muse        // by id: the four framing tokens' marks
};

/// The flavor of a pack: the chat protocol's name wins, the pre-tokenizer implies Qwen4's, the architecture
/// decides the rest. (The is_qwen4_template render fallback is not needed for the catalog: every pack's meta
/// carries the pre-tokenizer name - checked in the T0 inventory.)
inline ToolFlavor resolve_tool_flavor(std::string_view proto, std::string_view pre, std::string_view arch) {
    if (proto == "qwen4" || pre == "qwen4") return ToolFlavor::Qwen4;
    if (arch == "qwen4exp" || arch == "qwen35" || arch == "qwen35moe") return ToolFlavor::Qwen35;
    if (arch == "gemma4") return ToolFlavor::Gemma4;
    if (arch == "deepseek41") return ToolFlavor::Deepseek41;
    if (arch == "hy4flash" || arch == "hy_v4_flash") return ToolFlavor::Hy4flash;
    if (arch == "inkling2") return ToolFlavor::Inkling2;
    if (arch == "mistral5") return ToolFlavor::Mistral5;
    if (arch == "museglimmer") return ToolFlavor::Muse;
    return ToolFlavor::None;
}

/// One flavor's parser behind feed-token/finish. `feed_token` takes the token's raw literal (special tokens
/// included) and its decoded text; the by-id flavors feed the Detokenizer's mark for a marked control token
/// (the same characters written as ordinary text stay text), everything else feeds the decoded text through
/// the incomplete-UTF-8 tail (only whole sequences reach the parser, so the frames carry whole sequences).
/// `state`, `buf_empty` and `pending_empty` are what the oracle's run reads to time a forced call's opening
/// (service.py: `parser.state`, `not parser.buf`, `not detok.pending()`); `fed` is the last text the parser
/// was given - a mark, or the token's whole characters (the run's `tail`).
struct ReplyParser {
    virtual ~ReplyParser() = default;
    virtual std::vector<Event> feed_token(bool special, std::string_view literal, std::string_view piece) = 0;
    virtual std::vector<Event> finish(bool capped) = 0;
    virtual std::string state() const = 0;
    virtual bool buf_empty() = 0;
    virtual bool pending_empty() const = 0;
    /// A dialect of messages: what finishes a header the model left open before a forced call's recipient
    /// (Muse-Glimmer's message_prefix); "" elsewhere.
    virtual std::string message_prefix() const = 0;
    std::string fed;
};

template <class P>
struct ReplyParserImpl : ReplyParser {
    P parser;
    std::map<std::string, std::string, std::less<>> marks;   // literal -> mark (by-id flavors)
    std::string pending;                                     // the incomplete UTF-8 tail

    ReplyParserImpl(std::map<std::string, std::string, std::less<>> m, bool thinking, const Json* tools)
        : parser(thinking, tools, true), marks(std::move(m)) {}

    std::string state() const override { return parser.state; }
    bool buf_empty() override {
        if constexpr (requires { parser.buf().empty(); }) return parser.buf().empty();   // OutputParser: its view
        else return parser.buf.empty();
    }
    bool pending_empty() const override { return pending.empty(); }
    std::string message_prefix() const override {
        if constexpr (requires { parser.message_prefix(); }) return parser.message_prefix();
        else return "";
    }

    std::vector<Event> drain_pending() {
        pending += "";   // (no-op; keeps the shape readable)
        const size_t take = complete_utf8_prefix(pending);
        if (!take) return {};
        const std::string part = pending.substr(0, take);
        pending.erase(0, take);
        fed += part;
        return parser.feed(part);
    }

    std::vector<Event> feed_token(bool special, std::string_view literal, std::string_view piece) override {
        (void) special;
        fed.clear();
        if (!marks.empty()) {
            if (const auto it = marks.find(literal); it != marks.end()) {
                fed = it->second;
                std::vector<Event> out = drain_pending();
                std::vector<Event> more = parser.feed(it->second);
                out.insert(out.end(), more.begin(), more.end());
                return out;
            }
        }
        pending += std::string(piece);
        return drain_pending();
    }

    std::vector<Event> finish(bool capped) override {
        std::vector<Event> out = drain_pending();
        std::vector<Event> more;
        if constexpr (requires { parser.finish(capped); }) more = parser.finish(capped);
        else more = parser.finish();
        out.insert(out.end(), more.begin(), more.end());
        return out;
    }
};

/// The parser of a flavor; `tools_json` is the MSG body's tools array (empty: none offered).
inline std::unique_ptr<ReplyParser> make_reply_parser(ToolFlavor flavor, bool thinking, const std::string& tools_json) {
    Json tools = Json::object();
    bool have_tools = false;
    if (!tools_json.empty()) {
        try {
            Json body = Json::parse(tools_json);
            if (body.is_array()) {
                // The request's tools ride the API shape (OpenAI's {"type": "function", "function": {...}}; the
                // flat named object for Anthropic's) - the parser's schemas want the flat named object, and the
                // oracle unwraps the wrapper the same way before the parser sees the list (frontend._tool_list).
                Json flat = Json::array();
                for (const auto& t : body) {
                    if (!t.is_object()) continue;
                    const Json fn = t.contains("type") && t["type"] == "function" && t.contains("function") &&
                                            t["function"].is_object()
                                        ? t["function"]
                                        : t;
                    if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty())
                        continue;
                    if (fn.contains("parameters") && !fn["parameters"].is_object()) continue;
                    flat.push_back(fn);
                }
                tools = std::move(flat);
                have_tools = !tools.empty();
            }
        } catch (...) {
            have_tools = false;
        }
    }
    const Json* tp = have_tools ? &tools : nullptr;
    switch (flavor) {
        case ToolFlavor::Qwen4:
            return std::make_unique<ReplyParserImpl<Qwen4Parser>>(
                std::map<std::string, std::string, std::less<>>{
                    {"<think>", qwen4_mark("<think>")},        {"</think>", qwen4_mark("</think>")},
                    {"<tool_call>", qwen4_mark("<tool_call>")}, {"</tool_call>", qwen4_mark("</tool_call>")}},
                thinking, tp);
        case ToolFlavor::Qwen35:
            return std::make_unique<ReplyParserImpl<OutputParser>>(std::map<std::string, std::string, std::less<>>{},
                                                                   thinking, tp);
        case ToolFlavor::Gemma4:
            return std::make_unique<ReplyParserImpl<Gemma4Parser>>(std::map<std::string, std::string, std::less<>>{},
                                                                   thinking, tp);
        case ToolFlavor::Deepseek41:
            return std::make_unique<ReplyParserImpl<DeepseekParser>>(std::map<std::string, std::string, std::less<>>{},
                                                                     thinking, tp);
        case ToolFlavor::Hy4flash:
            return std::make_unique<ReplyParserImpl<Hy4Parser>>(std::map<std::string, std::string, std::less<>>{},
                                                                thinking, tp);
        case ToolFlavor::Inkling2:
            return std::make_unique<ReplyParserImpl<Inkling2Parser>>(std::map<std::string, std::string, std::less<>>{},
                                                                     thinking, tp);
        case ToolFlavor::Mistral5:
            return std::make_unique<ReplyParserImpl<Mistral5Parser>>(
                std::map<std::string, std::string, std::less<>>{{"[TOOL_CALLS]", mistral_mark("call")},
                                                                {"[ARGS]", mistral_mark("args")}},
                thinking, tp);
        case ToolFlavor::Muse:
            return std::make_unique<ReplyParserImpl<GlimmerParser>>(
                std::map<std::string, std::string, std::less<>>{{"<|start|>", utf8_encode(0xF2602)},
                                                                {"<|message|>", utf8_encode(0xF2603)},
                                                                {"<|eom|>", utf8_encode(0xF2604)},
                                                                {"<|eot|>", utf8_encode(0xF2605)}},
                thinking, tp);
        case ToolFlavor::None: break;
    }
    return nullptr;
}

/// The event's protocol frame (RTT/RT stay F3's; TCS/TCA/TCD are T2's).
inline void print_reply_event(const Event& e) {
    if (e.kind == "reasoning") {
        std::printf("RTT %zu\n", e.text.size());
        if (!e.text.empty()) std::fwrite(e.text.data(), 1, e.text.size(), stdout);
    } else if (e.kind == "content") {
        std::printf("RT %zu\n", e.text.size());
        if (!e.text.empty()) std::fwrite(e.text.data(), 1, e.text.size(), stdout);
    } else if (e.kind == "tool_start") {
        if (e.call) std::printf("TCS %s %s\n", e.call->id.c_str(), e.call->name.c_str());
    } else if (e.kind == "tool_args") {
        std::printf("TCA %zu\n", e.text.size());
        if (!e.text.empty()) std::fwrite(e.text.data(), 1, e.text.size(), stdout);
    } else if (e.kind == "tool_call") {
        std::printf("TCD\n");
    }
}

}  // namespace tcall
}  // namespace basalt::program::serve
