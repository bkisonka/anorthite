// src/program/serve/reply_dispatch.hpp - the reply flavors' dispatch: the built-in flavors' switches
// (qwen4/qwen35/gemma4/muse - the names this shared header may hold) and the registry of flavors a
// model's serve unit registers. A registered flavor's parser, its forced call's rules and its render
// fields live in the model's own directory (the layering rule: shared code names no model) - the
// registry answers a pack's meta (the chat protocol's name, the pre-tokenizer, the architecture)
// with the spec that model's unit registered.
#pragma once

#include "reply_tools.hpp"
#include "forced_call.hpp"
#include "chat_render.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::program::serve {
namespace tcall {

/// A flavor a model's serve unit registers: the parser's factory, the forced call's rules, the
/// render's dialect fields and the effort/template-kwargs behaviors - everything the shared
/// switches below do for the built-in flavors. The names live in the model's own directory (the
/// layering rule: shared code names no model).
struct ReplyFlavorSpec {
    std::function<std::unique_ptr<ReplyParser>(bool thinking, const nlohmann::ordered_json * tools)> make_parser;
    ForcedDialect forced;                        // the forced call's rules (forced_dialect_of's case)
    ChatDialect chat;                            // the render's dialect fields (chat_dialect_of's case)
    // the oracle's Dialect.effort_level / Dialect.template_kwargs for this dialect ("" = the built-in
    // Base behavior, which passes levels through and renames preserve_reasoning)
    std::function<nlohmann::ordered_json(const nlohmann::ordered_json &)> effort_level;
    std::function<void(nlohmann::ordered_json &)> template_kwargs;
    std::string arch;                            // the architecture the flavor answers to ("" = never)
    std::string proto;                           // the chat_protocol's name ("" = never)
    std::string pre;                             // the pre-tokenizer's name ("" = never)
    // a registered entry may name a built-in dialect: the model's directory owns the architectures,
    // the shared switch keeps the dialect's rules (the entry's other fields stay empty then)
    ToolFlavor builtin = ToolFlavor::None;
};

inline std::vector<ReplyFlavorSpec> & reply_flavor_registry() {
    static std::vector<ReplyFlavorSpec> r;
    return r;
}

inline void register_reply_flavor(ReplyFlavorSpec s) { reply_flavor_registry().push_back(std::move(s)); }

/// The registered flavor for a pack's meta: the architecture decides, the chat protocol's name and
/// the pre-tokenizer win over it (the same precedence resolve_tool_flavor spells for the built-ins).
inline const ReplyFlavorSpec * registered_reply_flavor(std::string_view proto, std::string_view pre,
                                                       std::string_view arch) {
    for (const ReplyFlavorSpec & s : reply_flavor_registry())
        if ((!s.arch.empty() && s.arch == arch) || (!s.proto.empty() && s.proto == proto) ||
            (!s.pre.empty() && s.pre == pre))
            return &s;
    return nullptr;
}

/// The flavor of a pack: a registered flavor wins (the model's own serve unit answered for its
/// architecture; a registered entry naming a built-in dialect routes there), the built-in flavors'
/// rules decide the rest. The architecture names of a model's packs live in the model's directory.
inline ToolFlavor resolve_tool_flavor(std::string_view proto, std::string_view pre, std::string_view arch) {
    if (const ReplyFlavorSpec * s = registered_reply_flavor(proto, pre, arch))
        return s->builtin != ToolFlavor::None ? s->builtin : ToolFlavor::Registered;
    if (proto == "qwen4" || pre == "qwen4") return ToolFlavor::Qwen4;
    if (arch == "gemma4") return ToolFlavor::Gemma4;
    if (arch == "museglimmer") return ToolFlavor::Muse;
    return ToolFlavor::None;
}

/// The parser of a flavor; `tools_json` is the MSG body's tools array (empty: none offered). The
/// tools ride the API shape (OpenAI's {"type": "function", "function": {...}}; the flat named object
/// for Anthropic's) - the parser's schemas want the flat named object, and the oracle unwraps the
/// wrapper the same way before the parser sees the list (frontend._tool_list).
inline std::unique_ptr<ReplyParser> make_reply_parser(ToolFlavor flavor, bool thinking,
                                                      const std::string & tools_json,
                                                      const ReplyFlavorSpec * spec = nullptr) {
    Json tools = Json::object();
    bool have_tools = false;
    if (!tools_json.empty()) {
        try {
            Json body = Json::parse(tools_json);
            if (body.is_array()) {
                Json flat = Json::array();
                for (const auto & t : body) {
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
    const Json * tp = have_tools ? &tools : nullptr;
    if (flavor == ToolFlavor::Registered && spec != nullptr && spec->make_parser) return spec->make_parser(thinking, tp);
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
        case ToolFlavor::Muse:
            return std::make_unique<ReplyParserImpl<GlimmerParser>>(
                std::map<std::string, std::string, std::less<>>{{"<|start|>", utf8_encode(0xF2602)},
                                                                {"<|message|>", utf8_encode(0xF2603)},
                                                                {"<|eom|>", utf8_encode(0xF2604)},
                                                                {"<|eot|>", utf8_encode(0xF2605)}},
                thinking, tp);
        case ToolFlavor::Registered:
        case ToolFlavor::None: break;   // a registered flavor with no spec, or no parser: raw text
    }
    return nullptr;
}

/// The forced call's rules of a flavor; a registered flavor's rules come from its spec.
inline ForcedDialect forced_dialect_of(ToolFlavor flavor, const ReplyFlavorSpec * spec = nullptr) {
    if (flavor == ToolFlavor::Registered && spec != nullptr) return spec->forced;
    ForcedDialect d;
    switch (flavor) {
        case ToolFlavor::Qwen35:
            d.reasoning_close = "\n</think>\n\n";
            break;
        case ToolFlavor::Qwen4:
            d.reasoning_close = "</think>";
            break;
        case ToolFlavor::Gemma4:
            d.reasoning_close = Gemma4Parser::CLOSE;
            d.call_newlines = 0;   // a call follows the thinking's close or the answer directly
            d.opening = [](const std::string & name) {
                return Gemma4Parser::CALL + "call:" + (name.empty() ? std::string() : name + "{");
            };
            break;
        case ToolFlavor::Muse:
            d.reasoning_close = GlimmerParser::EOM + GlimmerParser::START + GlimmerParser::ROLE;
            d.call_newlines = 0;
            d.closes_message_for_call = true;   // a call is a message of its own: the open one ends first
            d.opening = [](const std::string & name) {
                if (name.empty()) return std::string(" to=");   // after a `<|start|>assistant`: the message's header
                return " to=" + name + GlimmerParser::MESSAGE + GlimmerParser::CALLS + "\n<atem:invoke name=\"" + name +
                       "\">\n";
            };
            break;
        case ToolFlavor::Registered:
        case ToolFlavor::None: break;   // the rules a registered spec carries, or no opening
    }
    return d;
}

}  // namespace tcall
}  // namespace basalt::program::serve
