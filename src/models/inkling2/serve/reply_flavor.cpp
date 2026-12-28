// src/models/inkling2/serve/reply_flavor.cpp - the Inkling 2 reply flavor's registration: the reply
// parser, the forced call's rules, the effort rules and the render's fields - the model's own directory
// carries the names (the layering rule: shared code names no model). The shared dispatch answers a pack's
// meta with this spec.
#include "reply_parser.hpp"

#include "program/serve/reply_dispatch.hpp"

#include <algorithm>
#include <map>

namespace basalt::program::serve {
namespace {
using namespace tcall;   // the spec, the registry and the parser live there
}  // namespace

static ReplyFlavorSpec spec() {
    ReplyFlavorSpec s;
    s.arch = "inkling2";
    s.make_parser = [](bool thinking, const nlohmann::ordered_json* tools) -> std::unique_ptr<ReplyParser> {
        return std::make_unique<ReplyParserImpl<Inkling2Parser>>(std::map<std::string, std::string, std::less<>>{},
                                                                 thinking, tools);
    };
    s.forced.reasoning_close = Inkling2Parser::END;   // a thinking block closes with its own end
    s.forced.call_newlines = 0;
    s.forced.thinks_in_blocks = true;
    s.forced.opening = [](const std::string& name) {
        if (name.empty()) return Inkling2Parser::HEADER;
        return Inkling2Parser::HEADER + name + Inkling2Parser::TOOL_JSON + "{\"name\":" + dumps_text(name) +
               ",\"args\":";
    };
    s.chat.tool_shape = ToolShape::Flat;
    s.chat.minimal_effort = true;
    s.chat.kind = ChatDialect::Kind::Base;   // the render fields and the effort rules ride the hooks below
    s.chat.effort_level_hook = [](const nlohmann::ordered_json& level) -> nlohmann::ordered_json {
        if (level.is_number_integer() && !level.is_boolean()) {
            const long long n = level.get<long long>();
            return std::min(n / 100.0, 0.99);   // that many hundredths, at most 0.99
        }
        return level;
    };
    s.chat.template_kwargs_hook = [](nlohmann::ordered_json& out) {
        const bool off = out.contains("enable_thinking") && out["enable_thinking"] == false;
        out.erase("enable_thinking");
        if (off) out["reasoning_effort"] = "none";
        out.erase("preserve_reasoning");    // the template keeps every message's reasoning_content
    };
    return s;
}
}  // namespace basalt::program::serve

namespace basalt::models { namespace inkling2 {
// the composition pulls this object through make_adapter: a static initializer in a static archive drops
// silently (found on the acceptance run - the daemon binary carried none of the parsers' symbols)
void register_reply_flavor() {
    basalt::program::serve::tcall::register_reply_flavor(basalt::program::serve::spec());
}
} }  // namespace basalt::models::inkling2
