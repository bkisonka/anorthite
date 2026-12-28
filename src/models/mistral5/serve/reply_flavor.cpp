// src/models/mistral5/serve/reply_flavor.cpp - the Mistral 5 reply flavor's registration: the reply
// parser, the forced call's rules and the render's fields - the model's own directory carries the names (the
// layering rule: shared code names no model). The shared dispatch answers a pack's meta with this spec.
#include "reply_parser.hpp"

#include "program/serve/reply_dispatch.hpp"

#include <map>

namespace basalt::program::serve {
namespace {
using namespace tcall;   // the spec, the registry and the parser live there
}  // namespace

static ReplyFlavorSpec spec() {
    ReplyFlavorSpec s;
    s.arch = "mistral5";
    s.make_parser = [](bool thinking, const nlohmann::ordered_json* tools) -> std::unique_ptr<ReplyParser> {
        return std::make_unique<ReplyParserImpl<Mistral5Parser>>(
            std::map<std::string, std::string, std::less<>>{{"[TOOL_CALLS]", mistral_mark("call")},
                                                            {"[ARGS]", mistral_mark("args")}},
            thinking, tools);
    };
    s.forced.reasoning_close = "[/THINK]";
    s.forced.call_newlines = 0;
    s.forced.opening = [](const std::string& name) {
        return std::string("[TOOL_CALLS]") + (name.empty() ? std::string() : name + "[ARGS]");
    };
    s.chat.tool_shape = ToolShape::Flat;
    s.chat.late_system = true;
    s.chat.kind = ChatDialect::Kind::Mistral5;
    return s;
}
}  // namespace basalt::program::serve

namespace basalt::models { namespace mistral5 {
// the composition pulls this object through make_adapter: a static initializer in a static archive drops
// silently (found on the acceptance run - the daemon binary carried none of the parsers' symbols)
void register_reply_flavor() {
    basalt::program::serve::tcall::register_reply_flavor(basalt::program::serve::spec());
}
} }  // namespace basalt::models::mistral5
