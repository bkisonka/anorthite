// src/models/deepseek41/serve/reply_flavor.cpp - the DeepSeek 4.1 reply flavor's registration: the reply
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
    s.arch = "deepseek41";
    s.make_parser = [](bool thinking, const nlohmann::ordered_json* tools) -> std::unique_ptr<ReplyParser> {
        return std::make_unique<ReplyParserImpl<DeepseekParser>>(std::map<std::string, std::string, std::less<>>{},
                                                                 thinking, tools);
    };
    s.forced.reasoning_close = "\n" + DeepseekParser::THINK_END;
    s.forced.forced_call_ends_reply = true;
    s.forced.nothink_lead = DeepseekParser::CALLS_GAP;
    s.forced.opening = [](const std::string& name) {
        return DeepseekParser::CALLS_START + "\n" + DeepseekParser::INVOKE_START + " name=\"" +
               (name.empty() ? std::string() : name + "\">\n");
    };
    s.chat.tool_shape = ToolShape::Flat;
    s.chat.kind = ChatDialect::Kind::Deepseek41;
    return s;
}
}  // namespace basalt::program::serve

namespace basalt::models { namespace deepseek41 {
// the composition pulls this object through make_adapter: a static initializer in a static archive drops
// silently (found on the acceptance run - the daemon binary carried none of the parsers' symbols)
void register_reply_flavor() {
    basalt::program::serve::tcall::register_reply_flavor(basalt::program::serve::spec());
}
} }  // namespace basalt::models::deepseek41
