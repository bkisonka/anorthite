// src/models/hy4flash/serve/reply_flavor.cpp - the Hy4-flash reply flavor's registration: the reply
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
    s.arch = "hy4flash";
    s.make_parser = [](bool thinking, const nlohmann::ordered_json* tools) -> std::unique_ptr<ReplyParser> {
        return std::make_unique<ReplyParserImpl<Hy4Parser>>(std::map<std::string, std::string, std::less<>>{},
                                                            thinking, tools);
    };
    s.forced.reasoning_close = Hy4Tags().think_end;
    s.forced.call_newlines = 0;   // the template writes the answer and the calls with nothing between
    s.forced.opening = [](const std::string& name) {
        const Hy4Tags t;
        return t.calls + t.call + name;
    };
    s.chat.tool_shape = ToolShape::Flat;
    s.chat.kind = ChatDialect::Kind::Hy4flash;
    return s;
}
}  // namespace basalt::program::serve

namespace basalt::models { namespace hy4flash {
// the composition pulls this object through make_adapter: a static initializer in a static archive drops
// silently (found on the acceptance run - the daemon binary carried none of the parsers' symbols)
void register_reply_flavor() {
    basalt::program::serve::tcall::register_reply_flavor(basalt::program::serve::spec());
}
} }  // namespace basalt::models::hy4flash
