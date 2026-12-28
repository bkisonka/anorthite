// src/models/qwen35/serve/reply_flavor.cpp - the Qwen 3.5 dialect's architectures: the packs of these
// architectures speak the built-in Qwen35 dialect (the shared switch holds its rules), so the entry names
// the dialect and carries nothing else - the model's own directory owns the architecture names (the layering
// rule: shared code names no model). The shared dispatch answers a pack's meta with the built-in flavor
// through this entry.
#include "program/serve/reply_dispatch.hpp"

#include <vector>

namespace basalt::program::serve {
namespace {
using namespace tcall;   // the spec and the registry live there
}  // namespace

static std::vector<ReplyFlavorSpec> specs() {
    std::vector<ReplyFlavorSpec> s;
    for (const char * arch : {"qwen4exp", "qwen35", "qwen35moe"}) {
        ReplyFlavorSpec e;
        e.arch = arch;
        e.builtin = ToolFlavor::Qwen35;   // the rules stay the shared switch's
        s.push_back(std::move(e));
    }
    return s;
}
}  // namespace basalt::program::serve

namespace basalt::models { namespace qwen35 {
// the composition pulls this object through make_adapter: a static initializer in a static archive drops
// silently (found on the acceptance run - the daemon binary carried none of the parsers' symbols)
void register_reply_flavor() {
    for (basalt::program::serve::tcall::ReplyFlavorSpec & s : basalt::program::serve::specs())
        basalt::program::serve::tcall::register_reply_flavor(std::move(s));
}
} }  // namespace basalt::models::qwen35
