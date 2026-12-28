// src/program/serve/forced_call.hpp - tool_choice's forced call, by flavor: the text that opens the call the
// reply must make (the oracle dialects' forced_opening), the point of the reply it goes in at, and the pieces
// the pass that stopped there goes on with (Service._continuation's forced-call branches). There is no grammar:
// the opening is written for the model, which can only go on with the call.
#pragma once

#include "reply_tools.hpp"
#include "tool_calls.hpp"

#include <string>
#include <vector>

namespace basalt::program::serve {
namespace tcall {

/// The oracle dialect's rules of a forced call.
struct ForcedDialect {
    std::string nothink_lead;              // text between a no-thinking prompt and a forced call's opening
    std::string reasoning_close;           // closes a thinking the model left open
    int call_newlines = 2;                 // newlines the model writes between its thinking and a call
    bool thinks_in_blocks = false;         // its thinking is a block of its reply
    bool closes_message_for_call = false;  // a reply of messages: a forced call after an open text message closes it first
    bool forced_call_ends_reply = false;   // a named tool_choice ends the reply after its one call
    ForcedOpening opening = default_forced_opening;   // the call's opening for a tool's name ("" = any tool)
};

/// json.dumps(text, ensure_ascii=False): the oracle spells a tool's name with it inside a dialect's opening.
inline std::string dumps_text(const std::string& text) {
    std::string out;
    dump_json(Json(text), false, false, out);
    return out;
}


/// The reply reached, behind a token, the point a forced call's opening goes in at: the thinking is over and the
/// model began no call (the oracle's `opens` after a token). `state0`: the parser's state before the token.
inline bool forced_open_point(const ForcedDialect& d, const std::string& state0, const std::string& state,
                              bool buf_empty, bool pending_empty) {
    if (!buf_empty || !pending_empty) return false;
    return state == "content" || (d.thinks_in_blocks && state0 == "reasoning" && state == "between");
}

/// The reply's end token came where a forced call's opening still goes in (the oracle's `opens` on an end token).
inline bool forced_open_at_end(const ForcedDialect& d, const std::string& state, bool buf_empty, bool pending_empty) {
    if (!pending_empty) return false;
    if (d.thinks_in_blocks && buf_empty && (state == "between" || state == "content")) return true;
    return d.closes_message_for_call && ((state == "content" && buf_empty) || state == "header");   // a header may be cut short
}

/// The tools' names as the oracle's list spells them (forced_call's `t.get("name")`): the wrapper's function where
/// the list keeps the wire's wrappers, the tool's own name where the dialect's list is flat ("" where there is none).
inline std::vector<std::string> offered_tool_names(const nlohmann::ordered_json& tools) {
    std::vector<std::string> names;
    if (!tools.is_array()) return names;
    for (const nlohmann::ordered_json& t : tools) {
        const nlohmann::ordered_json& fn = t.is_object() && t.contains("type") && t["type"] == "function" &&
                                                   t.contains("function")
                                               ? t["function"] : t;
        names.push_back(fn.is_object() && fn.contains("name") && fn["name"].is_string() ? fn["name"].get<std::string>()
                                                                                        : "");
    }
    return names;
}

/// What a request's tool_choice does to its prepared chat (the oracle's forced_call over the tools
/// openai_to_messages made, then the tail its prepare puts behind a no-thinking prompt).
struct ToolChoice {
    bool none = false;          // "none": the prompt offers no tools
    std::string force;          // the opening of the call the reply must make ("" = the choice forces nothing)
    bool one_call = false;      // a named choice on a dialect whose forced call ends the reply
    std::string tail;           // what goes behind the prompt: the opening, where thinking is off
    bool flavor_known = true;   // a flavor no reply parser knows cannot take the opening inside a thinking reply
};

/// `tools` (the dialect's list; emptied by "none") is changed in place. `thinking`: the request's kwargs leave
/// thinking on. Throws the oracle's refusal for a choice it does not take.
inline ToolChoice apply_tool_choice(const nlohmann::ordered_json& tool_choice, nlohmann::ordered_json& tools,
                                    const ForcedDialect& fd, bool thinking, bool flavor_known) {
    ToolChoice out;
    const std::vector<std::string> names = offered_tool_names(tools);
    const auto [offered, opening] = forced_call_of(tool_choice, names, &fd.opening);
    if (!offered) {   // "none": no tools in the prompt, none for the reply's parser
        tools = nlohmann::ordered_json::array();
        out.none = true;
        return out;
    }
    if (opening.empty()) return out;   // "auto"
    out.force = opening;
    std::string_view stripped = opening;
    while (!stripped.empty() && (unsigned char) stripped.back() <= ' ') stripped.remove_suffix(1);
    out.one_call = fd.forced_call_ends_reply && stripped.ends_with(">");   // a named choice
    if (!thinking) out.tail = fd.nothink_lead + opening;   // the oracle's prepare: the prompt ends with the opening
    else if (!flavor_known) {   // nowhere inside a thinking reply to put it: the choice forces nothing
        out = ToolChoice{};
        out.flavor_known = false;
    }
    return out;
}

/// What the pass that stopped for a forced call goes on with: pieces of text, each tokenized on its own (the
/// oracle encodes its lists piece by piece). `close_parts` of the first ones close what the reply left open.
struct ForcedContinuation {
    std::vector<std::string> parts;
    size_t close_parts = 0;
};

/// The oracle's Service._continuation with a forced call pending. `ended_thinking`: the turn ended inside the
/// thinking - it closes, then the opening goes in; else the thinking closed itself (or the turn ended behind
/// it): a block the reply left open closes first, or the blank lines a call follows go in. `state` and
/// `message_prefix`: where the reply's parser stands; `tail`: the last characters it was fed; `force`: the
/// opening. (The room the opening leaves is judged by the caller, on its tokens.)
inline ForcedContinuation forced_continuation(const ForcedDialect& d, bool ended_thinking, const std::string& state,
                                              const std::string& message_prefix, const std::string& tail,
                                              const std::string& force) {
    ForcedContinuation c;
    const bool messages = d.thinks_in_blocks || d.closes_message_for_call;
    if (ended_thinking) {
        if (messages) {
            c.parts = {d.reasoning_close, force};
            c.close_parts = 1;
        } else {
            c.parts = {d.reasoning_close + force};
        }
    } else if (messages && state == "content") {
        // the thinking closed itself: an open block closes before the call
        c.parts = {d.reasoning_close, force};
        c.close_parts = 1;
    } else if (d.closes_message_for_call && state == "header") {
        if (!message_prefix.empty()) {
            c.parts.push_back(message_prefix);
            c.close_parts = 1;
        }
        c.parts.push_back(force);
    } else {
        // the blank line(s) the template puts before a call, less the ones already written
        size_t written = 0;
        while (written < tail.size() && tail[tail.size() - 1 - written] == '\n') ++written;
        const int want = d.call_newlines - (int) written;
        std::string text;
        if (want > 0) text.assign((size_t) want, '\n');
        c.parts = {text + force};
    }
    return c;
}

}  // namespace tcall
}  // namespace basalt::program::serve
