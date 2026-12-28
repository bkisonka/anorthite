// src/program/serve/deepseek41_parser.hpp - the DeepSeek-V4.1 dialect's reply parser, ported 1:1 from the
// python oracle's serve/models/deepseek41.py (F4): optional `<think>` reasoning, the answer, then
// `<｜DSML｜ calls>` holding `<｜DSML｜ invoke name="N">` elements whose
// `<｜DSML｜ parameter name="P" string="true|false">` values are text or JSON.
#pragma once

#include "program/serve/output_parser.hpp"

namespace basalt::program::serve {
namespace tcall {

struct DeepseekParser {
    inline static const std::string THINK_END = "</think>";
    inline static const std::string THINK_START = "<think>";
    inline static const std::string CALLS_START = "<｜DSML｜ calls>";
    inline static const std::string CALLS_END = "</｜DSML｜ calls>";
    inline static const std::string INVOKE_START = "<｜DSML｜ invoke";
    inline static const std::string INVOKE_END = "</｜DSML｜ invoke>";
    inline static const std::string PARAM_START = "<｜DSML｜ parameter";
    inline static const std::string PARAM_END = "</｜DSML｜ parameter>";
    inline static const std::string CALLS_GAP = "\n\n";   // between the answer and the call block
    inline static const std::string INVOKE_PREFIX_DATA = INVOKE_START + " name=\"";
    inline static const std::string PARAM_PREFIX_DATA = PARAM_START + " name=\"";

    bool reasoned = false;
    std::vector<std::string> pending;   // a close with no reasoning before it: the reasoning may follow
    bool has_pending = false;
    std::string buf;
    bool tools_offered = false;
    bool stream_tools = true;
    std::string sub = "between";        // inside a call block: between | invoke | value | orphan
    std::shared_ptr<ToolCall> call;
    Json args = Json::object();
    bool first = true;
    std::string pname;
    bool pstring = true;
    std::vector<std::string> pvalue_parts;
    bool block_called = false;
    long call_counter = 0;

    DeepseekParser(bool thinking = true, const Json* tools = nullptr, bool streaming = true) {
        state = thinking ? "reasoning" : "content";
        tools_offered = tools != nullptr;
        stream_tools = streaming;
    }

    std::string state = "reasoning";

    std::string pvalue() const {
        std::string out;
        for (const std::string& p : pvalue_parts) out += p;
        return out;
    }

    void args_piece(std::vector<Event>& out, std::string_view piece) {
        if (!piece.empty() && stream_tools) {
            Event e;
            e.kind = "tool_args";
            e.text = std::string(piece);
            e.call = call;
            out.push_back(std::move(e));
        }
    }

    void end_call(std::vector<Event>& out) {
        args_piece(out, "}");
        auto final_call = std::make_shared<ToolCall>();
        final_call->id = call->id;
        final_call->name = call->name;
        final_call->arguments = args;
        Event e;
        e.kind = "tool_call";
        e.call = std::move(final_call);
        out.push_back(std::move(e));
        call = nullptr;
    }

    /// `^<｜DSML｜ invoke name="([^"]*)">` matched at s[0]: the name, or "" while it may still arrive, or the
    /// nullopt-ish "no match" when the head is something else. `partial`: the head is a prefix of the pattern.
    static int invoke_head(std::string_view s, std::string& name) {
        if (!s.starts_with(INVOKE_START)) {
            return INVOKE_START.starts_with(s) ? -1 : 0;   // -1: still arriving
        }
        std::string_view rest = s.substr(INVOKE_START.size());
        if (!rest.starts_with(" name=\"")) return std::string_view(" name=\"").starts_with(rest) ? -1 : 0;
        rest = rest.substr(std::string(" name=\"").size());
        const size_t q = rest.find('"');
        if (q == std::string_view::npos) return -1;
        name = std::string(rest.substr(0, q));
        rest = rest.substr(q + 1);
        return rest.starts_with(">") ? 1 : (std::string_view(">").starts_with(rest) ? -1 : 0);
    }

    /// `^<｜DSML｜ parameter name="([^"]*)" string="(true|false)">` at s[0]: 1 with name and the string flag,
    /// -1 while arriving, 0 when the head is something else.
    static int param_head(std::string_view s, std::string& name, bool& is_string) {
        if (!s.starts_with(PARAM_START)) return PARAM_START.starts_with(s) ? -1 : 0;
        std::string_view rest = s.substr(PARAM_START.size());
        if (!rest.starts_with(" name=\"")) return std::string_view(" name=\"").starts_with(rest) ? -1 : 0;
        rest = rest.substr(std::string(" name=\"").size());
        const size_t q = rest.find('"');
        if (q == std::string_view::npos) return -1;
        name = std::string(rest.substr(0, q));
        rest = rest.substr(q + 1);
        if (!rest.starts_with(" string=\"")) return std::string_view(" string=\"").starts_with(rest) ? -1 : 0;
        rest = rest.substr(std::string(" string=\"").size());
        if (rest.starts_with("true\">")) {
            is_string = true;
            return 1;
        }
        if (rest.starts_with("false\">")) {
            is_string = false;
            return 1;
        }
        return std::string_view("true\">").starts_with(rest) || std::string_view("false\">").starts_with(rest) ? -1 : 0;
    }

    /// A parameter value's raw text as its declared value (the oracle's _value: a string parameter stays
    /// text, any other JSON-decodes when it parses).
    static Json param_value(std::string_view text, bool is_string) {
        if (is_string) return Json(std::string(text));
        Json decoded;
        if (!json_loads(text, decoded)) return Json(std::string(text));
        return decoded;
    }

    bool reasoning_state(std::vector<Event>& out) {
        const std::string b = buf;
        if (b.empty()) return false;
        if (b.find('<') == std::string::npos && !b.ends_with('\n')) {
            reasoned = reasoned || !strip_py(b).empty();
            Event e;
            e.kind = "reasoning";
            e.text = b;
            out.push_back(std::move(e));
            buf.clear();
            return false;
        }
        const size_t end = b.find(THINK_END);
        const size_t calls = b.find(CALLS_START);
        if (end != std::string::npos && (calls == std::string::npos || end < calls)) {
            if (end) {
                Event e;
                e.kind = "reasoning";
                e.text = b.substr(0, end);
                out.push_back(std::move(e));
                reasoned = reasoned || !strip_py(b.substr(0, end)).empty();
            }
            if (!reasoned) has_pending = true;   // do not publish ambiguous text yet
            pending.clear();
            buf = b.substr(end + THINK_END.size());
            state = "content";
            return true;
        }
        if (calls != std::string::npos) {   // the thinking ran straight into the calls
            std::string text(rstrip_gap(b.substr(0, calls)));
            if (!text.empty()) {
                Event e;
                e.kind = "reasoning";
                e.text = text;
                out.push_back(std::move(e));
            }
            buf = b.substr(calls + CALLS_START.size());
            state = "call";
            sub = "between";
            block_called = false;
            return true;
        }
        const size_t keep = hold_back(b, {THINK_END, CALLS_GAP + CALLS_START, CALLS_START});
        if (b.size() > keep) {
            reasoned = reasoned || !strip_py(b.substr(0, b.size() - keep)).empty();
            Event e;
            e.kind = "reasoning";
            e.text = b.substr(0, b.size() - keep);
            out.push_back(std::move(e));
            buf = b.substr(b.size() - keep);
        }
        return false;
    }

    /// After a close with no reasoning before it, a second close settles the channel: the text between the
    /// two is the reasoning, and what follows is the answer. The characters around it decide.
    bool after_empty(std::vector<Event>& out) {
        const std::string b = buf;
        const size_t end = b.find(THINK_END);
        const size_t calls = b.find(CALLS_START);
        if (calls != std::string::npos && (end == std::string::npos || calls < end)) {
            std::string joined;
            for (const std::string& p : pending) joined += p;
            buf = joined + b;
            has_pending = false;
            pending.clear();
            return true;
        }
        if (end != std::string::npos) {
            std::string prefix;
            for (const std::string& p : pending) prefix += p;
            prefix += b.substr(0, end);
            const std::string rest = b.substr(end + THINK_END.size());
            // A quoted tag or a literal tag pair can be part of an answer about the format.
            const char pback = prefix.empty() ? 0 : prefix.back();
            if ((pback == '"' || pback == '\'' || pback == '`' || pback == ' ' || pback == '\t') && rest.empty())
                return false;
            const char r0 = rest.empty() ? 0 : rest[0];
            const bool quoted = (pback == '"' || pback == '\'' || pback == '`') &&
                                (r0 == '"' || r0 == '\'' || r0 == '`' || r0 == '.' || r0 == ',' || r0 == ';' ||
                                 r0 == ':' || r0 == '!' || r0 == '?' || r0 == ' ' || r0 == ')');
            const bool standalone = (pback == ' ' || pback == '\t') &&
                                    (r0 == ' ' || r0 == '\t' || r0 == '.' || r0 == ',' || r0 == ';' || r0 == ':' ||
                                     r0 == '!' || r0 == '?' || r0 == ')' || r0 == ']' || r0 == '"' || r0 == '\'' ||
                                     r0 == '`');
            if (quoted || standalone || THINK_START.empty() || prefix.find(THINK_START) != std::string::npos) {
                buf = prefix + b.substr(end);
            } else {
                if (!prefix.empty()) {
                    Event e;
                    e.kind = "reasoning";
                    e.text = prefix;
                    out.push_back(std::move(e));
                }
                buf = rest;
            }
            has_pending = false;
            pending.clear();
            return true;
        }
        const size_t keep = hold_back(b, {THINK_END, CALLS_GAP + CALLS_START, CALLS_START});
        if (b.size() > keep) {
            pending.push_back(b.substr(0, b.size() - keep));
            buf = b.substr(b.size() - keep);
        }
        return false;
    }

    bool content_state(std::vector<Event>& out) {
        if (has_pending) return after_empty(out);
        const std::string b = buf;
        if (b.empty()) return false;
        if (b.find('<') == std::string::npos && !b.ends_with('\n')) {
            Event e;
            e.kind = "content";
            e.text = b;
            out.push_back(std::move(e));
            buf.clear();
            return false;
        }
        const size_t calls = b.find(CALLS_START);
        if (calls != std::string::npos) {
            std::string text(b.substr(0, calls));
            while (!text.empty() && text.back() == '\n') text.pop_back();
            if (!text.empty()) {
                Event e;
                e.kind = "content";
                e.text = text;
                out.push_back(std::move(e));
            }
            buf = b.substr(calls + CALLS_START.size());
            state = "call";
            sub = "between";
            block_called = false;
            return true;
        }
        const size_t keep = hold_back(b, {CALLS_GAP + CALLS_START, CALLS_START});
        if (b.size() > keep) {
            Event e;
            e.kind = "content";
            e.text = b.substr(0, b.size() - keep);
            out.push_back(std::move(e));
            buf = b.substr(b.size() - keep);
        }
        return false;
    }

    bool call_state(std::vector<Event>& out) {
        if (sub == "value") {
            const std::string b = buf;
            if (b.find('<') == std::string::npos) {
                if (!b.empty()) {
                    pvalue_parts.push_back(b);
                    if (pstring && stream_tools) args_piece(out, escape_str(b, false));   // encode_basestring's body
                    buf.clear();
                }
                return false;
            }
            const size_t end = b.find(PARAM_END);
            if (end != std::string::npos) {
                const std::string text = b.substr(0, end);
                if (!text.empty()) pvalue_parts.push_back(text);
                const std::string value = pvalue();
                pvalue_parts.clear();
                args[pname] = param_value(value, pstring);
                if (stream_tools) {
                    if (pstring) args_piece(out, escape_str(text, false) + "\"");
                    else args_piece(out, dump_json_str(args[pname], false, false));   // _JSON_ENCODE
                }
                buf = b.substr(end + PARAM_END.size());
                sub = "invoke";
                return true;
            }
            const size_t keep = hold_back(b, {PARAM_END});
            const size_t cut = b.size() - keep;
            if (cut) {
                const std::string text = b.substr(0, cut);
                buf = b.substr(cut);
                pvalue_parts.push_back(text);
                if (pstring && stream_tools) args_piece(out, escape_str(text, false));
            }
            return false;
        }
        if (sub == "orphan") {
            const size_t end = buf.find(CALLS_END);
            if (end == std::string::npos) {
                const size_t keep = hold_back(buf, {CALLS_END});
                buf = keep ? buf.substr(buf.size() - keep) : "";
                return false;
            }
            buf = buf.substr(end + CALLS_END.size());
            state = "content";
            return true;
        }
        if (sub == "between") {
            const std::string s(strip_lgap(buf));
            if (s.starts_with(CALLS_END)) {
                buf = s.substr(CALLS_END.size());
                state = "content";
                return true;
            }
            // A parameter outside an invoke has no recipient. Never infer a tool from its arguments.
            if (tools_offered && !s.empty()) {
                if (s.starts_with(PARAM_PREFIX_DATA)) {
                    sub = "orphan";
                    return true;
                }
                if (PARAM_PREFIX_DATA.starts_with(s)) return false;
            }
            std::string name;
            const int mh = invoke_head(s, name);
            if (mh == 1) {
                call = std::make_shared<ToolCall>();
                call->id = "call_" + std::to_string(++call_counter);
                call->name = name;
                args = Json::object();
                first = true;
                sub = "invoke";
                block_called = true;
                buf = s.substr(INVOKE_START.size() + std::string(" name=\"").size() + name.size() + 2);
                if (stream_tools) {
                    Event e;
                    e.kind = "tool_start";
                    e.call = call;
                    out.push_back(std::move(e));
                }
                args_piece(out, "{");
                return true;
            }
            if (mh == -1) return false;
            if (!s.empty() && !(CALLS_END.starts_with(s) || INVOKE_PREFIX_DATA.starts_with(s) ||
                                (s.starts_with(INVOKE_PREFIX_DATA) && s.find('>') == std::string::npos &&
                                 s.find('\n') == std::string::npos))) {
                if (!block_called) {
                    Event e;
                    e.kind = "content";
                    e.text = CALLS_START;   // not a call block: the opener is text
                    out.push_back(std::move(e));
                } else {
                    buf = s;
                }
                state = "content";
                sub = "between";
                return true;
            }
            return false;
        }
        // invoke
        const std::string s(strip_lgap(buf));
        if (s.starts_with(INVOKE_END)) {
            buf = s.substr(INVOKE_END.size());
            sub = "between";
            end_call(out);
            return true;
        }
        std::string name;
        bool is_string = true;
        const int mh = param_head(s, name, is_string);
        if (mh == 1) {
            pname = name;
            pstring = is_string;
            pvalue_parts.clear();
            if (stream_tools)
                args_piece(out, (first ? std::string("") : std::string(",")) + "\"" + escape_str(name, false) +
                                    "\":");
            first = false;
            if (pstring) args_piece(out, "\"");
            buf = s.substr(PARAM_START.size() + std::string(" name=\"").size() + name.size() + 1 +
                           std::string(" string=\"").size() + (is_string ? 4 : 5) + 2);
            sub = "value";
            return true;
        }
        if (mh == -1) return false;
        if (s.empty() || INVOKE_END.starts_with(s) || PARAM_PREFIX_DATA.starts_with(s) ||
            (s.starts_with(PARAM_PREFIX_DATA) && s.find('>') == std::string::npos &&
             s.find('\n') == std::string::npos))
            return false;   // a tag still arriving
        // malformed tag or unexpected text inside an invoke: close streamed JSON (no tool_call) and recover
        args_piece(out, "}");
        call = nullptr;
        if (s.starts_with(CALLS_END) || CALLS_END.starts_with(s) || s.starts_with(INVOKE_START) ||
            INVOKE_START.starts_with(s)) {
            buf = s;
            sub = "between";
            return true;
        }
        state = "content";
        sub = "between";
        return true;
    }

    static std::string strip_lgap(std::string_view s) { return std::string(lstrip_py(s)); }

    std::vector<Event> feed(std::string_view delta) {
        // plain text rides through without touching the buffer (the oracle's fast path)
        if (buf.empty() && !delta.empty() && delta.find('<') == std::string_view::npos) {
            if (state == "call") {
                if (sub == "value") {
                    pvalue_parts.push_back(std::string(delta));
                    if (pstring && stream_tools) {
                        std::vector<Event> out;
                        args_piece(out, escape_str(delta, false));
                        return out;
                    }
                    return {};
                }
            } else if (!delta.empty() && delta.back() != '\n') {
                if (has_pending) {
                    pending.push_back(std::string(delta));
                    return {};
                }
                if (state == "reasoning") reasoned = reasoned || !strip_py(delta).empty();
                Event e;
                e.kind = state;
                e.text = std::string(delta);
                return {std::move(e)};
            }
        }
        buf += std::string(delta);
        std::vector<Event> out;
        while (true) {
            bool more = false;
            if (state == "reasoning") more = reasoning_state(out);
            else if (state == "content") more = content_state(out);
            else more = call_state(out);
            if (!more) return out;
        }
    }

    /// End of generation: flush what is held. A call cut off mid-way is closed without a "tool_call"; text
    /// that was only the start of a marker is text.
    std::vector<Event> finish() {
        std::vector<Event> out;
        if (has_pending) {
            std::string joined;
            for (const std::string& p : pending) joined += p;
            buf = joined + buf;
            has_pending = false;
            pending.clear();
        }
        if (state == "call") {
            if (call != nullptr) {
                if (sub == "value") {
                    if (!buf.empty()) pvalue_parts.push_back(buf);
                    if (stream_tools) {
                        if (pstring) args_piece(out, escape_str(buf, false) + "\"");
                        else args_piece(out, dump_json_str(Json(pvalue()), true, false));   // json.dumps(text)
                    }
                    pvalue_parts.clear();
                }
                args_piece(out, "}");
                call = nullptr;
            } else if (!block_called && sub != "orphan") {
                Event e;
                e.kind = "content";
                e.text = CALLS_START + buf;
                out.push_back(std::move(e));
            }
        } else if (!buf.empty()) {
            Event e;
            e.kind = state == "reasoning" ? "reasoning" : "content";
            e.text = buf;
            out.push_back(std::move(e));
        }
        buf.clear();
        return out;
    }
};

}  // namespace tcall
}  // namespace basalt::program::serve
