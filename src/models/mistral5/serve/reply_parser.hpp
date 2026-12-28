// src/program/serve/mistral5_parser.hpp - the Mistral 5 dialect's reply parser, ported 1:1 from the python
// oracle's serve/models/mistral5.py (F4): `[THINK]` reasoning the model opens itself, calls written
// `[TOOL_CALLS]NAME[ARGS]{json}` up to the next call. The `marked` flavor reads the Detokenizer's marks for
// [TOOL_CALLS]/[ARGS] (the same characters written as text are the arguments' own text).
#pragma once

#include "program/serve/output_parser.hpp"

namespace basalt::program::serve {
namespace tcall {

inline const std::string& mistral_mark(const char* which) {
    static const std::string call = utf8_encode(0xF2700);
    static const std::string args = utf8_encode(0xF2701);
    return which[0] == 'c' ? call : args;
}

/// The marks back as the tags' text (the oracle's _unmark).
inline std::string mistral_unmark(std::string_view text) {
    std::string out(text);
    for (size_t at; (at = out.find(mistral_mark("call"))) != std::string::npos;)
        out.replace(at, mistral_mark("call").size(), "[TOOL_CALLS]");
    for (size_t at; (at = out.find(mistral_mark("args"))) != std::string::npos;)
        out.replace(at, mistral_mark("args").size(), "[ARGS]");
    return out;
}

/// Whether the marked text holds `CALL_MARK\s*[\w.-]+\s*ARGS_MARK` (the oracle's _EMBEDDED_CALL, compiled over
/// the Detokenizer's marks and so searched in BOTH flavors - the literal tags are never the search key): a
/// missing quote can swallow another call header and accidentally form valid JSON - the whole span stays text
/// then. The scan walks codepoints (the marks are not \w and would otherwise join the name), the name class is
/// re's \w plus dot and dash.
inline bool mistral_embedded_call(std::string_view marked) {
    const std::string& call_mark = mistral_mark("call");
    const std::string& args_mark = mistral_mark("args");
    for (size_t i = marked.find(call_mark); i != std::string_view::npos;
         i = marked.find(call_mark, i + 1)) {
        size_t p = i + call_mark.size();
        while (p < marked.size()) {                       // \s*
            size_t q = p;
            if (!isspace_py(utf8_next(marked, q))) break;
            p = q;
        }
        bool any = false;                                 // [\w.-]+
        while (p < marked.size()) {
            size_t q = p;
            const uint32_t cp = utf8_next(marked, q);
            if (!((is_word_py(cp) && cp != 0xF2700 && cp != 0xF2701) || cp == '.' || cp == '-')) break;
            any = true;
            p = q;
        }
        if (!any) continue;
        while (p < marked.size()) {                       // \s*
            size_t q = p;
            if (!isspace_py(utf8_next(marked, q))) break;
            p = q;
        }
        if (marked.compare(p, args_mark.size(), args_mark) == 0) return true;
    }
    return false;
}

/// json.loads with the oracle's _finite_number hooks: non-finite numbers (Infinity, NaN, an overflowing
/// exponent) raise, the call falls back to its text.
inline bool mistral_json_finite(const Json& v) {
    switch (v.type()) {
        case Json::value_t::number_float:
            if (!std::isfinite(v.get<double>())) return false;
            break;
        case Json::value_t::array:
            for (const auto& x : v)
                if (!mistral_json_finite(x)) return false;
            break;
        case Json::value_t::object:
            for (const auto& it : v.items())
                if (!mistral_json_finite(it.value())) return false;
            break;
        default: break;
    }
    return true;
}

struct Mistral5Parser {
    std::string state = "content";
    std::string buf;
    std::string opener, separator;   // the call's tags: the literals, or the Detokenizer's marks
    bool stream_tools = true;
    std::shared_ptr<ToolCall> call;
    bool name_done = false;
    std::vector<std::string> args;
    bool in_str = false;             // inside a JSON string of the call's arguments: its text is data, never a marker
    bool esc = false;
    bool lead = true;                // nothing of the answer written yet: leading newlines are format
    long call_counter = 0;

    Mistral5Parser(bool thinking = true, const Json* tools = nullptr, bool streaming = true, bool marked = false) {
        (void) thinking;   // the model opens its thinking itself: the parser starts in content either way
        (void) tools;      // the parser ignores the tools list, as the oracle does
        stream_tools = streaming;
        opener = marked ? mistral_mark("call") : std::string("[TOOL_CALLS]");
        separator = marked ? mistral_mark("args") : std::string("[ARGS]");
    }

    void emit(std::vector<Event>& out, std::string_view kind, std::string text) {
        if (text.empty()) return;
        if (kind == "content" && lead) {
            size_t i = 0;
            while (i < text.size() && text[i] == '\n') ++i;
            text.erase(0, i);
            if (text.empty()) return;
            lead = false;
        }
        Event e;
        e.kind = std::string(kind);
        e.text = mistral_unmark(text);
        out.push_back(std::move(e));
    }

    /// The call in flight ends here. `cut`: the token cap ended the output inside it, and a call that is not
    /// whole is dropped.
    void end_call(std::vector<Event>& out, bool cut = false) {
        std::string marked_str(strip_py(join_args()));
        const std::string raw = mistral_unmark(marked_str);
        Json parsed;
        if (json_loads(raw, parsed) && parsed.is_object() && mistral_json_finite(parsed) &&
            !mistral_embedded_call(marked_str)) {
            call->id = "call_" + std::to_string(++call_counter);   // the id first seen with this call's events
            if (stream_tools) {
                Event e;
                e.kind = "tool_start";
                e.call = call;
                out.push_back(std::move(e));
                Event a;
                a.kind = "tool_args";
                a.text = raw;
                a.call = call;
                out.push_back(std::move(a));
            }
            auto final_call = std::make_shared<ToolCall>();
            final_call->id = call->id;
            final_call->name = call->name;
            final_call->arguments = std::move(parsed);
            Event e;
            e.kind = "tool_call";
            e.call = std::move(final_call);
            out.push_back(std::move(e));
        } else if (!cut) {   // arguments that do not parse: the text as the model wrote it
            emit(out, "content", std::string("[TOOL_CALLS]") + call->name + "[ARGS]" + raw);
        }
        call = nullptr;
        name_done = false;
        args.clear();
        in_str = esc = false;
    }

    std::string join_args() const {
        std::string out;
        for (const std::string& a : args) out += a;
        return out;
    }

    /// Where the next call starts in a call's arguments: the first [TOOL_CALLS] outside a JSON string (-1:
    /// none). The same characters inside a string are the arguments' own text. Keeps the string state across
    /// calls for the text it has passed.
    long next_call(std::string_view b) {
        bool s = in_str, e = esc;
        for (size_t i = 0; i < b.size(); ++i) {
            const char c = b[i];
            if (s) {
                if (e) e = false;
                else if (c == '\\') e = true;
                else if (c == '"') s = false;
            } else if (c == '"') {
                s = true;
            } else if (c == opener[0] && b.compare(i, opener.size(), opener) == 0) {
                in_str = false;
                esc = false;
                return (long) i;
            }
        }
        in_str = s;
        esc = e;
        return -1;
    }

    bool step(std::vector<Event>& out) {
        if (buf.empty()) return false;
        if (state == "reasoning") {
            const size_t end = buf.find("[/THINK]");
            if (end != std::string::npos) {
                emit(out, "reasoning", buf.substr(0, end));
                buf.erase(0, end + std::string("[/THINK]").size());
                state = "content";
                return true;
            }
            const size_t keep = hold_back(buf, {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"});
            emit(out, "reasoning", buf.substr(0, buf.size() - keep));
            buf.erase(0, buf.size() - keep);
            return false;
        }
        if (state == "content") {
            const size_t think = buf.find("[THINK]");
            const size_t call_at = buf.find(opener);
            if (think != std::string::npos && (call_at == std::string::npos || think < call_at)) {
                emit(out, "content", buf.substr(0, think));
                buf.erase(0, think + std::string("[THINK]").size());
                state = "reasoning";
                return true;
            }
            if (call_at != std::string::npos) {
                emit(out, "content", lead ? std::string(rstrip_newlines(buf.substr(0, call_at)))
                                           : std::string(buf.substr(0, call_at)));
                buf.erase(0, call_at + opener.size());
                state = "call";
                return true;
            }
            const size_t keep = hold_back(buf, {"[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"});
            emit(out, "content", buf.substr(0, buf.size() - keep));
            buf.erase(0, buf.size() - keep);
            return false;
        }
        // a call: its name up to [ARGS], then the arguments up to the next call
        if (!name_done) {
            const size_t at = buf.find(separator);
            if (at == std::string::npos) return false;
            call = std::make_shared<ToolCall>();
            call->name = mistral_unmark(strip_py(buf.substr(0, at)));
            name_done = true;
            buf.erase(0, at + separator.size());
            return true;
        }
        const long nxt = next_call(buf);
        std::string piece = nxt >= 0 ? buf.substr(0, (size_t) nxt)
                                     : buf.substr(0, buf.size() - hold_back(buf, {opener, "</s>"}));
        if (!piece.empty()) args.push_back(piece);
        buf.erase(0, piece.size());
        if (nxt >= 0) {
            end_call(out);
            buf.erase(0, opener.size());
            return true;
        }
        return false;
    }

    static std::string rstrip_newlines(std::string_view s) {
        std::string out(s);
        while (!out.empty() && out.back() == '\n') out.pop_back();
        return out;
    }

    std::vector<Event> feed(std::string_view delta) {
        buf += std::string(delta);
        std::vector<Event> out;
        while (step(out)) {}
        return out;
    }

    /// End of generation. `capped`: the token cap ended the output, so a call it cut is dropped, not sent as
    /// text.
    std::vector<Event> finish(bool capped = false) {
        std::vector<Event> out;
        while (step(out)) {}
        if (state == "call") {
            if (name_done) {
                args.push_back(buf);
                end_call(out, capped);
            } else if (!capped) {
                emit(out, "content", std::string("[TOOL_CALLS]") + buf);
            }
            buf.clear();
            state = "content";
        }
        if (!buf.empty()) {
            emit(out, state == "call" ? "content" : state, buf);
            buf.clear();
        }
        return out;
    }
};

}  // namespace tcall
}  // namespace basalt::program::serve
