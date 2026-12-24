// src/program/serve/qwen4_parser.hpp - the Qwen4 dialect's reply parser, ported 1:1 from the python oracle's
// serve/models/qwen4.py (F4): the by-id flavor. The reply reads by the control tokens' marks (the Detokenizer
// substitutes them for the `<think>`, `</think>`, `<tool_call>` and `</tool_call>` tokens): reasoning ends at
// the `</think>` token, a call opens at the `<tool_call>` token and ends at the next `</tool_call>` token, and
// the same characters written as ordinary text are text (a bare `<function=` too). A call token the model
// writes inside its thinking, at the start of a line and outside code, is a call too when the thinking ends on
// it (held until that is known). The events come out with each mark back as its tag's text.
#pragma once

#include "output_parser.hpp"

namespace basalt::program::serve {
namespace tcall {

/// The Detokenizer's marks of Qwen4's control tokens (U+F0E01, U+F0E02, U+F0E07, U+F0E08).
inline const std::string& qwen4_mark(const char* tag) {
    static const std::pair<const char*, uint32_t> kTable[] = {{"<think>", 0xF0E01},
                                                              {"</think>", 0xF0E02},
                                                              {"</tool_call>", 0xF0E07},
                                                              {"<tool_call>", 0xF0E08}};
    static const std::string kMarks[] = {utf8_encode(0xF0E01), utf8_encode(0xF0E02), utf8_encode(0xF0E07),
                                         utf8_encode(0xF0E08)};
    for (size_t i = 0; i < 4; ++i)
        if (std::string_view(kTable[i].first) == tag) return kMarks[i];
    static const std::string empty;
    return empty;
}

/// The oracle's _as_text: a string with each mark back as its tag's text - the raw marks, and their
/// \uXXXX-escaped form where a string piece was JSON-escaped with ensure_ascii.
inline std::string qwen4_as_text(std::string v) {
    static const std::pair<std::string, const char*> kRaw[] = {
        {qwen4_mark("<think>"), "<think>"},
        {qwen4_mark("</think>"), "</think>"},
        {qwen4_mark("</tool_call>"), "</tool_call>"},
        {qwen4_mark("<tool_call>"), "<tool_call>"},
    };
    std::string escaped[4];
    for (size_t i = 0; i < 4; ++i) escaped[i] = escape_str(kRaw[i].first, true);
    const bool ascii = std::all_of(v.begin(), v.end(), [](char c) { return (unsigned char) c < 0x80; });
    const bool has_u = v.find("\\u") != std::string::npos;
    if (ascii) {
        if (!has_u) return v;
        for (size_t i = 0; i < 4; ++i)
            if (!escaped[i].empty() && v.find(escaped[i]) != std::string::npos)
                for (size_t at; (at = v.find(escaped[i])) != std::string::npos;)
                    v.replace(at, escaped[i].size(), kRaw[i].second);
        return v;
    }
    if (!has_u) {
        for (size_t i = 0; i < 4; ++i)
            for (size_t at; (at = v.find(kRaw[i].first)) != std::string::npos;)
                v.replace(at, kRaw[i].first.size(), kRaw[i].second);
        return v;
    }
    for (size_t i = 0; i < 4; ++i) {
        for (size_t at; (at = v.find(kRaw[i].first)) != std::string::npos;)
            v.replace(at, kRaw[i].first.size(), kRaw[i].second);
        if (!escaped[i].empty())
            for (size_t at; (at = v.find(escaped[i])) != std::string::npos;)
                v.replace(at, escaped[i].size(), kRaw[i].second);
    }
    return v;
}

inline void qwen4_as_text_json(Json& v) {
    if (v.is_string()) {
        v = Json(qwen4_as_text(v.get<std::string>()));
        return;
    }
    if (v.is_array()) {
        for (auto& x : v) qwen4_as_text_json(x);
        return;
    }
    if (v.is_object()) {
        for (auto it = v.items().begin(); it != v.items().end(); ++it) {
            qwen4_as_text_json(it.value());
            const std::string key = qwen4_as_text(it.key());
            if (key != it.key()) {
                Json moved = it.value();
                v.erase(it.key());
                v[key] = std::move(moved);
            }
        }
    }
}

/// The event as the client reads it: a control token the reply holds as text (a `<tool_call>` inside the
/// thinking, a call that does not parse) is its tag's text.
inline Event qwen4_event_text(const Event& e) {
    Event out = e;
    if (out.call) {
        out.call = std::make_shared<ToolCall>(*out.call);
        out.call->name = qwen4_as_text(out.call->name);
        qwen4_as_text_json(out.call->arguments);
    }
    if (!out.text.empty()) out.text = qwen4_as_text(out.text);
    return out;
}

struct Qwen4Parser : OutputParser {
    bool holding = false;   // buf starts with a call of the thinking whose close has not arrived
    bool capped = false;    // the token cap ended the output: what would have followed a held call is unknown
    std::string orphan;

    Qwen4Parser(bool thinking = true, const Json* tools = nullptr, bool streaming = false)
        : OutputParser(thinking, tools, streaming) {
        trim_newlines = false;
        by_id = true;
        think_close = qwen4_mark("</think>");
        call_open = qwen4_mark("<tool_call>");
        call_close = qwen4_mark("</tool_call>");
        orphan = "\n</parameter>\n</function>\n" + call_close;
    }

    size_t hold(std::string_view text, std::vector<std::string> tags) override {
        if (has_schemas() && tags.size() == 1 && tags[0] == call_open) {
            // an orphan closing sequence after prose holds, too, until what follows settles it
            std::string_view stripped = text;
            while (!stripped.empty() && (stripped.back() == '\r' || stripped.back() == '\n')) stripped.remove_suffix(1);
            if (stripped.ends_with(orphan)) {
                return orphan.size() + (text.size() - stripped.size());
            }
            tags.push_back(orphan);
        }
        return hold_back(text, tags);
    }

    std::vector<Event> feed(std::string_view delta, bool final = false) override {
        std::string d(delta);
        if (!has_schemas() && d.find(call_open) != std::string::npos) {
            // No tools are offered: keep native call openers as plain text in the active channel.
            for (size_t at; (at = d.find(call_open)) != std::string::npos;)
                d.replace(at, call_open.size(), "<tool_call>");
        }
        if (holding && !final && d.find(call_close) == std::string::npos) {
            call_parts.push_back(d);
            return {};
        }
        holding = false;
        std::vector<Event> out = state == "reasoning" ? feed_thinking(d, final) : OutputParser::feed(d, final);
        for (Event& e : out) e = qwen4_event_text(e);
        return out;
    }

    std::vector<Event> finish(bool capped_now = false) override {
        capped = capped_now;
        if (has_schemas() && !in_code() && !think_open) {
            std::string stripped = buf();
            while (!stripped.empty() && (stripped.back() == '\r' || stripped.back() == '\n')) stripped.pop_back();
            if (state == "content" && stripped == orphan) {
                set_buf("");
            } else if (state == "call" && strip_py(buf()).empty() && scall == nullptr) {
                state = "content";
                set_buf("");
            }
        }
        std::vector<Event> out = OutputParser::finish(capped_now);
        for (Event& e : out) e = qwen4_event_text(e);
        return out;
    }

    /// The base parser's thinking, given a call only once what follows it says the thinking ends there.
    std::vector<Event> feed_thinking(std::string_view delta, bool final) {
        std::string text = buf() + std::string(delta);
        set_buf("");
        std::vector<Event> out;
        while (true) {
            const size_t at = text.find(call_open);
            const size_t end = text.find(think_close);
            if (at == std::string::npos || (end != std::string::npos && end < at)) {
                auto more = OutputParser::feed(text, final);
                out.insert(out.end(), more.begin(), more.end());
                return out;
            }
            auto more = OutputParser::feed(text.substr(0, at), false);
            out.insert(out.end(), more.begin(), more.end());
            text = text.substr(at);
            if (!strip_py(line).empty() || in_code()) {   // a mention: the base parser reads the tag as text
                more = OutputParser::feed(call_open, false);
                out.insert(out.end(), more.begin(), more.end());
                text = text.substr(call_open.size());
                continue;
            }
            size_t stop = 0;
            std::string rest = text;
            while (rest.starts_with(call_open)) {
                const size_t close = text.find(call_close, stop);
                if (close == std::string::npos) {
                    if (final) {   // cut inside a call: the base parser settles it
                        more = OutputParser::feed(text, true);
                        out.insert(out.end(), more.begin(), more.end());
                        return out;
                    }
                    set_buf(text);
                    holding = true;
                    return out;
                }
                stop = close + call_close.size();
                rest = strip_py(text.substr(stop));
            }
            if (rest.empty() && !final) {
                set_buf(text);
                return out;
            }
            if (rest.starts_with(think_close) || (rest.empty() && !capped)) {
                more = OutputParser::feed(text, final);
                out.insert(out.end(), more.begin(), more.end());
                return out;
            }
            out.push_back(reasoning_event(text.substr(0, stop)));
            text = text.substr(stop);
        }
    }
};

}  // namespace tcall
}  // namespace basalt::program::serve
