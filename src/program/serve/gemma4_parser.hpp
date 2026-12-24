// src/program/serve/gemma4_parser.hpp - the Gemma 4 dialect's reply parser, ported 1:1 from the python
// oracle's serve/models/gemma4.py (F4): optional `<|channel>thought\n...<channel|>` reasoning, the answer,
// then calls `<|tool_call>call:NAME{key:<|"|>value<|"|>,...}<tool_call|>` - a string value wrapped in
// `<|"|>`, numbers and true/false/null bare, `[...]` and `{...}` nesting by the same rules. A call that
// stops making sense is closed without a "tool_call" and its text is dropped up to its end.
#pragma once

#include "output_parser.hpp"

#include <cmath>

namespace basalt::program::serve {
namespace tcall {

struct Gemma4Parser {
    inline static const std::string CHANNEL = "<|channel>";
    inline static const std::string THOUGHT = CHANNEL + "thought";
    inline static const std::string HEAD = THOUGHT + "\n";
    inline static const std::string CLOSE = "<channel|>";
    inline static const std::string CALL = "<|tool_call>";
    inline static const std::string CALL_END = "<tool_call|>";
    inline static const std::string QUOTE = "<|\"|>";

    std::string state;               // between | reasoning | content | call
    std::string buf;
    bool stream_tools = true;
    bool calls = false;              // no tools offered: no calls
    bool fresh = false;              // the thinking's own opening may still arrive
    std::string sub = "name";        // inside a call: name | key | value | string | after | tail | skip
    std::shared_ptr<ToolCall> call;
    Json args = Json::object();
    bool first = true;               // no argument written yet
    std::string key;
    std::vector<std::string> str_chunks;
    long call_counter = 0;

    Gemma4Parser(bool thinking = true, const Json* tools = nullptr, bool streaming = true,
                 bool reply_opens_think = false) {
        state = thinking ? "reasoning" : "content";
        if (thinking && reply_opens_think) state = "between";
        stream_tools = streaming;
        calls = tools != nullptr && !tools->empty();   // no tools offered: no calls
        fresh = state == "reasoning";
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

    /// Writes the pending key and `value` into the arguments.
    void put(std::vector<Event>& out, Json value) {
        args[key] = std::move(value);
        args_piece(out, (first ? "" : ",") + dumps_str_utf8(key) + ":" +
                            dump_json_str(args[key], false, true));
        first = false;
    }

    /// The call's arguments closed into valid JSON; no "tool_call" follows.
    void close_call(std::vector<Event>& out) {
        if (sub == "string") {
            std::string joined;
            for (const std::string& c : str_chunks) joined += c;
            str_chunks.clear();
            args[key] = std::move(joined);
        }
        if (call != nullptr) {
            args_piece(out, "}");
            call = nullptr;
        }
        sub = "skip";
    }

    /// The consumed length and next state of a thought opening at the text's start, or -1 while an
    /// incomplete marker may still arrive; 0 with an empty state when none matches.
    static long thought_opening(std::string_view text, std::string& next) {
        if (text.starts_with(HEAD)) {
            next = "reasoning";
            return (long) HEAD.size();
        }
        if (HEAD.starts_with(text)) return -1;
        if (text.starts_with(THOUGHT)) {
            const std::string_view following = text.substr(THOUGHT.size());
            for (const std::string* marker : {&CLOSE, &CALL, &CALL_END}) {
                if (following.starts_with(*marker)) {
                    // Keep an opening call for the usual content parser to handle.
                    next = "content";
                    return (long) (THOUGHT.size() + (marker == &CALL ? 0 : marker->size()));
                }
                if (marker->starts_with(following)) return -1;
            }
        }
        next.clear();
        return 0;
    }

    bool between_state() {
        std::string next;
        const long opening = thought_opening(buf, next);
        if (opening < 0) return false;
        buf.erase(0, (size_t) opening);
        state = next.empty() ? "content" : next;
        return true;
    }

    bool reasoning_state(std::vector<Event>& out) {
        if (fresh) {
            std::string next;
            const long opening = thought_opening(buf, next);
            if (opening < 0) return false;
            buf.erase(0, (size_t) opening);
            fresh = false;
            if (next == "content") {
                state = next;
                return true;
            }
        }
        const size_t end = buf.find(CLOSE);
        if (end != std::string::npos) {
            if (end) {
                Event e;
                e.kind = "reasoning";
                e.text = buf.substr(0, end);
                out.push_back(std::move(e));
            }
            buf.erase(0, end + CLOSE.size());
            state = "content";
            return true;
        }
        const size_t keep = hold_back(buf, {CLOSE});
        if (buf.size() > keep) {
            Event e;
            e.kind = "reasoning";
            e.text = buf.substr(0, buf.size() - keep);
            out.push_back(std::move(e));
            buf.erase(0, buf.size() - keep);
        }
        return false;
    }

    bool content_state(std::vector<Event>& out) {
        std::vector<std::string> tags;
        if (calls) tags.push_back(CALL);
        tags.push_back(CHANNEL);
        long best = -1;
        std::string tag;
        for (const std::string& t : tags) {
            const size_t at = buf.find(t);
            if (at != std::string::npos && (best < 0 || (long) at < best)) {
                best = (long) at;
                tag = t;
            }
        }
        if (best < 0) {
            const size_t keep = hold_back(buf, tags);
            if (buf.size() > keep) {
                Event e;
                e.kind = "content";
                e.text = buf.substr(0, buf.size() - keep);
                out.push_back(std::move(e));
                buf.erase(0, buf.size() - keep);
            }
            return false;
        }
        const size_t at = (size_t) best;
        if (at) {
            Event e;
            e.kind = "content";
            e.text = buf.substr(0, at);
            out.push_back(std::move(e));
        }
        std::string rest = buf.substr(at);
        if (tag == CALL) {
            buf = rest.substr(CALL.size());
            state = "call";
            sub = "name";
            return true;
        }
        std::string next;
        const long opening = thought_opening(rest, next);
        if (opening < 0) {
            buf = std::move(rest);
            return false;
        }
        if (opening > 0) {
            buf = rest.substr((size_t) opening);
            state = next.empty() ? "content" : next;
            fresh = false;
            return true;
        }
        Event e;
        e.kind = "content";
        e.text = CHANNEL;   // a channel of another name is text
        out.push_back(std::move(e));
        buf = rest.substr(CHANNEL.size());
        return true;
    }

    // ------------------------------------------------------------------ a call
    void begin_call(std::vector<Event>& out, const std::string& name) {
        call = std::make_shared<ToolCall>();
        call->id = "call_" + std::to_string(++call_counter);
        call->name = name;
        args = Json::object();
        first = true;
        str_chunks.clear();
        if (stream_tools) {
            Event e;
            e.kind = "tool_start";
            e.call = call;
            out.push_back(std::move(e));
        }
        args_piece(out, "{");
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
        sub = "tail";
    }

    /// The index of the `:` ending the bare key at s[i:], or -1 while it may still arrive; an object key
    /// holds none of the structure characters, so one before the colon is a ValueError.
    static long bare_key_colon(std::string_view s, size_t i, bool& error) {
        error = false;
        for (size_t j = i; j < s.size(); ++j) {
            if (s[j] == ':') return (long) j;
            if (s[j] == ',' || s[j] == '{' || s[j] == '}' || s[j] == '[' || s[j] == ']') {
                error = true;
                return -1;
            }
        }
        return -1;
    }

    /// Parse a JSON double-quoted string at s[pos]: Ok with (value, end), or "more" while it may still
    /// arrive (an unterminated string, or a \uXXXX escape waiting for its hex digits), or "error".
    /// (The oracle's _json_str over JSONDecoder().raw_decode.)
    static std::string gemma_json_str(std::string_view s, size_t pos, Json& value, size_t& end) {
        ++pos;
        std::string out;
        while (pos < s.size()) {
            const char c = s[pos];
            if (c == '"') {
                value = Json(std::move(out));
                end = pos + 1;
                return "ok";
            }
            if (c == '\\') {
                if (pos + 1 >= s.size()) return "more";
                const char e = s[pos + 1];
                pos += 2;
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        if (pos + 4 > s.size()) {
                            // a partial escape may still complete: every remaining byte a hex digit
                            for (size_t k = pos; k < s.size(); ++k)
                                if (!std::isxdigit((unsigned char) s[k])) return "error";
                            return "more";
                        }
                        uint32_t cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            const char h = s[pos + (size_t) k];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp += (uint32_t) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp += (uint32_t) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp += (uint32_t) (h - 'A' + 10);
                            else return "error";
                        }
                        pos += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= s.size() && s[pos] == '\\' &&
                            s[pos + 1] == 'u') {
                            uint32_t lo = 0;
                            bool ok = true;
                            for (int k = 0; k < 4; ++k) {
                                const char h = s[pos + 2 + (size_t) k];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo += (uint32_t) (h - '0');
                                else if (h >= 'a' && h <= 'f') lo += (uint32_t) (h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') lo += (uint32_t) (h - 'A' + 10);
                                else { ok = false; break; }
                            }
                            if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                pos += 6;
                            }
                        }
                        out += utf8_encode(cp);
                        break;
                    }
                    default: return "error";
                }
                continue;
            }
            if ((unsigned char) c < 0x20) return "error";
            out += c;
            ++pos;
        }
        return "more";   // the text ended inside the string
    }

    /// (value, end) of the value written at s[i:], or "more" while the text may still grow into one. A bare
    /// value ends before the `,`, `}` or `]` that follows it. Text that cannot be a value is "error".
    /// ("more"/"error" stand for the oracle's None/ValueError.)
    static std::string gemma_value(std::string_view s, size_t i, Json& value, size_t& end, int depth = 0) {
        while (i < s.size() && isspace_py((unsigned char) s[i])) ++i;
        if (i >= s.size()) return "more";
        if (s.compare(i, QUOTE.size(), QUOTE) == 0) {
            const size_t j = s.find(QUOTE, i + QUOTE.size());
            if (j == std::string_view::npos) return "more";
            value = Json(std::string(s.substr(i + QUOTE.size(), j - i - QUOTE.size())));
            end = j + QUOTE.size();
            return "ok";
        }
        if (s[i] == '"') return gemma_json_str(s, i, value, end);
        if (depth > 200) return "error";
        if (s[i] == '[') {
            Json items = Json::array();
            size_t pos = i + 1;
            while (true) {
                while (pos < s.size() && isspace_py((unsigned char) s[pos])) ++pos;
                if (pos >= s.size()) return "more";
                if (s[pos] == ']') {
                    value = std::move(items);
                    end = pos + 1;
                    return "ok";
                }
                Json item;
                size_t iend = 0;
                const std::string r = gemma_value(s, pos, item, iend, depth + 1);
                if (r != "ok") return r;
                items.push_back(std::move(item));
                pos = iend;
                while (pos < s.size() && isspace_py((unsigned char) s[pos])) ++pos;
                if (pos >= s.size()) return "more";
                if (s[pos] == ',') ++pos;
                else if (s[pos] != ']') return "error";
            }
        }
        if (s[i] == '{') {
            Json obj = Json::object();
            size_t pos = i + 1;
            while (true) {
                while (pos < s.size() && isspace_py((unsigned char) s[pos])) ++pos;
                if (pos >= s.size()) return "more";
                if (s[pos] == '}') {
                    value = std::move(obj);
                    end = pos + 1;
                    return "ok";
                }
                std::string obj_key;
                if (s.compare(pos, QUOTE.size(), QUOTE) == 0) {
                    const size_t j = s.find(QUOTE, pos + QUOTE.size());
                    if (j == std::string_view::npos) return "more";
                    obj_key = std::string(s.substr(pos + QUOTE.size(), j - pos - QUOTE.size()));
                    pos = j + QUOTE.size();
                } else if (s[pos] == '"') {
                    Json kv;
                    size_t kend = 0;
                    const std::string r = gemma_json_str(s, pos, kv, kend);
                    if (r != "ok") return r;
                    obj_key = kv.get<std::string>();
                    pos = kend;
                } else {
                    bool error = false;
                    const long j = bare_key_colon(s, pos, error);
                    if (error) return "error";
                    if (j < 0) return "more";
                    obj_key = std::string(strip_py(s.substr(pos, (size_t) j - pos)));
                    pos = (size_t) j;
                }
                while (pos < s.size() && isspace_py((unsigned char) s[pos])) ++pos;
                if (pos >= s.size()) return "more";
                if (s[pos] != ':') return "error";
                Json v;
                size_t vend = 0;
                const std::string r = gemma_value(s, pos + 1, v, vend, depth + 1);
                if (r != "ok") return r;
                obj[obj_key] = std::move(v);
                pos = vend;
                while (pos < s.size() && isspace_py((unsigned char) s[pos])) ++pos;
                if (pos >= s.size()) return "more";
                if (s[pos] == ',') ++pos;
                else if (s[pos] != '}') return "error";
            }
        }
        size_t best = std::string_view::npos;
        for (const char c : ",}]") {
            const size_t at = s.find(c, i);
            if (at != std::string_view::npos && at < best) best = at;
        }
        if (best == std::string_view::npos) return "more";
        const std::string raw(strip_py(s.substr(i, best - i)));
        if (raw == "true") {
            value = Json(true);
            end = best;
            return "ok";
        }
        if (raw == "false") {
            value = Json(false);
            end = best;
            return "ok";
        }
        if (raw == "null") {
            value = Json();
            end = best;
            return "ok";
        }
        // -?\d+(\.\d+)?([eE][+-]?\d+)? - int without a fraction or exponent, float otherwise
        bool number = !raw.empty(), is_int = true, dot_e = false;
        size_t p = 0;
        if (number && raw[0] == '-') ++p;
        if (p >= raw.size() || !std::isdigit((unsigned char) raw[p])) number = false;
        for (size_t k = p; number && k < raw.size(); ++k) {
            const char c = raw[k];
            if (std::isdigit((unsigned char) c)) continue;
            if ((c == '.' || c == 'e' || c == 'E') && !dot_e) {
                dot_e = true;
                is_int = false;
                if ((c == 'e' || c == 'E') && k + 1 < raw.size() && (raw[k + 1] == '+' || raw[k + 1] == '-')) ++k;
                continue;
            }
            number = false;
            break;
        }
        if (number && dot_e && (raw.find('.') == std::string::npos && raw.find('e') == std::string::npos &&
                                raw.find('E') == std::string::npos))
            number = false;   // a lone sign or a bare exponent mark is no number
        if (!number) return "error";
        if (is_int) {
            value = Json((long long) std::strtoll(raw.c_str(), nullptr, 10));
        } else {
            value = Json(std::strtod(raw.c_str(), nullptr));
        }
        end = best;
        return "ok";
    }

    bool call_state(std::vector<Event>& out) {
        const std::string sub0 = sub;
        if (sub0 == "name") {
            if (!buf.starts_with("call:")) {
                if (std::string_view("call:").starts_with(buf)) return false;
                Event e;
                e.kind = "content";
                e.text = CALL;   // not a call: text
                out.push_back(std::move(e));
                state = "content";
                return true;
            }
            const size_t brace = buf.find('{');
            const size_t cend = buf.find(CALL_END);
            size_t at = std::string::npos;
            if (brace != std::string::npos) at = brace;
            if (cend != std::string::npos && (at == std::string::npos || cend < at)) at = cend;
            if (at == std::string::npos) return false;
            const std::string name(strip_py(buf.substr(std::string("call:").size(),
                                                       at - std::string("call:").size())));
            if (name.empty()) {
                buf = buf.substr(at);
                sub = "skip";
                return true;
            }
            begin_call(out, name);
            if (buf[at] == '{') {
                buf = buf.substr(at + 1);
                sub = "key";
            } else {   // no braces: a call with no arguments
                buf = buf.substr(at);
                end_call(out);
            }
            return true;
        }
        if (sub0 == "key") {
            if (buf.starts_with("}")) {
                buf = buf.substr(1);
                end_call(out);
                return true;
            }
            size_t colon = 0;
            std::string k;
            if (buf.compare(0, QUOTE.size(), QUOTE) == 0) {
                const size_t j = buf.find(QUOTE, QUOTE.size());
                colon = j == std::string::npos ? std::string::npos : j + QUOTE.size();
                if (j == std::string::npos || colon >= buf.size()) return false;
                k = buf.substr(QUOTE.size(), j - QUOTE.size());
            } else if (QUOTE.starts_with(buf)) {
                return false;
            } else {
                bool error = false;
                const long j = bare_key_colon(buf, 0, error);
                if (error) {
                    close_call(out);
                    return true;
                }
                if (j < 0) return false;
                colon = (size_t) j;
                k = buf.substr(0, colon);
            }
            if (buf[colon] != ':') {
                close_call(out);
                return true;
            }
            key = std::move(k);
            buf = buf.substr(colon + 1);
            sub = "value";
            return true;
        }
        if (sub0 == "value") {
            if (buf.compare(0, QUOTE.size(), QUOTE) == 0) {
                args_piece(out, (first ? "" : ",") + dumps_str_utf8(key) + ":\"");
                first = false;
                buf = buf.substr(QUOTE.size());
                sub = "string";
                str_chunks.clear();
                return true;
            }
            if (QUOTE.starts_with(buf)) return false;
            Json v;
            size_t vend = 0;
            const std::string r = gemma_value(buf, 0, v, vend);
            if (r == "error") {
                close_call(out);
                return true;
            }
            if (r == "more") return false;
            put(out, std::move(v));
            buf = buf.substr(vend);
            sub = "after";
            return true;
        }
        if (sub0 == "string") {
            const size_t end = buf.find(QUOTE);
            const size_t keep = end == std::string::npos ? hold_back(buf, {QUOTE}) : 0;
            std::string text = end == std::string::npos ? buf.substr(0, buf.size() - keep) : buf.substr(0, end);
            if (!text.empty()) str_chunks.push_back(text);
            if (stream_tools) {
                if (!text.empty()) {
                    Event e;
                    e.kind = "tool_args";
                    e.text = escape_str(text, false) + (end != std::string::npos ? "\"" : "");
                    e.call = call;
                    out.push_back(std::move(e));
                } else if (end != std::string::npos) {
                    Event e;
                    e.kind = "tool_args";
                    e.text = "\"";
                    e.call = call;
                    out.push_back(std::move(e));
                }
            }
            if (end == std::string::npos) {
                buf = buf.substr(buf.size() - keep);
                return false;
            }
            std::string joined;
            for (const std::string& c : str_chunks) joined += c;
            args[key] = std::move(joined);
            str_chunks.clear();
            buf = buf.substr(end + QUOTE.size());
            sub = "after";
            return true;
        }
        if (sub0 == "after") {
            if (buf.empty()) return false;
            if (buf[0] == ',') {
                buf = buf.substr(1);
                sub = "key";
            } else if (buf[0] == '}') {
                buf = buf.substr(1);
                end_call(out);
            } else {
                close_call(out);
            }
            return true;
        }
        if (sub0 == "tail") {   // the call's own end follows its closing brace
            if (buf.starts_with(CALL_END)) {
                buf = buf.substr(CALL_END.size());
            } else if (CALL_END.starts_with(buf)) {
                return false;
            }
            state = "content";
            return true;
        }
        const size_t end = buf.find(CALL_END);   // skip: the rest of a call that made no sense
        if (end == std::string::npos) {
            buf = buf.substr(buf.size() - hold_back(buf, {CALL_END}));
            return false;
        }
        buf = buf.substr(end + CALL_END.size());
        state = "content";
        return true;
    }

    std::vector<Event> feed(std::string_view delta) {
        buf += std::string(delta);
        std::vector<Event> out;
        while (true) {
            bool more = false;
            if (state == "between") more = between_state();
            else if (state == "reasoning") more = reasoning_state(out);
            else if (state == "content") more = content_state(out);
            else more = call_state(out);
            if (!more) return out;
        }
    }

    /// End of generation: flush what is held. A call cut off mid-way is closed into valid JSON without a
    /// "tool_call" (a string value keeps the text it has; a key or a nested value not yet whole is left out);
    /// text that was only the start of a marker is text.
    std::vector<Event> finish() {
        std::vector<Event> out;
        if (state == "call") {
            if (call != nullptr) {
                if (sub == "string") {
                    if (!buf.empty()) str_chunks.push_back(buf);
                    std::string joined;
                    for (const std::string& c : str_chunks) joined += c;
                    args[key] = std::move(joined);
                    str_chunks.clear();
                    args_piece(out, escape_str(buf, false) + "\"");
                }
                args_piece(out, "}");
                call = nullptr;
            } else if (sub == "name" && !strip_py(buf).empty()) {
                Event e;
                e.kind = "content";
                e.text = CALL + buf;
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
