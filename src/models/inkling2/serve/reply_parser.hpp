// src/program/serve/inkling2_parser.hpp - the Inkling 2 dialect's reply parser, ported 1:1 from the python
// oracle's serve/models/inkling2.py (F4): a reply of blocks every one opened by `<|message_model|>`
// (`<|content_thinking|>` reasoning, `<|content_text|>` text, or a call NAME<|content_invoke_tool_json|>{...}),
// plus the XML-written calls of the answer text (`<invoke name=...>` bare or wrapped, `<functions.NAME>`, and
// a JSON object) read as calls when they sit outside code and name a tool of the request.
#pragma once

#include "program/serve/output_parser.hpp"

#include <variant>

namespace ink {
inline bool starts_at(std::string_view s, size_t pos, std::string_view t) {
    return pos <= s.size() && s.compare(pos, t.size(), t) == 0;
}
}  // namespace ink

namespace basalt::program::serve {
namespace tcall {

// ------------------------------------------------------------------------------------------------ XML calls
inline constexpr std::string_view XML_OPENERS[] = {"<tool_call>", "<function_calls>", "<invoke name=",
                                                   "<functions.", "{"};

/// One codepoint of python whitespace at s[p] (re's \s on a str); false past the end.
inline bool xml_take_ws(std::string_view s, size_t& p) {
    if (p >= s.size()) return false;
    size_t j = p;
    if (!isspace_py(utf8_next(s, j))) return false;
    p = j;
    return true;
}

/// `p` moved past the whitespace run there.
inline size_t xml_ws_run(std::string_view s, size_t p) {
    while (xml_take_ws(s, p)) {}
    return p;
}

/// `pos` moved past the whitespace there (the oracle's _skip, str.lstrip's whitespace).
inline size_t xml_skip(std::string_view s, size_t pos) {
    return xml_ws_run(s, pos);
}

/// The tag body's shared read: a quote, the name up to the closing quote (group2 `[^"\'<>]*`), the quote back.
/// 1 with the name and the position past the closing quote, 0 when the regex fails.
inline int xml_tag_name(std::string_view s, size_t p, std::string& name, size_t& after) {
    const char q = p < s.size() ? s[p] : '\0';
    if (q != '"' && q != '\'') return 0;
    ++p;
    name.clear();
    while (p < s.size()) {
        const char c = s[p];
        if (c == '"' || c == '\'') break;   // group2 holds no quotes: the first one closes
        if (c == '<' || c == '>') return 0;
        name += c;
        ++p;
    }
    if (p >= s.size() || s[p] != q) return 0;   // still arriving, or the other quote: the regex fails
    after = p + 1;
    return 1;
}

/// `<invoke\s+name=(["\'])([^"\'<>]*)\1\s*>` at s[0]: 1 with the name and the end, 0 when the regex does not
/// match (the wait for a tag still arriving is the caller's, the way the oracle's _open_tag gives it).
inline int xml_invoke_match(std::string_view s, size_t& end, std::string& name) {
    if (!s.starts_with("<invoke")) return 0;
    size_t p = 7;
    if (!xml_take_ws(s, p)) return 0;   // \s+
    p = xml_ws_run(s, p);
    if (!ink::starts_at(s, p, "name=")) return 0;
    p += 5;
    size_t after = 0;
    if (!xml_tag_name(s, p, name, after)) return 0;
    const size_t gt = xml_ws_run(s, after);   // \s*
    if (gt >= s.size() || s[gt] != '>') return 0;
    end = gt + 1;
    return 1;
}

/// `<parameter\s+name=(["\'])([^"\'<>]*)\1(?:\s+string=(["\'])(true|false)\3)?\s*>` at s[0]: 1 with the name,
/// the flag ("" when the tag has none) and the end, 0 when the regex does not match.
inline int xml_param_match(std::string_view s, size_t& end, std::string& name, std::string& flag) {
    if (!s.starts_with("<parameter")) return 0;
    size_t p = 10;
    if (!xml_take_ws(s, p)) return 0;   // \s+
    p = xml_ws_run(s, p);
    if (!ink::starts_at(s, p, "name=")) return 0;
    p += 5;
    size_t after = 0;
    if (!xml_tag_name(s, p, name, after)) return 0;
    flag.clear();
    {   // the optional `\s+string=(["\'])(true|false)\3`, the way the greedy group tries it first
        size_t k = after;
        if (xml_take_ws(s, k)) {   // \s+
            k = xml_ws_run(s, k);
            if (ink::starts_at(s, k, "string=")) {
                k += 7;
                const char q2 = k < s.size() ? s[k] : '\0';
                if (q2 == '"' || q2 == '\'') {
                    size_t v = k + 1;
                    bool ok = false;
                    if (ink::starts_at(s, v, "true")) {
                        flag = "true";
                        v += 4;
                        ok = true;
                    } else if (ink::starts_at(s, v, "false")) {
                        flag = "false";
                        v += 5;
                        ok = true;
                    }
                    if (ok && (v >= s.size() || s[v] != q2)) ok = false;
                    if (ok) {
                        const size_t gt = xml_ws_run(s, v + 1);   // \s*
                        if (gt < s.size() && s[gt] == '>') {
                            end = gt + 1;
                            return 1;
                        }
                    }
                }
            }
        }
    }
    flag.clear();   // the group backtracked to empty: `\s*>` alone
    const size_t gt = xml_ws_run(s, after);
    if (gt < s.size() && s[gt] == '>') {
        end = gt + 1;
        return 1;
    }
    return 0;
}

/// `<functions\.([^"\'<>\s]+)>` at s[0]: 1 with the name and the end, 0 otherwise.
inline int xml_function_match(std::string_view s, size_t& end, std::string& name) {
    if (!s.starts_with("<functions.")) return 0;
    size_t p = 11;
    name.clear();
    while (p < s.size()) {
        size_t j = p;
        const uint32_t cp = utf8_next(s, j);
        if (cp == '"' || cp == '\'' || cp == '<' || cp == '>' || isspace_py(cp)) break;
        name += s.substr(p, j - p);
        p = j;
    }
    if (name.empty()) return 0;   // `+`: at least one character
    if (p < s.size() && s[p] == '>') {
        end = p + 1;
        return 1;
    }
    return 0;
}

/// The oracle's _open_tag rule after a failed match: MORE while the tag may still arrive, NO when it cannot.
inline bool xml_open_tag_wait(std::string_view rest, std::string_view head) {
    return head.starts_with(rest) ||
           (rest.starts_with(head) && rest.find('>') == std::string_view::npos && rest.size() < 400);
}

/// Whether `rest` may still open a <functions.name> (the oracle's _function_wait's MORE).
inline bool xml_function_wait_more(std::string_view rest) {
    if (rest.starts_with("<functions.") && rest.find('>') == std::string_view::npos && rest.size() < 400)
        return true;
    return std::string_view("<functions.").starts_with(rest);
}

/// Whether `s` (JSON that does not parse yet) may still become JSON: a string or a bracket is still open.
inline bool xml_json_may_grow(std::string_view s) {
    int depth = 0;
    bool quote = false, esc = false;
    for (char ch : s) {
        if (quote) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') quote = false;
        } else if (ch == '"') quote = true;
        else if (ch == '{' || ch == '[' || ch == '(') ++depth;
        else if (ch == '}' || ch == ']' || ch == ')') --depth;
    }
    return quote || depth > 0;
}

/// The JSON value at the start of `s`: "ok" with (value, end), "more" while more text may complete it,
/// "error" when it is not JSON. (The oracle's _json_whole.)
inline std::string xml_json_whole(std::string_view s, Json& value, size_t& end) {
    JsonScan r = json_scan(s, 0, 0);
    if (r.status == JsonScan::Ok) {
        while (r.end < s.size() && isspace_py((unsigned char) s[r.end])) ++r.end;
        // python's raw_decode stops at the value's end; trailing text is fine
        value = std::move(r.value);
        end = r.end;
        return "ok";
    }
    if (s.find('}') == std::string_view::npos && s.find(']') == std::string_view::npos) return "more";
    return xml_json_may_grow(s) ? "more" : "error";
}

/// The call written as a JSON object at the start of `s`: {"name": <tool>, "arguments"|"args": {...}}.
/// Returns "call" (with the name, the args and the consumed length), "more" or "no"; an object that names no
/// declared tool is text.
inline std::string xml_json_call(std::string_view s, const std::vector<std::pair<std::string, JsonValue>>& tools,
                                 bool final_flag, std::string& name, Json& args, size_t& consumed) {
    Json value;
    size_t end = 0;
    const std::string whole = xml_json_whole(s, value, end);
    if (whole == "more") return final_flag ? "no" : "more";
    if (whole == "error" || !value.is_object()) return "no";
    name.clear();
    args = Json::object();
    if (value.contains("name") && value["name"].is_string()) name = value["name"].get<std::string>();
    if (value.contains("arguments")) args = value["arguments"];
    else if (value.contains("args")) args = value["args"];
    bool declared = false;
    for (const auto& [n, t] : tools)
        if (n == name) declared = true;
    if (!name.empty() && args.is_object() && declared) {
        consumed = end;
        return "call";
    }
    return "no";
}

/// The <parameter name=...> values up to `close` (consumed): "ok" with the params and the end position,
/// "more"/"no" otherwise; `more_gt`: the more came with the oracle's ">" marker (a value still open, nothing
/// can change until a closing '>' arrives). params: (key, text, flag).
inline std::string xml_params(std::string_view s, size_t pos, std::string_view close, bool final_flag,
                              std::vector<std::tuple<std::string, std::string, std::string>>& params,
                              size_t& end, bool& more_gt) {
    params.clear();
    more_gt = false;
    while (true) {
        pos = xml_skip(s, pos);
        if (ink::starts_at(s, pos, close)) {
            end = pos + close.size();
            return "ok";
        }
        if (close.starts_with(s.substr(pos))) return final_flag ? "no" : "more";
        std::string name, flag;
        size_t mend = 0;
        const std::string_view rest = s.substr(pos);
        const int m = xml_param_match(rest, mend, name, flag);
        if (m != 1) return final_flag || !xml_open_tag_wait(rest, "<parameter name=") ? "no" : "more";
        const size_t start = pos + mend;   // the value starts right behind the tag
        size_t at = start;
        size_t close_at = 0;
        while (true) {   // a close counts when a parameter or the close of the call follows it
            const size_t i = s.find("</parameter>", at);
            if (i == std::string_view::npos) {
                more_gt = true;
                return final_flag ? "no" : "more";
            }
            const std::string_view tail = s.substr(xml_skip(s, i + 12));
            if (tail.starts_with("<parameter ") || tail.starts_with(close)) {
                close_at = i;
                break;
            }
            if (tail.empty()) return final_flag ? "no" : "more";
            if (std::string_view("<parameter ").starts_with(tail) || close.starts_with(tail))
                return final_flag ? "no" : "more";
            at = i + 1;   // quoted inside the value
        }
        params.emplace_back(name, std::string(s.substr(start, close_at - start)), flag);
        pos = close_at + 12;
    }
}

/// The calls written at the start of `s` (which begins with an opener): "call" with the list (a name with
/// params-or-args), "more" (then `more_gt` carries the oracle's ">" marker when it came with it), or "no".
/// `final`: no more text follows.
inline std::string parse_xml_calls(std::string_view s, const std::vector<std::pair<std::string, JsonValue>>& tools,
                                   bool final_flag,
                                   std::vector<std::pair<std::string, std::variant<Json, std::vector<std::tuple<std::string, std::string, std::string>>>>>& calls,
                                   size_t& consumed, bool& more_gt) {
    size_t pos = 0;
    std::vector<std::string> wrap;
    calls.clear();
    more_gt = false;
    for (const std::string_view tag : {std::string_view("<tool_call>"), std::string_view("<function_calls>")}) {
        if (ink::starts_at(s, pos, tag)) {   // the wrappers, in this order
            wrap.emplace_back(tag);
            pos = xml_skip(s, pos + tag.size());
        } else if (tag.starts_with(s.substr(pos))) {
            return final_flag ? "no" : "more";
        }
    }
    while (true) {
        if (ink::starts_at(s, pos, "{")) {   // a call written as JSON
            std::string name;
            Json args;
            size_t used = 0;
            const std::string r = xml_json_call(s.substr(pos), tools, final_flag, name, args, used);
            if (r == "call") {
                calls.emplace_back(name, std::move(args));
                pos = xml_skip(s, pos + used);
                if (pos >= s.size()) {
                    if (!final_flag) return "more";
                    break;
                }
                continue;
            }
            if (r == "more") return "more";
            if (!calls.empty()) break;
            return "no";
        }
        std::string name;
        std::string close = "</invoke>";
        size_t at = 0;
        {
            const std::string_view rest = s.substr(pos);
            size_t mend = 0;
            if (xml_invoke_match(rest, mend, name) == 1) {
                at = pos + mend;
            } else {
                bool wait = xml_open_tag_wait(rest, "<invoke name=");
                size_t fend = 0;
                std::string fname;
                if (xml_function_match(rest, fend, fname) == 1) {
                    name = fname;
                    at = pos + fend;
                    close = "</functions." + fname + ">";
                } else {
                    if (!wait) wait = xml_function_wait_more(rest);
                    if (!calls.empty()) {
                        if (wait && !final_flag) return "more";
                        break;   // the calls are over: what follows is not one
                    }
                    if (final_flag) return "no";
                    return wait ? "more" : "no";
                }
            }
        }
        bool declared = false;
        for (const auto& [n, t] : tools)
            if (n == name) declared = true;
        if (!declared) return "no";
        std::vector<std::tuple<std::string, std::string, std::string>> params;
        size_t pend = 0;
        bool param_gt = false;
        const std::string r = xml_params(s, at, close, final_flag, params, pend, param_gt);
        if (r == "more") {   // the values are not whole yet
            more_gt = param_gt;
            return "more";
        }
        if (r == "no") return "no";   // ... or are not values
        calls.emplace_back(name, std::move(params));
        pos = xml_skip(s, pend);
        if (pos >= s.size()) {
            if (!final_flag) return "more";
            break;
        }
    }
    for (auto it = wrap.rbegin(); it != wrap.rend(); ++it) {
        const std::string close_tag = "</" + std::string(it->substr(1));
        const std::string_view rest = s.substr(pos);
        if (rest.starts_with(close_tag)) {
            pos = xml_skip(s, pos + close_tag.size());
        } else if (close_tag.starts_with(rest) && !final_flag) {
            return "more";
        }
        // a wrapper left open: the calls inside it are whole, taken as they are
    }
    consumed = pos;
    return "call";
}

/// One tool call written as a JSON object, as the dialect reads it: the shared JsonCall with the oracle's
/// `"args"\s*:` key regex (whitespace before the colon allowed), which the literal needle in the shared class
/// does not give. The id is left empty here: through() assigns them in the events' first-seen order, the
/// order the oracle's ids are named in.
struct InkJsonCall : JsonCall {
    InkJsonCall(std::string name, bool streaming) : JsonCall(std::move(name), "args", streaming, "") {}

    /// The oracle's _args_text with `self._key.search(self.raw)`: the first `"args"`, whitespace and colon.
    std::string args_text() {
        if (head.empty()) {
            for (size_t i = raw.find("\"args\""); i != std::string::npos; i = raw.find("\"args\"", i + 1)) {
                size_t p = xml_ws_run(raw, i + 6);
                if (p < raw.size() && raw[p] == ':') {
                    head = raw.substr(0, p + 1);
                    break;
                }
            }
            if (head.empty()) return "";
        }
        return raw.substr(head.size());
    }

    void stream_args(std::vector<Event>& out) {
        const std::string args = args_text();   // sets head as a side effect, as the oracle's _args_text does
        if (head.empty()) return;               // the key has not arrived
        if (args.size() > fed) {
            json.feed(std::string_view(args).substr(fed, args.size() - fed));
            fed = args.size();
        }
        if (started && json.safe > streamed) {
            Event e;
            e.kind = "tool_args";
            e.text = args.substr(streamed, json.safe - streamed);
            e.call = call;
            out.push_back(std::move(e));
            streamed = json.safe;
        }
    }

    void add(std::string_view text, std::vector<Event>& out) {
        raw += text;
        start(out);
        stream_args(out);
    }

    bool cut_off(std::vector<Event>& out) {
        if (whole()) {
            start(out);
            stream_args(out);
            return end(out);
        }
        if (stream_tools && started) {
            stream_args(out);
            const std::string close = streamed != 0 ? json.closer : "{}";
            if (!close.empty()) {
                Event e;
                e.kind = "tool_args";
                e.text = close;
                e.call = call;
                out.push_back(std::move(e));
            }
            return true;
        }
        return !call->name.empty() || started;
    }
};

/// Turns the XML-written calls in the answer text into call events; every other text goes on as it came.
struct XmlCalls : CodeTracker {
    std::vector<std::pair<std::string, JsonValue>> tools;
    bool stream_tools = true;
    std::string buf;
    bool pend = false;     // buf starts (after whitespace) with an opener that begins a call's text
    bool wait_gt = false;  // inside a parameter value: nothing can change until a closing '>' arrives
    bool lead = false;     // a call just ended: the whitespace after it is dropped

    XmlCalls(const std::vector<std::pair<std::string, JsonValue>>& tool_map, bool streaming) {
        tools = tool_map;
        stream_tools = streaming;
        reset_track();
    }

    std::vector<Event> make_call(const std::string& name,
                                 const std::variant<Json, std::vector<std::tuple<std::string, std::string, std::string>>>& params) {
        Json args;
        if (std::holds_alternative<Json>(params)) {
            args = std::get<Json>(params);
        } else {
            const JsonValue* tool = nullptr;
            for (const auto& [n, t] : tools)
                if (n == name) tool = &t;
            const Props props = properties_of(tool);
            args = Json::object();
            for (const auto& [k, text, flag] : std::get<std::vector<std::tuple<std::string, std::string, std::string>>>(params)) {
                if (flag == "true") args[k] = Json(text);
                else if (flag == "false") {
                    Json decoded;
                    if (!json_loads(text, decoded)) args[k] = Json(text);
                    else args[k] = std::move(decoded);
                } else {
                    args[k] = decode_param(text, props_find(props, k));
                }
            }
        }
        auto call = std::make_shared<ToolCall>();   // the id is assigned on the way out (through)
        call->name = name;
        call->arguments = args;
        std::vector<Event> out;
        if (stream_tools) {
            Event e;
            e.kind = "tool_start";
            e.call = call;
            out.push_back(std::move(e));
            Event a;
            a.kind = "tool_args";
            a.text = dump_json_str(args, false, true);
            a.call = call;
            out.push_back(std::move(a));
        }
        Event e;
        e.kind = "tool_call";
        e.call = std::move(call);
        out.push_back(std::move(e));
        return out;
    }

    void push_content(std::vector<Event>& out, std::string_view t) {
        if (!t.empty()) {
            Event e;
            e.kind = "content";
            e.text = std::string(track(t));
            out.push_back(std::move(e));
        }
    }

    std::vector<Event> push(std::string_view text, bool final_flag = false) {
        if (pend && wait_gt && !final_flag && text.find('>') == std::string_view::npos) {
            buf += std::string(text);   // inside a parameter value: wait for '>'
            return {};
        }
        buf += std::string(text);
        std::vector<Event> out;
        while (!buf.empty()) {
            if (lead && !pend) {
                std::string stripped(lstrip_py(buf));
                buf = stripped;
                lead = buf.empty();
                if (buf.empty()) break;
            }
            if (!pend) {
                long best = -1;
                std::string op;
                for (const std::string_view o : XML_OPENERS) {
                    const size_t at = buf.find(o);
                    if (at != std::string::npos && (best < 0 || (long) at < best)) {
                        best = (long) at;
                        op = std::string(o);
                    }
                }
                if (best < 0) {
                    const size_t keep = rstrip_len(buf.substr(0, buf.size() - hold_back(buf, XML_OPENERS_VEC)));
                    push_content(out, buf.substr(0, keep));   // a call drops the whitespace before it
                    buf = buf.substr(keep);
                    break;
                }
                const size_t i = (size_t) best;
                const Snap snap = this->snap();
                track(buf.substr(0, i));
                const bool quoted = in_code();
                restore(snap);
                if (quoted) {   // an example in code (a fence or backticks) is text
                    push_content(out, buf.substr(0, i + op.size()));
                    buf = buf.substr(i + op.size());
                    continue;
                }
                const size_t cut = rstrip_py(buf.substr(0, i)).size();
                push_content(out, buf.substr(0, cut));
                buf = buf.substr(cut);
                pend = true;
                wait_gt = false;
            }
            const std::string body(lstrip_py(buf));
            const size_t ws = buf.size() - body.size();
            std::vector<std::pair<std::string, std::variant<Json, std::vector<std::tuple<std::string, std::string, std::string>>>>> calls;
            size_t used = 0;
            bool more_gt = false;
            const std::string r = parse_xml_calls(body, tools, final_flag, calls, used, more_gt);
            if (r == "more") {
                wait_gt = more_gt;   // the oracle's len(r) > 1: the marker came from a value still open
                break;
            }
            pend = wait_gt = false;
            if (r == "no") {   // text after all: the whitespace and the opener
                std::string op;
                for (const std::string_view o : XML_OPENERS)
                    if (body.starts_with(o)) {
                        op = std::string(o);
                        break;
                    }
                push_content(out, buf.substr(0, ws + op.size()));
                buf = buf.substr(ws + op.size());
                continue;
            }
            for (const auto& [name, params] : calls) {
                auto evs = make_call(name, params);
                out.insert(out.end(), evs.begin(), evs.end());
            }
            buf = body.substr(used);
            lead = true;
            reset_track();
        }
        if (final_flag && !buf.empty()) {
            push_content(out, buf);
            buf.clear();
            pend = wait_gt = false;
        }
        return out;
    }

    static size_t rstrip_len(std::string_view s) {
        size_t end = s.size();
        while (end > 0 && isspace_py((unsigned char) s[end - 1])) --end;
        return end;
    }

    static inline const std::vector<std::string> XML_OPENERS_VEC = {"<tool_call>", "<function_calls>",
                                                                    "<invoke name=", "<functions.", "{"};
};

// ------------------------------------------------------------------------------------------------ the parser
struct Inkling2Parser {
    inline static const std::string HEADER = "<|message_model|>";
    inline static const std::string THINK = "<|content_thinking|>";
    inline static const std::string TEXT = "<|content_text|>";
    inline static const std::string TOOL_ERROR = "<|content_tool_error|>";
    inline static const std::string TOOL_TEXT = "<|content_invoke_tool_text|>";
    inline static const std::string TOOL_JSON = "<|content_invoke_tool_json|>";
    inline static const std::string END = "<|end_message|>";

    std::string state = "between";
    std::string buf;
    bool stream_tools = true;
    bool calls = false;   // no tools offered: no calls
    std::shared_ptr<InkJsonCall> call;
    std::vector<std::pair<std::string, JsonValue>> tool_map;   // name -> tool schema
    long call_counter = 0;
    // the tool_call event's fresh ToolCall -> the streamed call it belongs to (they share the id)
    std::vector<std::pair<std::shared_ptr<ToolCall>, std::shared_ptr<ToolCall>>> id_pairs;
    std::unique_ptr<XmlCalls> xml;

    Inkling2Parser(bool thinking = true, const Json* tools = nullptr, bool streaming = true) {
        (void) thinking;   // the block state machine starts in "between" regardless
        stream_tools = streaming;
        calls = tools != nullptr && tools->is_array() && !tools->empty();   // the oracle's bool(tools)
        if (tools && tools->is_array())
            for (const auto& t : *tools) {
                if (!t.is_object() || !t.contains("name") || !t["name"].is_string()) continue;
                JsonValue jv;
                json_to_jv(t, jv);
                tool_map.emplace_back(t["name"].get<std::string>(), std::move(jv));
            }
        if (!tool_map.empty()) xml = std::make_unique<XmlCalls>(tool_map, streaming);
    }

    std::vector<Event> through(std::vector<Event> events, bool final_flag = false) {
        std::vector<Event> out;
        if (xml != nullptr) {
            for (Event& e : events) {
                if (e.kind == "content") {
                    auto more = xml->push(e.text);
                    out.insert(out.end(), more.begin(), more.end());
                } else {   // another kind of event ends the text before it
                    auto more = xml->push("", true);
                    out.insert(out.end(), more.begin(), more.end());
                    out.push_back(std::move(e));
                }
            }
            if (final_flag) {
                auto more = xml->push("", true);
                out.insert(out.end(), more.begin(), more.end());
            }
        } else {
            out = std::move(events);
        }
        // the ids: "call_N" in the events' first-seen order (the oracle's ids are named at first sight).
        // The native call is opened before the content events around it went through the XML path, so its
        // id cannot be fixed when it is created.
        for (Event& e : out) {
            if (!e.call) continue;
            std::shared_ptr<ToolCall> c = e.call;
            for (const auto& [fresh, streamed] : id_pairs)
                if (fresh == c) {
                    c = streamed;
                    break;
                }
            if (c->id.empty()) c->id = "call_" + std::to_string(++call_counter);
            e.call->id = c->id;
        }
        return out;
    }

    /// The events of one call's end: its fresh ToolCall (the tool_call event's) is remembered as the
    /// streamed call's, so through() gives them one id.
    void remember_ids(const std::vector<Event>& events) {
        for (const Event& e : events)
            if (e.call && call && e.call != call->call) id_pairs.emplace_back(e.call, call->call);
    }

    /// A block's text up to its end marker.
    bool text_state(std::vector<Event>& out, const std::string& kind) {
        const size_t end = buf.find(END);
        long cut = -1;
        {
            const size_t h = buf.find(HEADER);
            const size_t t = buf.find(TOOL_JSON);
            if (h != std::string::npos) cut = (long) h;
            if (t != std::string::npos && (cut < 0 || (long) t < cut)) cut = (long) t;
        }
        if (cut >= 0 && (end == std::string::npos || cut < (long) end)) {
            if (cut) {
                Event e;
                e.kind = kind;
                e.text = buf.substr(0, (size_t) cut);
                out.push_back(std::move(e));
            }
            buf = buf.substr((size_t) cut);
            state = "between";
            return true;
        }
        if (end != std::string::npos) {
            if (end) {
                Event e;
                e.kind = kind;
                e.text = buf.substr(0, end);
                out.push_back(std::move(e));
            }
            buf = buf.substr(end + END.size());
            state = "between";
            return true;
        }
        const size_t keep = hold_back(buf, {END, HEADER, TOOL_JSON});
        if (buf.size() > keep) {
            Event e;
            e.kind = kind;
            e.text = buf.substr(0, buf.size() - keep);
            out.push_back(std::move(e));
            buf = buf.substr(buf.size() - keep);
        }
        return false;
    }

    bool between_state(std::vector<Event>& out) {
        if (buf.empty()) return false;
        if (buf.starts_with(END)) {   // the end of a block already closed
            buf = buf.substr(END.size());
            return true;
        }
        if (buf.starts_with(TOOL_JSON)) {   // a call with no header: its name is in its JSON
            open_call(out, "");
            buf = buf.substr(TOOL_JSON.size());
            return true;
        }
        if (!buf.starts_with(HEADER)) {
            bool arriving = false;
            for (const std::string* m : {&HEADER, &TOOL_JSON, &END})
                if (m->starts_with(buf)) arriving = true;
            if (arriving) return false;   // a header, a call marker or an end still arriving
            long stray = -1;
            for (const std::string* m : {&HEADER, &TOOL_JSON, &END}) {
                const size_t at = buf.find(*m);
                if (at != std::string::npos && (stray < 0 || (long) at < stray)) stray = (long) at;
            }
            const std::string text = stray < 0 ? buf : buf.substr(0, (size_t) stray);
            const size_t keep = stray >= 0 ? 0 : hold_back(text, {HEADER, TOOL_JSON, END});
            if (text.size() > keep) {   // text outside a block: shown as it is
                Event e;
                e.kind = "content";
                e.text = text.substr(0, text.size() - keep);
                out.push_back(std::move(e));
            }
            buf = buf.substr(text.size() - keep);
            return stray >= 0;
        }
        const std::string rest = buf.substr(HEADER.size());
        if (rest.starts_with(TOOL_JSON)) {   // a header with no name: the name is in the call's JSON
            open_call(out, "");
            buf = rest.substr(TOOL_JSON.size());
            return true;
        }
        const std::pair<const std::string*, const char*> tag_states[] = {
            {&THINK, "reasoning"}, {&TEXT, "content"}, {&TOOL_ERROR, "content"}, {&TOOL_TEXT, "content"}};
        for (const auto& tag_state : tag_states) {
            if (rest.starts_with(*tag_state.first)) {
                buf = rest.substr(tag_state.first->size());
                state = tag_state.second;
                return true;
            }
            if (tag_state.first->starts_with(rest)) return false;
        }
        if (rest.starts_with("<|")) {   // another block's marker: not a call
            for (const std::string* t : {&TOOL_JSON, &END})
                if (t->starts_with(rest)) return false;
            buf = rest;
            state = "content";
            return true;
        }
        buf = rest;
        state = calls ? "name" : "content";
        return true;
    }

    void open_call(std::vector<Event>& out, const std::string& name) {
        if (!calls) {   // the request offers no tools: the call is text, its marker and JSON as written
            Event e;
            e.kind = "content";
            e.text = TOOL_JSON;
            out.push_back(std::move(e));
            state = "literal_call";
            return;
        }
        call = std::make_shared<InkJsonCall>(name, stream_tools);
        state = "call";
        std::vector<Event> out2;
        call->start(out2);
        for (Event& e : out2) out.push_back(std::move(e));
    }

    bool name_state(std::vector<Event>& out) {
        const size_t at = buf.find(TOOL_JSON);
        const size_t end = buf.find(END);
        const size_t hdr = buf.find(HEADER);
        long cut = -1;
        bool cut_is_end = false;
        if (end != std::string::npos) {
            cut = (long) end;
            cut_is_end = true;
        }
        if (hdr != std::string::npos && (cut < 0 || (long) hdr < cut)) {
            cut = (long) hdr;
            cut_is_end = false;
        }
        if (cut >= 0 && (at == std::string::npos || cut < (long) at)) {   // no call: text
            if (cut) {
                Event e;
                e.kind = "content";
                e.text = buf.substr(0, (size_t) cut);
                out.push_back(std::move(e));
            }
            buf = buf.substr((size_t) cut + (cut_is_end ? END.size() : 0));
            state = "between";
            return true;
        }
        if (at == std::string::npos) return false;
        open_call(out, strip_py(buf.substr(0, at)));
        buf = buf.substr(at + TOOL_JSON.size());
        return true;
    }

    bool call_state(std::vector<Event>& out) {
        const size_t end = buf.find(END);
        const size_t keep = end == std::string::npos ? hold_back(buf, {END}) : 0;
        const std::string take = end == std::string::npos ? buf.substr(0, buf.size() - keep) : buf.substr(0, end);
        buf = end == std::string::npos ? buf.substr(buf.size() - keep) : buf.substr(end + END.size());
        if (state == "literal_call") {
            if (!take.empty()) {
                Event e;
                e.kind = "content";
                e.text = take;
                out.push_back(std::move(e));
            }
            if (end != std::string::npos) state = "between";
            return end != std::string::npos;
        }
        std::vector<Event> more;
        call->add(take, more);
        out.insert(out.end(), more.begin(), more.end());
        if (end == std::string::npos) return false;
        std::vector<Event> end_out;
        if (!call->end(end_out)) {   // a marker whose JSON names no function: text
            Event e;
            e.kind = "content";
            e.text = TOOL_JSON + call->raw;
            end_out.push_back(std::move(e));
        }
        remember_ids(end_out);
        for (Event& e : end_out) out.push_back(std::move(e));
        call = nullptr;
        state = "between";
        return true;
    }

    std::vector<Event> feed(std::string_view delta) {
        buf += std::string(delta);
        std::vector<Event> raw_out;
        while (true) {
            bool more = false;
            if (state == "between") more = between_state(raw_out);
            else if (state == "reasoning") more = text_state(raw_out, "reasoning");
            else if (state == "content") more = text_state(raw_out, "content");
            else if (state == "name") more = name_state(raw_out);
            else more = call_state(raw_out);
            if (!more) break;
        }
        return through(std::move(raw_out), false);
    }

    /// End of generation: flush what is held. A call cut off mid-way gets no "tool_call", and the arguments
    /// it streamed are closed into valid JSON; text that was only the start of a marker is text.
    std::vector<Event> finish() {
        std::vector<Event> out;
        if (state == "call") {
            const std::string pending = buf;
            buf.clear();   // at most the start of an end marker: not the call's
            std::vector<Event> cut_out;
            if (!call->cut_off(cut_out)) {
                Event e;
                e.kind = "content";
                e.text = TOOL_JSON + call->raw + pending;
                cut_out.push_back(std::move(e));
            }
            remember_ids(cut_out);
            for (Event& e : cut_out) out.push_back(std::move(e));
            call = nullptr;
        } else if (state == "name") {
            if (!strip_py(buf).empty()) {
                Event e;
                e.kind = "content";
                e.text = buf;
                out.push_back(std::move(e));
            }
        } else if (!buf.empty() && buf != HEADER) {
            std::string text = buf;
            if (text.starts_with(HEADER)) text = text.substr(HEADER.size());
            Event e;
            e.kind = state == "reasoning" ? "reasoning" : "content";
            e.text = text;
            out.push_back(std::move(e));
        }
        buf.clear();
        auto fin = through(std::move(out), true);
        return fin;
    }
};

}  // namespace tcall
}  // namespace basalt::program::serve
