// src/program/serve/output_parser.hpp - the streaming output parser, ported 1:1 from the python oracle's
// serve/output_parser.py (F4): the JSON prefixes (JsonPrefix/JsonCall), the code tracking (CodeTracker), the
// by-text OutputParser state machine and ends_in_a_quote. The dialect parsers (qwen4, gemma4, deepseek41,
// hy4flash, inkling2, mistral5, museglimmer) build on the primitives in tool_calls.hpp and the classes here.
#pragma once

#include "tool_calls.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace basalt::program::serve {
namespace tcall {

inline std::string dumps_str_ascii(std::string_view s) {   // json.dumps(s) - quoted, \uXXXX past ~
    std::string o = "\"";
    py_escape(o, s, true);
    o += '"';
    return o;
}

inline std::string dumps_str_utf8(std::string_view s) {    // json.dumps(s, ensure_ascii=False)
    std::string o = "\"";
    py_escape(o, s, false);
    o += '"';
    return o;
}

/// The count of (?<!\\)(?:\\\\)*" matches: double quotes behind an even run of backslashes.
inline long dquote_count(std::string_view line) {
    long n = 0;
    for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] != '"') continue;
        size_t run = 0, j = i;
        while (j > 0 && line[j - 1] == '\\') { ++run; --j; }
        if (run % 2 == 0) ++n;
    }
    return n;
}

/// The apostrophe INSIDE a word ("it's", "don't") - (?<=\w)'(?=\w) - removed (the oracle's _APOSTROPHE.sub).
inline std::string without_inner_apostrophes(std::string_view line) {
    std::string out;
    out.reserve(line.size());
    for (size_t i = 0; i < line.size();) {
        size_t j = i;
        const uint32_t cp = utf8_next(line, j);
        if (cp == '\'' && i > 0 && j < line.size() && is_word_py((unsigned char) line[i - 1]) &&
            is_word_py((unsigned char) line[j])) {
            ++i;   // dropped
            continue;
        }
        out += line.substr(i, j - i);
        i = j;
    }
    return out;
}

/// How many runs of backticks the line holds: "a `b` c" has two, "``x``" has two, "``x" has one.
inline long backtick_runs(std::string_view line) {
    long n = 0;
    size_t i = 0;
    while ((i = line.find('`', i)) != std::string_view::npos) {
        ++n;
        while (i < line.size() && line[i] == '`') ++i;
    }
    return n;
}

// ------------------------------------------------------------------------------------------------ JsonPrefix
/// A JSON value read as it streams. `safe` is the length (in bytes here; in characters in the oracle - the
/// parser is byte-based throughout, so the offsets are consistent) of the longest prefix read so far that text
/// appended after it closes into valid JSON without inventing a key or a value, and `closer` is that text.
struct JsonPrefix {
    std::vector<std::string> stack;   // the open containers, "{" or "["
    std::string state = "value";      // value, first_key, first_value, key, colon, after, string, escape, unicode, end, bad
    bool key = false;                 // the string read is a key
    std::string word;                 // a number or literal read so far
    int hex = 0;                      // digits of a \u escape read
    size_t pos = 0;                   // bytes read
    size_t safe = 0;
    std::string closer;

    void mark(size_t at, bool open_string = false) {
        safe = at;
        closer = open_string ? "\"" : "";
        for (size_t i = stack.size(); i > 0; --i) closer += stack[i - 1] == "{" ? "}" : "]";
    }

    void after_value(size_t at) {
        state = stack.empty() ? "end" : "after";
        mark(at);
    }

    /// Whether a whole number or literal read so far is a JSON value on its own (python json.loads(word)).
    static bool scalar_valid(const std::string& w) {
        if (w == "true" || w == "false" || w == "null") return true;
        size_t p = 0;
        if (p < w.size() && w[p] == '-') ++p;
        if (p >= w.size() || !std::isdigit((unsigned char) w[p])) return false;
        if (w[p] == '0') ++p;
        else while (p < w.size() && std::isdigit((unsigned char) w[p])) ++p;
        if (p < w.size() && w[p] == '.') {
            ++p;
            const size_t d0 = p;
            while (p < w.size() && std::isdigit((unsigned char) w[p])) ++p;
            if (p == d0) return false;
        }
        if (p < w.size() && (w[p] == 'e' || w[p] == 'E')) {
            ++p;
            if (p < w.size() && (w[p] == '+' || w[p] == '-')) ++p;
            const size_t d0 = p;
            while (p < w.size() && std::isdigit((unsigned char) w[p])) ++p;
            if (p == d0) return false;
        }
        return p == w.size();
    }

    void feed(std::string_view text) {
        const size_t base = pos;
        size_t i = 0;
        const size_t n = text.size();
        pos += n;
        while (i < n && state != "end" && state != "bad") {
            const char c = text[i];
            const std::string st = state;
            if (st == "string") {
                const size_t p0 = i;
                while (i < n && text[i] != '"' && text[i] != '\\') ++i;
                if (i > p0 && !key) mark(base + i, true);   // a whole plain run is a safe point (the oracle marks)
                if (i < n && text[i] == '"') {
                    ++i;
                    if (key) state = "colon";
                    else after_value(base + i);
                } else if (i < n) {   // a backslash: the escape's character is next
                    state = "escape";
                    ++i;
                }
                continue;
            }
            if (st == "escape") {
                ++i;
                if (c == 'u') {
                    state = "unicode";
                    hex = 0;
                    continue;
                }
                if (std::string_view("\"\\/bfnrt").find(c) == std::string_view::npos) {
                    state = "bad";
                    continue;
                }
                state = "string";
                if (!key) mark(base + i, true);
                continue;
            }
            if (st == "unicode") {
                if (!std::isxdigit((unsigned char) c)) {
                    state = "bad";
                    continue;
                }
                ++i;
                ++hex;
                if (hex == 4) {
                    state = "string";
                    if (!key) mark(base + i, true);
                }
                continue;
            }
            if (st == "word") {
                const size_t w0 = i;
                while (i < n && (std::isalnum((unsigned char) text[i]) || text[i] == '.' || text[i] == '+' ||
                                 text[i] == '-'))
                    ++i;
                word += text.substr(w0, i - w0);
                if (i < n) {   // the word ended: a whole number or literal is a value
                    if (scalar_valid(word)) after_value(base + i);
                    else state = "bad";
                }
                continue;
            }
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++i;
                continue;
            }
            if (st == "value" || st == "first_value") {
                if (st == "first_value" && c == ']') {
                    stack.pop_back();
                    after_value(base + i + 1);
                } else if (c == '{' || c == '[') {
                    stack.push_back(std::string(1, c));
                    state = c == '{' ? "first_key" : "first_value";
                    mark(base + i + 1);
                } else if (c == '"') {
                    state = "string";
                    key = false;
                    mark(base + i + 1, true);
                } else if (c == '-' || (c >= '0' && c <= '9') || c == 't' || c == 'f' || c == 'n') {
                    state = "word";
                    word.clear();
                    continue;
                } else {
                    state = "bad";
                }
                ++i;
            } else if (st == "first_key" || st == "key") {
                if (st == "first_key" && c == '}') {
                    stack.pop_back();
                    after_value(base + i + 1);
                } else if (c == '"') {
                    state = "string";
                    key = true;
                } else {
                    state = "bad";
                }
                ++i;
            } else if (st == "colon") {
                state = c == ':' ? "value" : "bad";
                ++i;
            } else {   // after a value
                const std::string& top = stack.back();
                if (c == ',') state = top == "{" ? "key" : "value";
                else if (c == (top == "{" ? '}' : ']')) {
                    stack.pop_back();
                    after_value(base + i + 1);
                } else {
                    state = "bad";
                }
                ++i;
            }
        }
    }
};

// ------------------------------------------------------------------------------------------------ JsonCall
/// One tool call written as a JSON object `{"name": NAME, KEY: {...}}`, read as it streams: "tool_start" once
/// its name is known, the arguments under KEY streamed up to where they can be closed into valid JSON, and
/// "tool_call" at its end.
struct JsonCall {
    std::shared_ptr<ToolCall> call;
    std::string args_key;
    bool stream_tools = true;
    std::string raw;
    std::string head;        // the `{"name":...,KEY:` prefix, once read
    size_t streamed = 0;     // bytes of the arguments already streamed
    JsonPrefix json;         // the arguments read: up to where they can be closed
    size_t fed = 0;          // bytes of the arguments fed to it
    bool started = false;    // its "tool_start" sent

    JsonCall(std::string name, std::string key, bool streaming, const std::string& id) : args_key(std::move(key)) {
        call = std::make_shared<ToolCall>();
        call->id = id;
        call->name = std::move(name);
        stream_tools = streaming;
    }

    void add(std::string_view text, std::vector<Event>& out) {
        raw += text;
        start(out);
        stream_args(out);
    }

    void start(std::vector<Event>& out) {
        if (started) return;
        if (call->name.empty()) {
            const std::string name = match_name(raw);
            if (name.empty()) return;
            call->name = name;
        }
        if (!stream_tools) return;
        started = true;
        Event e;
        e.kind = "tool_start";
        e.call = call;
        out.push_back(std::move(e));
    }

    /// The `{"name": ...}` string literal at the start of the raw text, as json.loads makes it (empty: none yet).
    static std::string match_name(const std::string& raw) {
        size_t i = 0;
        while (i < raw.size() && isspace_py((unsigned char) raw[i])) ++i;
        if (i >= raw.size() || raw[i] != '{') return "";
        ++i;
        while (i < raw.size() && isspace_py((unsigned char) raw[i])) ++i;
        if (i >= raw.size() || raw[i] != '"') return "";
        JsonScan s = json_scan_string(raw, i);
        if (s.status != JsonScan::Ok || !s.value.is_string() || s.value.get<std::string>() != "name") return "";
        i = s.end;
        while (i < raw.size() && isspace_py((unsigned char) raw[i])) ++i;
        if (i >= raw.size() || raw[i] != ':') return "";
        ++i;
        while (i < raw.size() && isspace_py((unsigned char) raw[i])) ++i;
        if (i >= raw.size() || raw[i] != '"') return "";
        JsonScan v = json_scan_string(raw, i);
        if (v.status != JsonScan::Ok) return "";
        return v.value.get<std::string>();
    }

    /// The arguments text once the `"ARGS_KEY":` prefix has been read; empty while it has not.
    std::string args_text() {
        if (head.empty()) {
            const std::string needle = "\"" + args_key + "\":";
            const size_t at = raw.find(needle);
            if (at == std::string::npos) return "";
            head = raw.substr(0, at + needle.size());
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

    /// The object parses whole: a name and an object of arguments.
    bool whole() {
        Json obj;
        if (!json_loads(raw, obj) || !obj.is_object()) return false;
        if (!obj.contains(args_key) || !obj[args_key].is_object()) return false;
        if (obj.contains("name") && obj["name"].is_string() && !obj["name"].get<std::string>().empty()) return true;
        return !call->name.empty();
    }

    bool end(std::vector<Event>& out) {
        Json obj;
        std::string name;
        if (json_loads(raw, obj) && obj.is_object() && obj.contains("name") && obj["name"].is_string())
            name = obj["name"].get<std::string>();
        if (name.empty()) name = call->name;
        Json args = Json::object();
        if (obj.is_object() && obj.contains(args_key) && obj[args_key].is_object()) args = obj[args_key];
        if (name.empty() || (call->name.empty() && !obj.is_object())) return false;
        call->name = name;
        if (stream_tools) {
            if (!started) {
                started = true;
                Event e;
                e.kind = "tool_start";
                e.call = call;
                out.push_back(std::move(e));
            }
            if (streamed == 0) {   // no arguments key, or the arguments never reached a prefix that closes
                Event e;
                e.kind = "tool_args";
                e.text = dump_json_str(args, false, true);
                e.call = call;
                out.push_back(std::move(e));
            }
        }
        Event e;
        e.kind = "tool_call";
        auto final_call = std::make_shared<ToolCall>();
        final_call->id = call->id;
        final_call->name = name;
        final_call->arguments = std::move(args);
        e.call = std::move(final_call);
        out.push_back(std::move(e));
        return true;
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

// ------------------------------------------------------------------------------------------------ CodeTracker
/// What the answer text that has gone out leaves open: a code fence, the current line, the backtick runs of the
/// current paragraph, whether the current line is inside an indented code block, and the double quotes of the
/// finished lines. A tag opening inside code is a quoted example, text.
struct CodeTracker {
    std::string fence;
    std::string line;
    size_t par_runs = 0;
    bool par_open = false;
    bool prev_blank = false, indented = false;
    bool fence_inherited = false;   // the fence is the thinking's, still open where the answer began
    bool block_cont = false;        // the answer wrote a line of that block (an indented one) since the thinking ended
    long dquotes = 0;               // unescaped double quotes on the lines the text has finished

    struct Snap {
        std::string fence, line;
        size_t par_runs;
        bool par_open, prev_blank, indented, fence_inherited, block_cont;
        long dquotes;
    };

    Snap snap() const {
        return {fence, line, par_runs, par_open, prev_blank, indented, fence_inherited, block_cont, dquotes};
    }

    void restore(const Snap& s) {
        fence = s.fence;
        line = s.line;
        par_runs = s.par_runs;
        par_open = s.par_open;
        prev_blank = s.prev_blank;
        indented = s.indented;
        fence_inherited = s.fence_inherited;
        block_cont = s.block_cont;
        dquotes = s.dquotes;
    }

    /// Forget the current line and the open spans; `keep_fence`: the fence the text is inside still holds, so
    /// the answer's fence lines pair up as the model wrote them. Such a fence never hides a call.
    void reset_track(bool keep_fence = false) {
        fence = keep_fence ? fence : "";
        fence_inherited = !fence.empty();
        line.clear();
        par_runs = 0;
        par_open = false;
        prev_blank = indented = false;
        block_cont = false;
        dquotes = 0;
    }

    /// Follow the answer text that has gone out: the open code fence (``` or ~~~), the current line, the runs of
    /// backticks the current paragraph holds, whether the run that opened the last one ended its line, and the
    /// unescaped double quotes of the finished lines. Returns the text.
    std::string_view track(std::string_view text) {
        size_t part0 = 0;
        while (true) {
            const size_t nl = text.find('\n', part0);
            if (nl == std::string_view::npos) break;
            std::string full_line = line;
            full_line += text.substr(part0, nl - part0);
            line.clear();
            track_line(full_line);
            part0 = nl + 1;
        }
        line += text.substr(part0);
        return text;
    }

    void track_line(const std::string& full_line) {
        if (full_line.find('"') != std::string::npos) dquotes += dquote_count(full_line);
        const std::string s(strip_py(full_line));
        const bool was_fenced = !fence.empty();
        const bool fenced3 = s.size() >= 3 && (s.compare(0, 3, "```") == 0 || s.compare(0, 3, "~~~") == 0);
        if (!fence.empty()) {
            const char fc = fence[0];
            size_t run = 0;
            while (run < s.size() && s[run] == fc) ++run;
            const bool closes = run >= fence.size() && strip_py(std::string_view(s).substr(run)).empty();
            if (closes && (!fence_inherited || block_cont)) {
                // the thinking's block, picked up by the answer and closed where it wrote it
                fence.clear();
                fence_inherited = false;
            } else if (fenced3) {
                const char c0 = s[0];
                size_t opener = 0;
                while (opener < s.size() && s[opener] == c0) ++opener;
                if (std::string_view(s).substr(opener).find(std::string(3, c0)) == std::string_view::npos) {
                    // the answer opens a block of its own: this one is the model's, so a call inside is an example
                    fence = std::string(opener, c0);
                    fence_inherited = false;
                }
            }
        } else if (fenced3) {
            const char c0 = s[0];
            size_t run = 0;
            while (run < s.size() && s[run] == c0) ++run;
            if (std::string_view(s).substr(run).find(std::string(3, c0)) == std::string_view::npos) {
                fence = std::string(run, c0);
                fence_inherited = false;
            }
        } else if (s.empty()) {
            par_runs = 0;
            par_open = false;   // a paragraph ends here
        } else if (full_line.find('`') != std::string::npos) {
            // The runs of backticks pair up across the paragraph, and a span stays open only while the run that
            // opened it ENDED its line ("wrapped `example").
            const long runs = backtick_runs(full_line);
            par_runs += (size_t) runs;
            if (runs != 0) par_open = !full_line.empty() && full_line.back() == '`';
        }
        if (fence_inherited && !s.empty()) {
            // a line of the block the answer picked up, or a line of the answer's own prose: only the first
            // lets a bare marker behind it close the thinking's block
            block_cont = isspace_py((unsigned char) full_line[0]);
        }
        // An indented (four spaces or a tab) code block starts after a blank line and runs until a line that is
        // not indented; a call written in one is an example, not a call.
        if (was_fenced || !fence.empty()) {
            prev_blank = indented = false;
        } else if (s.empty()) {
            prev_blank = true;
        } else if (full_line.starts_with("    ") || full_line.starts_with("\t")) {
            indented = prev_blank || indented;
            prev_blank = false;
        } else {
            prev_blank = indented = false;
        }
    }

    /// The current line is part of an indented code block: four spaces or a tab, after a blank line or another
    /// such line.
    bool in_indented_block() const {
        return (prev_blank || indented) && (line.starts_with("    ") || line.starts_with("\t"));
    }

    /// The text so far leaves the next character inside a code fence, an indented code block, or inline code. A
    /// fence the thinking left open does not count: that one is for pairing the answer's fence lines.
    bool in_code(bool fences = true) const {
        if ((fences && !fence.empty() && !fence_inherited) || in_indented_block()) return true;
        const long line_runs = backtick_runs(line);
        if (par_runs % 2 == 1 && par_open) return line_runs % 2 == 0;
        return line_runs % 2 == 1;
    }
};

// ------------------------------------------------------------------------------------------------ OutputParser
/// Incremental parser of model text: feed deltas, get events; a split tag is held until complete.
struct OutputParser : CodeTracker {
    std::string state;                 // "reasoning" | "content" | "call"
    bool lead = false;
    // A call written inside the thinking ends it (Qwen's own parsers take one). Text the model goes on to write
    // before its `</think>` is still its thinking, and that tag is not the answer's; the reply is past the
    // thinking all the same (the state is "content"), so a turn that ends on its call is not closed and written
    // again.
    bool think_open = false;           // a call ended the thinking before its `</think>`
    std::string rtail;                 // the last reasoning characters sent (the mention check's context)
    std::vector<std::pair<std::string, JsonValue>> schemas;   // tool name -> the tool's schema
    bool stream_tools = false;
    // the flavor knobs (class attributes in the oracle; the qwen4 parser overrides them)
    bool trim_newlines = true;
    std::string think_close = std::string(THINK_END);
    std::string call_open = std::string(CALL_START);
    std::string call_close = std::string(CALL_END);
    bool by_id = false;
    long call_counter = 0;             // the deterministic "call_N" ids

    std::string buf_store;
    std::vector<std::string> call_parts;
    // the call scan (the oracle's _reset_scan fields)
    size_t sp = 0;
    std::string ss = "name";
    std::shared_ptr<ToolCall> scall;
    bool sfirst = true;
    bool sval_started = false;
    Props sdeclared;
    std::string spname;
    size_t svstart = 0;
    bool call_has_end = false, call_check = false;
    std::string call_tail, call_open_tail;
    bool scan_tail_set = false;
    std::string scan_tail;
    bool param_has_end = false, param_wait_tags = false;
    std::string param_tail;

    OutputParser(bool thinking = true, const Json* tools = nullptr, bool streaming = false) {
        state = thinking ? "reasoning" : "content";
        if (tools && tools->is_array()) {
            for (const auto& t : *tools) {
                if (!t.is_object() || !t.contains("name") || !t["name"].is_string()) continue;
                JsonValue tool;
                json_to_jv(t, tool);
                schemas.emplace_back(t["name"].get<std::string>(), std::move(tool));
            }
        }
        stream_tools = streaming;
        reset_track();
        reset_scan();
    }

    virtual ~OutputParser() = default;

    const JsonValue* schema_of(const std::string& name) const {
        for (const auto& [n, v] : schemas)
            if (n == name) return &v;
        return nullptr;
    }

    bool has_schemas() const { return !schemas.empty(); }

    /// python's self.buf property getter: the held call chunks join the buffer.
    std::string& buf() {
        if (!call_parts.empty()) {
            for (const std::string& p : call_parts) buf_store += p;
            call_parts.clear();
        }
        return buf_store;
    }

    const std::string& buf() const { return buf_store; }

    /// python's self.buf setter: the caches of the call state recompute.
    void set_buf(std::string v) {
        buf_store = std::move(v);
        call_parts.clear();
        if (state == "call") {
            call_has_end = buf_store.find(call_close) != std::string::npos;
            call_check = call_has_end;
            call_tail = std::string(tail_of(buf_store, call_close));
            call_open_tail = std::string(tail_of(buf_store, call_open));
            scan_tail_set = false;
            scan_tail.clear();
            const std::string& value = buf_store;
            const std::string_view rem = std::string_view(value).substr(std::min(sp, value.size()));
            param_has_end = rem.find(PARAM_END) != std::string_view::npos;
            param_wait_tags = false;
            param_tail = std::string(rem.size() >= PARAM_END.size() - 1
                                         ? rem.substr(rem.size() - (PARAM_END.size() - 1))
                                         : rem);
        }
    }

    void reset_scan() {
        sp = 0;
        ss = "name";
        scall = nullptr;
        sfirst = true;
        sval_started = false;
        sdeclared.clear();
        spname.clear();
        svstart = 0;
        call_parts.clear();
        call_has_end = false;
        call_check = false;
        call_tail.clear();
        call_open_tail.clear();
        scan_tail_set = false;
        scan_tail.clear();
        param_has_end = false;
        param_wait_tags = false;
        param_tail.clear();
    }

    /// The hold the streaming keeps: base hold_back; the qwen4 parser extends it with its orphan close.
    virtual size_t hold(std::string_view text, std::vector<std::string> tags) { return hold_back(text, tags); }

    /// Where the open call's body ends in buf (at its close tag); -1: not yet.
    virtual long call_end_at(bool final) {
        if (by_id) {
            const size_t at = buf().find(call_close);
            return at == std::string::npos ? -1 : (long) at;
        }
        return call_end(buf(), final);
    }

    /// Enter the call whose opening tag is at buf[i].
    void open_call(size_t i) {
        std::string b = std::move(buf_store);
        b = b.substr(i + call_open.size());
        call_parts.clear();
        state = "call";
        call_has_end = b.find(call_close) != std::string::npos;
        call_check = call_has_end;
        call_tail = std::string(tail_of(b, call_close));
        call_open_tail = std::string(tail_of(b, call_open));
        scan_tail_set = true;
        scan_tail = b;
        buf_store = std::move(b);
    }

    /// A reasoning event for text going out; remembers its last characters for the mention check, and tracks
    /// its fences and inline spans.
    Event reasoning_event(std::string_view text) {
        if (!text.empty()) {
            rtail += text;
            const size_t keep = utf8_tail_bytes(rtail, THINK_QUOTE_WINDOW);
            rtail.erase(0, rtail.size() - keep);
            track(text);
        }
        Event e;
        e.kind = "reasoning";
        e.text = std::string(text);
        return e;
    }

    /// Whether the `</think>` at buf[i] is the model mentioning the tag while it thinks. 1: a mention; 0: a
    /// real end; -1 while the character after it has not arrived.
    int quoted_think_end(size_t i) {
        const std::string& b = buf();
        const std::string context = i >= 2 ? b.substr(0, i) : rtail + b.substr(0, i);
        const std::string line_and = line + b.substr(0, i);
        const size_t last_nl = line_and.rfind('\n');
        const std::string tag_line = line_and.substr(last_nl == std::string::npos ? 0 : last_nl + 1);
        if (!strip_py(tag_line).empty() && fence.empty() &&
            (std::count(tag_line.begin(), tag_line.end(), '"') % 2 == 1 ||
             std::count(tag_line.begin(), tag_line.end(), '\'') % 2 == 1)) {
            const std::string after_here = b.substr(std::min(i + think_close.size(), b.size()));
            if (after_here.empty() || std::string_view("\\n").starts_with(after_here)) return -1;
            if (after_here.starts_with("\\n")) return 1;
        }
        const std::string before = context.size() >= 1 ? context.substr(context.size() - 1) : "";
        if (before != "\"" && before != "'" && before != "`") {
            // a real end is followed by a line break, never by a typed escape
            if (context.size() >= 2 && context.compare(context.size() - 2, 2, "\\n") == 0) {
                const size_t win = utf8_tail_bytes(context, THINK_QUOTE_WINDOW);
                const std::string_view window = std::string_view(context).substr(context.size() - win);
                if (window.find_first_of("\"'`") != std::string_view::npos) {
                    const std::string after = b.substr(std::min(i + think_close.size(), b.size()));
                    if (after.empty()) return -1;
                    return after[0] != '\r' && after[0] != '\n' ? 1 : 0;
                }
            }
            return 0;
        }
        const std::string after = b.substr(std::min(i + think_close.size(), b.size()));
        if (after.empty()) return -1;
        if (!after.empty() && after[0] == before[0]) {   // the tag inside a pair of quotes
            if (before == "`") {
                // a fence opening right behind the tag is the answer starting a code block, not a quotation
                size_t run = 0;
                while (run < after.size() && after[run] == '`') ++run;
                if (run == after.size() && run < 3) return -1;
                if (run >= 3) return 0;
            }
            return 1;
        }
        // only a quote that opens a quotation quotes the tag; one that closes a sentence precedes the real end
        const bool opens = context.size() < 2 || context[context.size() - 2] == '\n' ||
                           context[context.size() - 2] == ' ' || context[context.size() - 2] == '\t' ||
                           context[context.size() - 2] == '(' || context[context.size() - 2] == '[' ||
                           context[context.size() - 2] == '{' || context[context.size() - 2] == ':';
        return opens && after[0] != '\r' && after[0] != '\n' ? 1 : 0;
    }

    /// Advance the streaming view of the call body.
    std::vector<Event> scan(bool final = false) {
        std::vector<Event> out;
        if (!final && param_wait_tags) return out;
        const auto args = [&](std::string_view s) {
            if (!s.empty()) {
                Event e;
                e.kind = "tool_args";
                e.text = std::string(s);
                e.call = scall;
                out.push_back(std::move(e));
            }
        };
        while (true) {
            if (ss == "done") return out;
            if (ss == "name") {
                const std::string rest = scan_tail_set ? scan_tail : buf().substr(std::min(sp, buf().size()));
                const size_t a = rest.find(FUNC_START);
                const size_t b = a == std::string_view::npos ? std::string::npos : rest.find('>', a + FUNC_START.size());
                if (b == std::string::npos) return out;
                const std::string name = rest.substr(a + FUNC_START.size(), b - a - FUNC_START.size());
                scall = std::make_shared<ToolCall>();
                scall->id = "call_" + std::to_string(++call_counter);
                scall->name = name;
                sdeclared = properties_of(schema_of(name));
                Event e;
                e.kind = "tool_start";
                e.call = scall;
                out.push_back(std::move(e));
                args("{");
                sp += b + 1;
                ss = "between";
                if (scan_tail_set) scan_tail = rest.substr(b + 1);
            } else if (ss == "between") {
                const std::string rest = scan_tail_set ? scan_tail : buf().substr(std::min(sp, buf().size()));
                const std::string stripped(lstrip_py(rest));
                sp += rest.size() - stripped.size();
                if (scan_tail_set) scan_tail = stripped;
                if (stripped.starts_with(PARAM_START)) {
                    const size_t b = stripped.find('>');
                    if (b == std::string::npos) return out;
                    const std::string pname = stripped.substr(PARAM_START.size(), b - PARAM_START.size());
                    args((sfirst ? "" : ",") + dumps_str_ascii(pname) + ":");
                    sfirst = false;
                    sp += b + 1;
                    spname = pname;
                    const std::string after_hdr = stripped.substr(b + 1);
                    const auto [text_kind, null_kind] = text_kinds(props_find(sdeclared, pname));
                    if (text_kind && !null_kind) {
                        args("\"");
                        ss = "str";
                        sval_started = false;
                        param_has_end = false;
                        param_wait_tags = false;
                        scan_tail_set = true;
                        scan_tail = after_hdr;
                    } else {
                        ss = "raw";
                        scan_tail_set = false;
                        scan_tail.clear();
                        param_has_end = after_hdr.find(PARAM_END) != std::string::npos;
                        param_wait_tags = false;
                        param_tail = after_hdr.size() >= PARAM_END.size() - 1
                                         ? after_hdr.substr(after_hdr.size() - (PARAM_END.size() - 1))
                                         : after_hdr;
                    }
                } else if (stripped.starts_with(FUNC_END)) {
                    args("}");
                    sp += FUNC_END.size();
                    ss = "done";
                    scan_tail_set = false;
                    scan_tail.clear();
                    param_has_end = false;
                    param_wait_tags = false;
                    param_tail.clear();
                } else {
                    return out;   // a tag still arriving: wait
                }
            } else if (ss == "str") {
                std::string whole;
                if (!final && scan_tail_set && !param_has_end) {
                    std::string rest = scan_tail;
                    if (!sval_started) {
                        if (rest.empty()) return out;
                        if (rest[0] == '\n') {   // the leading newline is not part of the value
                            sp += 1;
                            rest.erase(0, 1);
                        }
                        sval_started = true;
                        svstart = sp;
                    }
                    const size_t pe = rest.find(PARAM_END);
                    if (pe == std::string::npos) {
                        size_t safe = rest.size() - hold(rest, {std::string(PARAM_END)});
                        if (safe > 0 && rest[safe - 1] == '\n') --safe;   // maybe the newline before </parameter>
                        if (safe > 0) {
                            args(escape_str(rest.substr(0, safe), true));
                            sp += safe;
                            rest.erase(0, safe);
                        }
                        scan_tail = rest;
                        return out;
                    }
                    whole = buf();
                } else {
                    whole = buf();
                }
                std::string rest = whole.substr(std::min(sp, whole.size()));
                if (!sval_started) {
                    if (rest.empty()) return out;
                    if (rest[0] == '\n') {   // the leading newline is not part of the value
                        sp += 1;
                        rest.erase(0, 1);
                    }
                    sval_started = true;
                    svstart = sp;
                }
                long end;
                bool wait_tags;
                if (rest.find(PARAM_END) != std::string::npos) {
                    const std::string from_val = whole.substr(svstart);
                    auto r = param_end_info(from_val, final, &spname, call_close, call_open);
                    end = r.first >= 0 ? r.first - (long) (sp - svstart) : r.first;
                    wait_tags = r.second;
                } else {
                    end = -1;
                    wait_tags = false;
                }
                if (end >= 0) {
                    std::string value = rest.substr(0, (size_t) end);
                    if (!value.empty() && value.back() == '\n') value.pop_back();
                    std::string piece = escape_str(value, true);
                    piece += '"';
                    args(piece);
                    sp += (size_t) end + PARAM_END.size();
                    ss = "between";
                    param_has_end = false;
                    param_wait_tags = false;
                    scan_tail_set = true;
                    scan_tail = whole.substr(std::min(sp, whole.size()));
                    continue;
                }
                // an undecided </parameter> is held from its start
                size_t safe;
                if (end == -2) {
                    const size_t pe = rest.find(PARAM_END);
                    safe = pe == std::string::npos ? rest.size() : pe;
                } else {
                    safe = rest.size() - hold(rest, {std::string(PARAM_END)});
                }
                if (safe > 0 && rest[safe - 1] == '\n') --safe;   // maybe the newline before </parameter>
                if (safe > 0) {
                    args(escape_str(rest.substr(0, safe), true));
                    sp += safe;
                }
                const std::string rem = whole.substr(std::min(sp, whole.size()));
                param_has_end = rem.find(PARAM_END) != std::string::npos;
                param_wait_tags = !final && end == -2 && wait_tags;
                param_tail = rem.size() >= PARAM_END.size() - 1 ? rem.substr(rem.size() - (PARAM_END.size() - 1))
                                                                : rem;
                scan_tail_set = !param_has_end;
                scan_tail = param_has_end ? std::string() : rem;
                return out;
            } else if (ss == "raw") {
                if (!final && !param_has_end) return out;
                const std::string whole = buf();
                const std::string rest = whole.substr(std::min(sp, whole.size()));
                const JsonValue* prop = props_find(sdeclared, spname);
                const bool keep_reopen = may_reopen(prop, rest);
                long end = -1;
                bool wait_tags = false;
                if (rest.find(PARAM_END) != std::string::npos) {
                    auto r = param_end_info(rest, final, keep_reopen ? &spname : nullptr, call_close, call_open);
                    end = r.first;
                    wait_tags = r.second;
                }
                if (end < 0) {
                    if (!final) {
                        if (end == -1) {
                            param_has_end = false;
                            param_wait_tags = false;
                            param_tail = rest.size() >= PARAM_END.size() - 1
                                             ? rest.substr(rest.size() - (PARAM_END.size() - 1))
                                             : rest;
                        } else {
                            param_wait_tags = wait_tags;
                            param_tail = rest.size() >= PARAM_END.size() - 1
                                             ? rest.substr(rest.size() - (PARAM_END.size() - 1))
                                             : rest;
                        }
                    }
                    return out;
                }
                std::string value = rest.substr(0, (size_t) end);
                if (value.starts_with("\n")) value.erase(0, 1);
                if (!value.empty() && value.back() == '\n') value.pop_back();
                args(dump_json_str(decode_param(value, prop), false, false));
                sp += (size_t) end + PARAM_END.size();
                ss = "between";
                param_has_end = false;
                param_wait_tags = false;
                scan_tail_set = true;
                scan_tail = whole.substr(std::min(sp, whole.size()));
            } else {
                return out;
            }
        }
    }

    /// Close the JSON of a streamed call that ended without a clean </function>.
    std::vector<Event> close_scan() {
        std::vector<Event> out;
        if (scall == nullptr || ss == "done") return out;
        std::string tail;
        if (ss == "str") {
            tail += '"';
        } else if (ss == "raw") {
            std::string tail_text = escape_str(strip_py(buf().substr(std::min(sp, buf().size()))), false);
            tail += tail_text;
        }
        tail += "}";
        Event e;
        e.kind = "tool_args";
        e.text = tail;
        e.call = scall;
        out.push_back(std::move(e));
        ss = "done";
        return out;
    }

    virtual std::vector<Event> feed(std::string_view delta, bool final = false) {
        if (state == "call") {
            if (!delta.empty()) {
                const std::string chunk_end = call_tail + std::string(delta);
                const bool got_call_end = chunk_end.find(call_close) != std::string::npos;
                if (got_call_end) {
                    call_has_end = true;
                    call_check = true;
                }
                call_tail = std::string(tail_of(chunk_end, call_close));
                const std::string chunk_open = call_open_tail + std::string(delta);
                const bool got_call_start = chunk_open.find(call_open) != std::string::npos;
                if (call_has_end && got_call_start) call_check = true;
                call_open_tail = std::string(tail_of(chunk_open, call_open));
                call_parts.push_back(std::string(delta));
                if (stream_tools) {
                    if (param_wait_tags) {
                        const std::string pchunk = param_tail + std::string(delta);
                        const bool got_param_end = pchunk.find(PARAM_END) != std::string::npos;
                        param_tail = std::string(tail_of(pchunk, PARAM_END));
                        if (got_param_end || got_call_end || got_call_start) param_wait_tags = false;
                    } else if (ss == "raw") {
                        if (!param_has_end) {
                            const std::string pchunk = param_tail + std::string(delta);
                            if (pchunk.find(PARAM_END) != std::string::npos) param_has_end = true;
                            param_tail = std::string(tail_of(pchunk, PARAM_END));
                        }
                    } else if (scan_tail_set) {
                        scan_tail += delta;
                    }
                }
                if (!stream_tools && !final && !call_check) return {};
            } else if (!stream_tools && !final && !call_check) {
                return {};
            }
        } else {
            if (!call_parts.empty()) {
                for (const std::string& p : call_parts) buf_store += p;
                call_parts.clear();
            }
            buf_store += delta;
        }
        std::vector<Event> out;
        while (true) {
            if (state == "reasoning" || (state == "content" && think_open)) {
                if (lead) {   // newlines after the call
                    std::string& b = buf();
                    size_t i = 0;
                    while (i < b.size() && b[i] == '\n') ++i;
                    if (i == b.size()) {
                        set_buf("");
                        return out;
                    }
                    b.erase(0, i);
                    lead = false;
                }
                std::string& b = buf();
                const size_t i = b.find(think_close);
                const size_t c = b.find(call_open);
                if (c != std::string::npos && (i == std::string::npos || c < i)) {
                    // A call the model wrote inside its thinking ends the thinking: at the start of a line,
                    // outside code, with the `\n<function=` behind it.
                    const Snap snap = this->snap();
                    track(b.substr(0, c));
                    const bool opens = !in_code() && strip_py(line).empty();
                    restore(snap);
                    std::string rest(lstrip_py(b.substr(c + call_open.size())));
                    if (opens && rest.size() < FUNC_START.size() && FUNC_START.starts_with(rest)) return out;
                    if (!opens || !rest.starts_with(FUNC_START)) {
                        out.push_back(reasoning_event(b.substr(0, c + call_open.size())));
                        b.erase(0, c + call_open.size());
                        continue;
                    }
                    if (c != 0) out.push_back(reasoning_event(b.substr(0, c)));
                    state = "content";
                    lead = false;
                    think_open = true;
                    reset_track();
                    open_call(c);
                    continue;
                }
                if (i == std::string::npos) {
                    const size_t keep = hold(b, {think_close, call_open});
                    if (b.size() > keep) {
                        out.push_back(reasoning_event(b.substr(0, b.size() - keep)));
                        b.erase(0, b.size() - keep);
                    }
                    return out;
                }
                const int quoted = by_id ? 0 : quoted_think_end(i);
                if (quoted == -1) {   // held like a partial tag until the character after it is here
                    if (i != 0) {
                        out.push_back(reasoning_event(b.substr(0, i)));
                        b.erase(0, i);
                    }
                    return out;
                }
                if (quoted == 1) {   // a quoted tag is reasoning text
                    out.push_back(reasoning_event(b.substr(0, i + think_close.size())));
                    b.erase(0, i + think_close.size());
                    continue;
                }
                if (i != 0) out.push_back(reasoning_event(b.substr(0, i)));
                b.erase(0, i + think_close.size());
                state = "content";
                lead = trim_newlines;
                think_open = false;
                // The answer's own text starts here; a fence the thinking ended inside still holds it.
                track("\n");
                reset_track(true);
            } else if (state == "content") {
                if (lead) {   // newlines after </think> or a call
                    std::string& b = buf();
                    size_t i = 0;
                    while (i < b.size() && b[i] == '\n') ++i;
                    if (i == b.size()) {
                        set_buf("");
                        return out;
                    }
                    b.erase(0, i);
                    lead = false;
                }
                std::string& b = buf();
                const size_t i = b.find(call_open);
                if (i == std::string::npos) {
                    // hold a partial tag and the newlines before it: a following tool call drops them
                    size_t j = b.size() - hold(b, {call_open});
                    while (trim_newlines && j > 0 && b[j - 1] == '\n') --j;
                    if (j > 0) {
                        Event e;
                        e.kind = "content";
                        e.text = std::string(track(b.substr(0, j)));
                        out.push_back(std::move(e));
                        b.erase(0, j);
                    }
                    return out;
                }
                // an opener inside a code fence or inline code is a quoted example: text
                if (!by_id) {
                    const Snap snap = this->snap();
                    track(b.substr(0, i));
                    const bool in_code_now = in_code();
                    restore(snap);
                    if (in_code_now) {
                        Event e;
                        e.kind = "content";
                        e.text = std::string(track(b.substr(0, i + call_open.size())));
                        out.push_back(std::move(e));
                        b.erase(0, i + call_open.size());
                        continue;
                    }
                    std::string rest(lstrip_py(b.substr(i + call_open.size())));
                    if (rest.size() < FUNC_START.size() && FUNC_START.starts_with(rest)) return out;
                    if (!rest.starts_with(FUNC_START)) {
                        // a tag the answer names but no call follows: the text it writes
                        Event e;
                        e.kind = "content";
                        e.text = std::string(track(b.substr(0, i + call_open.size())));
                        out.push_back(std::move(e));
                        b.erase(0, i + call_open.size());
                        continue;
                    }
                }
                if (i != 0 && (!strip_py(b.substr(0, i)).empty() || !trim_newlines)) {
                    std::string head = b.substr(0, i);
                    if (trim_newlines) {
                        while (!head.empty() && head.back() == '\n') head.pop_back();
                    }
                    Event e;
                    e.kind = "content";
                    e.text = std::string(track(head));
                    out.push_back(std::move(e));
                }
                open_call(i);
            } else {
                std::string& b = buf();
                const long i = call_has_end && (final || call_check) ? call_end_at(final) : -1;
                if (i < 0 && !final) call_check = false;
                if (stream_tools) {
                    if (i >= 0) {
                        // scan only the call, closed: its </tool_call> tells a quoted close inside a value
                        const std::string whole = b;
                        buf_store = whole.substr(0, (size_t) i + call_close.size());
                        call_parts.clear();
                        scan_tail_set = false;
                        param_has_end = true;
                        param_wait_tags = false;
                        auto more = scan(true);
                        out.insert(out.end(), more.begin(), more.end());
                        more = close_scan();
                        out.insert(out.end(), more.begin(), more.end());
                        buf_store = whole;
                        // the caches recompute for the new buffer
                        set_buf(buf_store);
                    } else {
                        auto more = scan(final);
                        out.insert(out.end(), more.begin(), more.end());
                    }
                }
                if (i < 0) return out;
                const std::string body = b.substr(0, (size_t) i);
                buf_store = b.substr((size_t) i + call_close.size());
                call_parts.clear();
                std::string stripped = strip_py(body);
                const size_t f = stripped.find(FUNC_START);
                std::string name;
                if (f == 0) {
                    const size_t ng = stripped.find('>');
                    name = stripped.substr(FUNC_START.size(), ng == std::string::npos
                                                                ? std::string::npos
                                                                : ng - FUNC_START.size());
                }
                try {
                    const JsonValue* schema = schema_of(name);
                    // a fresh identity, as the oracle's parse_tool_call mints a new uuid; it stays invisible
                    // when the streamed call replaces it right after, so the counter moves only then
                    const std::string minted = scall ? scall->id : "call_" + std::to_string(++call_counter);
                    ToolCall call = parse_tool_call(body, schema, minted);
                    Event e;
                    e.kind = "tool_call";
                    e.call = std::make_shared<ToolCall>(std::move(call));
                    out.push_back(std::move(e));
                } catch (const std::exception&) {
                    Event e;
                    e.kind = think_open ? "reasoning" : "content";
                    e.text = call_open + body + call_close;
                    out.push_back(std::move(e));
                    reset_scan();
                    state = "content";
                    lead = true;
                    continue;
                }
                reset_scan();
                state = "content";
                lead = true;
            }
        }
    }

    /// End of generation: flush what is held (an unterminated call becomes content; an announced one is left
    /// unfinished with no "tool_call"). `capped`: the token cap ended the output, so an unterminated call is
    /// cut, not text, and is dropped as the other dialects' parsers drop one.
    virtual std::vector<Event> finish(bool capped = false) {
        std::vector<Event> out;
        auto more = feed("", true);
        out.insert(out.end(), more.begin(), more.end());
        if (state == "call" && stream_tools && scall != nullptr) {
            if (ss == "done") {   // only </tool_call> is missing
                try {
                    const JsonValue* schema = schema_of(scall->name);
                    ToolCall call = parse_tool_call(buf(), schema, scall->id);
                    Event e;
                    e.kind = "tool_call";
                    e.call = std::make_shared<ToolCall>(std::move(call));
                    out.push_back(std::move(e));
                } catch (const std::exception&) {
                    Event e;
                    e.kind = "tool_call";
                    e.call = scall;
                    out.push_back(std::move(e));
                }
            }
            set_buf("");
            reset_scan();
            return out;
        }
        if (state == "call" && capped) {
            set_buf("");
            state = "content";
            reset_scan();
            return out;
        }
        const bool thinks = state == "reasoning" || (state == "content" && think_open);
        if (thinks && buf() == think_close) {   // the output ends on a held tag: the thinking's end
            set_buf("");
            state = "content";
            think_open = false;
        }
        if (!buf().empty()) {
            Event e;
            e.kind = thinks ? "reasoning" : "content";
            e.text = state != "call" ? buf() : call_open + buf();
            out.push_back(std::move(e));
            set_buf("");
        }
        return out;
    }
};

/// The answer so far ends just inside a quote the model opened: one quote character whose count on its line is
/// odd (the oracle's ends_in_a_quote, over the parser's line and dquotes).
inline bool ends_in_a_quote(const OutputParser& parser) {
    const std::string& line = parser.line;
    if (line.empty()) return false;
    const char quote = line.back();
    if (quote != '"' && quote != '\'' && quote != '`') return false;
    size_t run = 0;
    while (run < line.size() && line[line.size() - 1 - run] == quote) ++run;
    if (run != 1) return false;                                   // ``` or "" is no opening quote
    const std::string before = line.size() >= 2 ? line.substr(line.size() - 2, 1) : "";
    if (quote != '`' && (before == "." || before == "!" || before == "?")) return false;
    if (quote == '"') {
        const bool opener = before == " " || before == "\t" || before == "(" || before == "[" || before == "{" ||
                            before == ":" || before == "=" || before == ",";
        if (!opener && (parser.dquotes + dquote_count(line)) % 2 == 0) return false;
    }
    const std::string counted = quote == '\'' ? without_inner_apostrophes(line) : line;
    long n = 0;
    for (char c : counted)
        if (c == quote) ++n;
    return n % 2 == 1;
}

}  // namespace tcall
}  // namespace basalt::program::serve
