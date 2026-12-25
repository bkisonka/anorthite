// src/program/serve/tool_calls.hpp - the output-parser primitives, ported 1:1 from the python oracle's
// serve/tool_calls.py (F4): the call tags, the parameter close mechanics (quoted calls, reopened parameters,
// the #523 repeated-tag rule), tool_choice, parameter decoding by schema, hold_back and parse_tool_call.
// Schemas run on the grammar's ordered JsonValue (deref comes from schema_tool_params - one source of the
// $ref semantics); decoded values are nlohmann ordered JSON, dumped the way python's json.dumps does, since
// the golden corpus compares the streamed pieces byte for byte.
//
// The python strings the port matches on are UTF-8 here; every index the parser computes sits on a tag or
// marker boundary (ASCII, or one whole multibyte token), so byte indices select the same text python's
// character indices do. The two places python counts CHARACTERS on arbitrary text (hold-back prefix lengths
// and the quote-mention window) work in codepoints via utf8_tail_bytes below.
#pragma once

#include "../grammar/schema_tool_params.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../grammar/json_value.hpp"

namespace basalt::program::serve {
namespace tcall {

using Json = nlohmann::ordered_json;
using grammar::JsonValue;

// ------------------------------------------------------------------------------------------------ events
struct ToolCall {
    std::string id;        // "call_" + a per-parser counter (the oracle's uuid, deterministic for the corpus)
    std::string name;
    Json arguments = Json::object();
};

struct Event {
    std::string kind;      // "reasoning" | "content" | "tool_call" | "tool_start" | "tool_args"
    std::string text;
    std::shared_ptr<ToolCall> call;
};

// The tags as the by-text parser reads them.
inline constexpr std::string_view THINK_END = "</think>";
inline constexpr size_t THINK_QUOTE_WINDOW = 4;
inline constexpr std::string_view CALL_START = "<tool_call>";
inline constexpr std::string_view CALL_END = "</tool_call>";
inline constexpr std::string_view PARAM_END = "</parameter>";
inline constexpr std::string_view FUNC_END = "</function>";
inline constexpr std::string_view PARAM_START = "<parameter=";
inline constexpr std::string_view FUNC_START = "<function=";

// ------------------------------------------------------------------------------------------------ utf-8 helpers
inline size_t utf8_count(std::string_view s) {
    size_t n = 0;
    for (char c : s) n += (c & 0xC0) != 0x80;
    return n;
}

/// The byte length of the last `cp` codepoints (all of it when the text is shorter).
inline size_t utf8_tail_bytes(std::string_view s, size_t cp) {
    size_t i = s.size();
    while (i > 0 && cp > 0) {
        --i;
        while (i > 0 && (s[i] & 0xC0) == 0x80) --i;
        --cp;
    }
    return s.size() - i;
}

/// Decodes the codepoint at `i` and advances it.
inline uint32_t utf8_next(std::string_view s, size_t& i) {
    const unsigned char c = (unsigned char) s[i];
    int n = 1;
    if (c >= 0xF0) n = 4;
    else if (c >= 0xE0) n = 3;
    else if (c >= 0xC0) n = 2;
    uint32_t cp = c & (n == 4 ? 0x07u : n == 3 ? 0x0Fu : n == 2 ? 0x1Fu : 0x7Fu);
    for (int k = 1; k < n && i + (size_t) k < s.size(); ++k)
        cp = (cp << 6) | ((unsigned char) s[i + (size_t) k] & 0x3F);
    i += (size_t) n;
    return cp;
}

inline std::string utf8_encode(uint32_t cp) {
    std::string o;
    if (cp < 0x80) o += (char) cp;
    else if (cp < 0x800) { o += (char) (0xC0 | (cp >> 6)); o += (char) (0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
        o += (char) (0xE0 | (cp >> 12));
        o += (char) (0x80 | ((cp >> 6) & 0x3F));
        o += (char) (0x80 | (cp & 0x3F));
    } else {
        o += (char) (0xF0 | (cp >> 18));
        o += (char) (0x80 | ((cp >> 12) & 0x3F));
        o += (char) (0x80 | ((cp >> 6) & 0x3F));
        o += (char) (0x80 | (cp & 0x3F));
    }
    return o;
}

// ------------------------------------------------------------------------------------------------ python str helpers
/// str.isspace(): ASCII whitespace, the C0 separators, NEL, NBSP and the Unicode spaces.
inline bool isspace_py(uint32_t cp) {
    if (cp < 0x80) return cp == 0x20 || (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x1F);
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline bool is_word_py(uint32_t cp) {   // re's \w, to the corpus' fidelity: word chars plus the non-ASCII rest
    return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9') || cp == '_' ||
           cp >= 0x80;
}

inline std::string_view lstrip_py(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t j = i;
        if (!isspace_py(utf8_next(s, j))) break;
        i = j;
    }
    return s.substr(i);
}

inline std::string_view rstrip_py(std::string_view s) {
    size_t end = s.size();
    while (end > 0) {
        size_t start = end - 1;
        while (start > 0 && (s[start] & 0xC0) == 0x80) --start;
        size_t j = start;
        if (!isspace_py(utf8_next(s, j))) break;
        end = start;
    }
    return s.substr(0, end);
}

inline std::string strip_py(std::string_view s) { return std::string(rstrip_py(lstrip_py(s))); }

/// The raw tool grammar's whitespace the close mechanics strip (" \t\r\n\v\f" of the oracle) - ASCII only,
/// unlike str.strip(): an NBSP between the tags is not whitespace there.
inline std::string_view lstrip_gap(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char) s[i];
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\v' && c != '\f') break;
        ++i;
    }
    return s.substr(i);
}

inline std::string_view rstrip_gap(std::string_view s) {
    size_t end = s.size();
    while (end > 0) {
        const unsigned char c = (unsigned char) s[end - 1];
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\v' && c != '\f') break;
        --end;
    }
    return s.substr(0, end);
}

inline bool strip_is(std::string_view s, std::string_view word) { return strip_py(s) == word; }

/// The end of `text` that may still be the start of `tag`: its last len(tag) - 1 CHARACTERS (the oracle's _tail).
inline std::string_view tail_of(std::string_view text, std::string_view tag) {
    const size_t n = utf8_count(tag);
    return n > 1 ? text.substr(text.size() - utf8_tail_bytes(text, n - 1)) : std::string_view();
}

inline size_t count_of(std::string_view s, std::string_view tag, size_t to) {
    size_t n = 0, at = 0;
    while (at < to && at + tag.size() <= s.size()) {
        const size_t hit = s.find(tag, at);
        if (hit == std::string_view::npos || hit + tag.size() > to) break;
        ++n;
        at = hit + 1;
    }
    return n;
}

// ------------------------------------------------------------------------------------------------ JSON writing
/// The body of a JSON string, escaped the way python's json.dumps does: always " and \ and the C0 controls;
/// `ensure_ascii` also turns every codepoint past ~ into \uxxxx (surrogate pairs past BMP), lowercase hex.
inline void py_escape(std::string& out, std::string_view s, bool ensure_ascii) {
    size_t i = 0;
    while (i < s.size()) {
        if ((unsigned char) s[i] < 0x80) {   // an ASCII byte
            const char c = s[i];
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if ((unsigned char) c < 0x20 || (ensure_ascii && (unsigned char) c > 0x7E)) {
                        char buf[8];
                        std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned char) c);
                        out += buf;
                    } else {
                        out += c;
                    }
            }
            ++i;
            continue;
        }
        const size_t start = i;
        const uint32_t cp = utf8_next(s, i);
        if (cp < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", cp);
            out += buf;
        } else if (!ensure_ascii) {
            out += s.substr(start, i - start);
        } else if (cp > 0x7E && cp < 0x10000) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", cp);
            out += buf;
        } else if (cp >= 0x10000) {   // a surrogate pair, the high one first
            const uint32_t v = cp - 0x10000;
            char buf[16];
            std::snprintf(buf, sizeof buf, "\\u%04x\\u%04x", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF));
            out += buf;
        } else {
            out += s.substr(start, i - start);
        }
    }
}

/// json.dumps(value, ensure_ascii=..., separators=compact ? (",", ":") : (", ", ": ")): the oracle's argument
/// pieces and streamed JSON. Floats dump as nlohmann writes them (the arguments themselves are compared as
/// JSON objects, so only the string and structure forms must match the oracle byte for byte).
inline void dump_json(const Json& v, bool ensure_ascii, bool compact, std::string& out) {
    switch (v.type()) {
        case Json::value_t::null: out += "null"; return;
        case Json::value_t::boolean: out += v.get<bool>() ? "true" : "false"; return;
        case Json::value_t::number_integer: out += std::to_string(v.get<long long>()); return;
        case Json::value_t::number_unsigned: out += std::to_string(v.get<unsigned long long>()); return;
        case Json::value_t::number_float: out += v.dump(); return;
        case Json::value_t::string: {
            out += '"';
            py_escape(out, v.get_ref<const std::string&>(), ensure_ascii);
            out += '"';
            return;
        }
        default: break;
    }
    const char* item_sep = compact ? "," : ", ";
    const char* key_sep = compact ? ":" : ": ";
    if (v.is_array()) {
        out += '[';
        bool first = true;
        for (const auto& x : v) {
            if (!first) out += item_sep;
            first = false;
            dump_json(x, ensure_ascii, compact, out);
        }
        out += ']';
        return;
    }
    out += '{';
    bool first = true;
    for (const auto& it : v.items()) {
        if (!first) out += item_sep;
        first = false;
        out += '"';
        py_escape(out, it.key(), ensure_ascii);
        out += '"';
        out += key_sep;
        dump_json(it.value(), ensure_ascii, compact, out);
    }
    out += '}';
}

inline std::string escape_str(std::string_view s, bool ensure_ascii) {
    std::string out;
    py_escape(out, s, ensure_ascii);
    return out;
}

inline std::string dump_json_str(const Json& v, bool ensure_ascii, bool compact) {
    std::string out;
    dump_json(v, ensure_ascii, compact, out);
    return out;
}

// ------------------------------------------------------------------------------------------------ JSON reading
/// A strict JSON value scan in the shape python's json.loads and JSONDecoder().raw_decode give the parser:
/// whole-text loads and leading-value scans with the end offset (gemma4's strings, inkling2's JSON calls).
struct JsonScan {
    enum Status { Ok, Error };
    Status status = Error;
    Json value;      // Ok: the value
    size_t end = 0;  // Ok: the offset just past it
};

inline JsonScan json_scan(std::string_view s, size_t pos, int depth = 0);

inline JsonScan json_scan_ws(std::string_view s, size_t pos, int depth) {
    while (pos < s.size() && isspace_py((unsigned char) s[pos])) ++pos;
    return json_scan(s, pos, depth);
}

inline JsonScan json_scan_string(std::string_view s, size_t pos) {
    // at s[pos] == '"': a strict JSON string; unescaped C0 controls and bad escapes are errors
    JsonScan r;
    ++pos;
    std::string out;
    while (pos < s.size()) {
        const char c = s[pos];
        if (c == '"') {
            r.status = JsonScan::Ok;
            r.value = Json(std::move(out));
            r.end = pos + 1;
            return r;
        }
        if (c == '\\') {
            if (pos + 1 >= s.size()) return r;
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
                    if (pos + 4 > s.size()) return r;
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s[pos + (size_t) k];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp += (uint32_t) (h - '0');
                        else if (h >= 'a' && h <= 'f') cp += (uint32_t) (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp += (uint32_t) (h - 'A' + 10);
                        else return r;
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
                default: return r;   // a bad escape is an error, like python's
            }
            continue;
        }
        if ((unsigned char) c < 0x20) return r;   // a raw control character: python's strict parser refuses
        out += c;
        ++pos;
    }
    return r;   // the text ended inside the string
}

inline JsonScan json_scan(std::string_view s, size_t pos, int depth) {
    JsonScan r;
    if (depth > 200 || pos >= s.size()) return r;
    const char c = s[pos];
    if (c == '"') return json_scan_string(s, pos);
    if (s.compare(pos, 4, "true") == 0) {
        r.status = JsonScan::Ok;
        r.value = Json(true);
        r.end = pos + 4;
        return r;
    }
    if (s.compare(pos, 5, "false") == 0) {
        r.status = JsonScan::Ok;
        r.value = Json(false);
        r.end = pos + 5;
        return r;
    }
    if (s.compare(pos, 4, "null") == 0) {
        r.status = JsonScan::Ok;
        r.value = Json();
        r.end = pos + 4;
        return r;
    }
    if (c == '{' || c == '[') {
        if (depth > 200) return r;
        Json arr = Json::array();
        Json obj = Json::object();
        const bool is_array = c == '[';
        size_t p = pos + 1;
        bool first = true;
        while (true) {
            while (p < s.size() && isspace_py((unsigned char) s[p])) ++p;
            if (p >= s.size()) return r;   // the text ended inside the container
            if ((is_array && s[p] == ']') || (!is_array && s[p] == '}')) {
                r.status = JsonScan::Ok;
                r.value = is_array ? std::move(arr) : std::move(obj);
                r.end = p + 1;
                return r;
            }
            if (!first) {
                if (s[p] != ',') return r;
                ++p;
                while (p < s.size() && isspace_py((unsigned char) s[p])) ++p;
                if (p >= s.size()) return r;
                if ((is_array && s[p] == ']') || (!is_array && s[p] == '}')) return r;   // python: no trailing comma
            }
            first = false;
            if (is_array) {
                JsonScan v = json_scan_ws(s, p, depth + 1);
                if (v.status != JsonScan::Ok) return r;
                arr.push_back(std::move(v.value));
                p = v.end;
            } else {
                if (p >= s.size() || s[p] != '"') return r;
                JsonScan key = json_scan_string(s, p);
                if (key.status != JsonScan::Ok) return r;
                p = key.end;
                while (p < s.size() && isspace_py((unsigned char) s[p])) ++p;
                if (p >= s.size() || s[p] != ':') return r;
                ++p;
                JsonScan v = json_scan_ws(s, p, depth + 1);
                if (v.status != JsonScan::Ok) return r;
                obj[key.value.get<std::string>()] = std::move(v.value);
                p = v.end;
            }
        }
    }
    // a number: -?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)? - python json's strict grammar (no Infinity/NaN here)
    size_t p = pos;
    bool integral = true;
    if (p < s.size() && s[p] == '-') ++p;
    if (p >= s.size() || !std::isdigit((unsigned char) s[p])) return r;
    if (s[p] == '0') ++p;
    else while (p < s.size() && std::isdigit((unsigned char) s[p])) ++p;
    if (p < s.size() && s[p] == '.') {
        integral = false;
        ++p;
        const size_t digits0 = p;
        while (p < s.size() && std::isdigit((unsigned char) s[p])) ++p;
        if (p == digits0) return r;
    }
    if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
        integral = false;
        ++p;
        if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
        const size_t digits0 = p;
        while (p < s.size() && std::isdigit((unsigned char) s[p])) ++p;
        if (p == digits0) return r;
    }
    const std::string raw(s.substr(pos, p - pos));
    r.status = JsonScan::Ok;
    r.end = p;
    if (integral) {
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(raw.c_str(), &end, 10);
        if (errno == 0 && end && *end == 0) {
            r.value = Json(v);
            return r;
        }
    }
    r.value = Json(std::strtod(raw.c_str(), nullptr));
    return r;
}

/// json.loads(text): a whole-text strict parse; false when it does not parse (or leaves trailing data).
inline bool json_loads(std::string_view text, Json& out) {
    JsonScan r = json_scan_ws(text, 0, 0);
    if (r.status != JsonScan::Ok) return false;
    while (r.end < text.size() && isspace_py((unsigned char) text[r.end])) ++r.end;
    if (r.end != text.size()) return false;
    out = std::move(r.value);
    return true;
}

/// JSONDecoder().raw_decode(text, i): the value written at `i`; Ok with its end, or Error (python's callers
/// tell a cut-off string from a bad one themselves).
inline JsonScan json_raw_decode(std::string_view text, size_t i = 0) { return json_scan(text, i, 0); }

// ------------------------------------------------------------------------------------------------ schema layer
/// Semantic JSON equality the way python compares schemas (objects order-insensitive, 1 == 1.0).
inline bool jv_equal(const JsonValue* a, const JsonValue* b) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (a->type != b->type) {
        const bool an = a->type == JsonValue::Type::Number, bn = b->type == JsonValue::Type::Number;
        if (!an || !bn) return false;
    }
    switch (a->type) {
        case JsonValue::Type::Null: return true;
        case JsonValue::Type::Bool: return a->b == b->b;
        case JsonValue::Type::Number: {
            char* end = nullptr;
            const double x = std::strtod(a->s.c_str(), &end);
            const double y = std::strtod(b->s.c_str(), nullptr);
            (void) end;
            return x == y;
        }
        case JsonValue::Type::String: return a->s == b->s;
        case JsonValue::Type::Array: {
            if (a->items.size() != b->items.size()) return false;
            for (size_t i = 0; i < a->items.size(); ++i)
                if (!jv_equal(&a->items[i], &b->items[i])) return false;
            return true;
        }
        case JsonValue::Type::Object: {
            if (a->members.size() != b->members.size()) return false;
            for (const auto& m : a->members) {
                const JsonValue* o = b->get(m.first);
                if (!o || !jv_equal(&m.second, o)) return false;
            }
            return true;
        }
    }
    return false;
}

/// nlohmann -> the grammar's JsonValue (one conversion at parser construction; schemas are small).
inline void json_to_jv(const Json& v, JsonValue& out) {
    switch (v.type()) {
        case Json::value_t::null: out = JsonValue(); return;
        case Json::value_t::boolean:
            out = JsonValue();
            out.type = JsonValue::Type::Bool;
            out.b = v.get<bool>();
            return;
        case Json::value_t::number_integer:
        case Json::value_t::number_unsigned:
        case Json::value_t::number_float:
            out = JsonValue();
            out.type = JsonValue::Type::Number;
            out.s = v.dump();
            return;
        case Json::value_t::string:
            out = JsonValue();
            out.type = JsonValue::Type::String;
            out.s = v.get<std::string>();
            return;
        case Json::value_t::array: {
            out = JsonValue();
            out.type = JsonValue::Type::Array;
            out.items.reserve(v.size());
            for (const auto& x : v) {
                JsonValue item;
                json_to_jv(x, item);
                out.items.push_back(std::move(item));
            }
            return;
        }
        default: {
            out = JsonValue();
            out.type = JsonValue::Type::Object;
            for (const auto& it : v.items()) {
                JsonValue m;
                json_to_jv(it.value(), m);
                out.set(it.key(), std::move(m));
            }
            return;
        }
    }
}

/// The oracle's _deref, over the grammar's one $ref implementation; a non-dict schema passes through.
inline const JsonValue* deref(const JsonValue* root, const JsonValue* s) {
    if (!s || !s->is(JsonValue::Type::Object)) return s;
    return grammar::tool_params::deref(root, s);
}

/// _is_string_choice_union: tool_params::string_choice_union's predicate is the oracle's (no deref, the same
/// key and value checks); its non-empty result says the union writes as raw tool text.
inline bool is_string_choice_union(const JsonValue& schema) {
    return !grammar::tool_params::string_choice_union(schema).empty();
}

/// _is_bare_type_union: the oracle's own walk (tool_params::bare_type_union derefs the branches, the oracle
/// does not - a $ref branch keys the check - so the parser keeps its own). Returns (text, null).
inline std::pair<bool, bool> is_bare_type_union(const JsonValue& schema) {
    using T = JsonValue::Type;
    if (!schema.is(T::Object)) return {false, false};
    if ((schema.get("oneOf") != nullptr) == (schema.get("anyOf") != nullptr)) return {false, false};
    for (const char* k : {"type", "enum", "const", "properties", "items", "allOf"})
        if (schema.get(k)) return {false, false};
    const JsonValue* branches = schema.get("oneOf") ? schema.get("oneOf") : schema.get("anyOf");
    if (!branches->is(T::Array) || branches->items.empty()) return {false, false};
    bool text = false, null = false;
    for (const JsonValue& b : branches->items) {
        if (!b.is(T::Object)) return {false, false};
        for (const auto& m : b.members)
            if (m.first != "type" && m.first != "title" && m.first != "description") return {false, false};
        const JsonValue* bt = b.get("type");
        if (!bt) return {false, false};
        if (bt->is(T::String)) {
            if (bt->s == "string") text = true;
            else if (bt->s == "null") null = true;
        } else if (bt->is(T::Array) && !bt->items.empty()) {
            for (const JsonValue& x : bt->items) {
                if (!x.is(T::String)) return {false, false};
                if (x.s == "string") text = true;
                if (x.s == "null") null = true;
            }
        } else {
            return {false, false};
        }
    }
    return {text, null};
}

/// _text_kinds: (text, null) - whether the grammar lets the model write the parameter as raw text, and whether
/// null is one of its types.
inline std::pair<bool, bool> text_kinds(const JsonValue* schema) {
    using T = JsonValue::Type;
    if (!schema || !schema->is(T::Object)) return {false, false};
    const JsonValue* e = schema->get("enum");
    if (e && e->is(T::Array) && !e->items.empty()) {
        for (const JsonValue& v : e->items)
            if (!v.is(T::String)) return {false, false};
        return {true, false};
    }
    const JsonValue* t = schema->get("type");
    if (t && t->is(T::String)) return {t->s == "string", t->s == "null"};
    if (t && t->is(T::Array)) {
        bool text = false, null = false;
        for (const JsonValue& v : t->items) {
            if (!v.is(T::String)) return {false, false};
            text = text || v.s == "string";
            null = null || v.s == "null";
        }
        return {text, null};
    }
    if (t || schema->get("enum") || schema->get("const") || schema->get("properties") || schema->get("items"))
        return {false, false};
    if (is_string_choice_union(*schema)) return {true, false};
    const auto bare = is_bare_type_union(*schema);
    if (bare.first) return {true, bare.second};
    // a single oneOf/anyOf/allOf union of plain string/null branches
    const JsonValue* union_arr = nullptr;
    const char* union_key = nullptr;
    for (const char* k : {"anyOf", "oneOf", "allOf"}) {
        const JsonValue* v = schema->get(k);
        if (v && v->is(T::Array)) {
            if (union_arr) return {false, false};
            union_arr = v;
            union_key = k;
        }
    }
    if (!union_arr || union_arr->items.empty()) return {false, false};
    if (std::string_view(union_key) == "allOf" && union_arr->items.size() != 1) return {false, false};
    bool text = false, null = false;
    for (const JsonValue& b : union_arr->items) {
        const JsonValue* bt = b.is(T::Object) ? b.get("type") : nullptr;
        if (!bt) return {false, false};
        std::vector<std::string> types;
        if (bt->is(T::Array)) {
            for (const JsonValue& x : bt->items) types.push_back(x.is(T::String) ? x.s : std::string());
        } else {
            types.push_back(bt->is(T::String) ? bt->s : std::string());
        }
        if (types.empty()) return {false, false};
        for (const std::string& x : types)
            if (x != "string" && x != "null") return {false, false};
        for (const char* k : {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"})
            if (b.get(k)) return {false, false};
        text = text || std::find(types.begin(), types.end(), "string") != types.end();
        null = null || std::find(types.begin(), types.end(), "null") != types.end();
    }
    return {text, null};
}

/// Whether a parameter value begins a JSON object (`{` followed by `"` or `}`, whitespace aside).
inline bool starts_json_object(std::string_view value) {
    std::string_view s = lstrip_py(value);
    if (!s.starts_with("{")) return false;
    s = lstrip_py(s.substr(1));
    return !s.empty() && (s.front() == '"' || s.front() == '}');
}

bool string_object_union(const JsonValue& schema);   // forward (defined below)

/// _may_reopen: text may contain a repeated parameter tag; a JSON object may not.
inline bool may_reopen(const JsonValue* schema, std::string_view value) {
    if (!schema || schema->type != JsonValue::Type::Object) return true;   // python None (an absent schema)
    if (text_kinds(schema).first) return true;
    return string_object_union(*schema) && !starts_json_object(value);
}

/// _object_text_types: refs in a string-or-object union resolved, its leaf types collected; an empty `types`
/// for an ambiguous branch. `out` (when given) receives the rebuilt schema.
inline const JsonValue* object_text_types(const JsonValue* root, const JsonValue* schema,
                                          std::vector<std::string>& types, JsonValue* out, int depth = 0) {
    using T = JsonValue::Type;
    schema = deref(root, schema);
    if (!schema || !schema->is(T::Object)) return schema;
    if (out) *out = *schema;
    const JsonValue* t = schema->get("type");
    if (t && t->is(T::String) && t->s == "object") {
        types = {"object"};
        return schema;
    }
    static const char* structural[] = {"enum", "const", "anyOf", "oneOf", "allOf", "properties", "items"};
    const auto has_any = [&](std::initializer_list<const char*> keys) {
        for (const char* k : keys)
            if (schema->get(k)) return true;
        return false;
    };
    if (t && t->is(T::String) && t->s == "string" && !has_any({structural[0], structural[1], structural[3],
                                                               structural[4], structural[5], structural[6]})) {
        types = {"string"};
        return schema;
    }
    if (t && t->is(T::Array)) {
        bool has_string = false, all_so = true;
        std::vector<std::string> set;
        for (const JsonValue& v : t->items) {
            if (!v.is(T::String)) { all_so = false; break; }
            has_string = has_string || v.s == "string";
            if (v.s != "string" && v.s != "object") all_so = false;
            set.push_back(v.s);
        }
        if (has_string && all_so && !has_any({"enum", "const", "anyOf", "oneOf", "allOf"})) {
            for (const std::string& x : set)
                if (std::find(types.begin(), types.end(), x) == types.end()) types.push_back(x);
            return schema;
        }
    }
    if (t != nullptr || schema->get("enum") || schema->get("const") || schema->get("properties") ||
        schema->get("items")) {
        types.clear();
        return schema;
    }
    for (const char* k : {"oneOf", "anyOf", "allOf"}) {
        const JsonValue* branches = schema->get(k);
        if (!branches || !branches->is(T::Array) || branches->items.empty()) continue;
        if (std::string_view(k) == "allOf" && branches->items.size() != 1) continue;
        std::vector<std::string> found_types;
        std::vector<JsonValue> found;
        bool all = true;
        for (const JsonValue& b : branches->items) {
            JsonValue branch_out;
            std::vector<std::string> sub;
            object_text_types(root, &b, sub, &branch_out, depth + 1);
            if (sub.empty()) { all = false; break; }
            found_types.insert(found_types.end(), sub.begin(), sub.end());
            found.push_back(std::move(branch_out));
        }
        if (all) {
            if (out) {
                *out = *schema;
                JsonValue arr;
                arr.type = T::Array;
                arr.items = std::move(found);
                out->set(k, std::move(arr));
            }
            // the oracle unions the leaf types into a set: the same leaf twice counts once
            for (const std::string& x : found_types)
                if (std::find(types.begin(), types.end(), x) == types.end()) types.push_back(x);
            return schema;
        }
        types.clear();
        return schema;
    }
    return schema;
}

/// _string_object_union: the mixed form whose branches are only string and object.
inline bool string_object_union(const JsonValue& schema) {
    std::vector<std::string> types;
    JsonValue mixed;
    object_text_types(nullptr, &schema, types, &mixed);
    const bool so = types.size() == 2 && std::find(types.begin(), types.end(), "string") != types.end() &&
                    std::find(types.begin(), types.end(), "object") != types.end();
    return so && !text_kinds(&mixed).first;
}

/// _resolve_mixed_parameter: refs nested inside a string-or-object union resolved, the union's structure kept.
inline JsonValue resolve_mixed_parameter(const JsonValue* root, const JsonValue* schema) {
    std::vector<std::string> types;
    JsonValue mixed;
    object_text_types(root, schema, types, &mixed);
    const bool so = types.size() == 2 && std::find(types.begin(), types.end(), "string") != types.end() &&
                    std::find(types.begin(), types.end(), "object") != types.end();
    if (so && !text_kinds(&mixed).first) return mixed;
    return *schema;
}

/// _union_variants: the object variants of a oneOf/anyOf union, nested unions flattened (first-seen order, as
/// python's list does).
inline void union_variants(const JsonValue* root, const JsonValue* schema, std::vector<const JsonValue*>& out,
                           int depth = 0) {
    using T = JsonValue::Type;
    schema = deref(root, schema);
    if (!schema || !schema->is(T::Object) || depth > 8) return;
    bool unions = false;
    for (const char* k : {"oneOf", "anyOf"}) {
        const JsonValue* u = schema->get(k);
        if (u && u->is(T::Array)) {
            unions = true;
            for (const JsonValue& alt : u->items) union_variants(root, &alt, out, depth + 1);
        }
    }
    const JsonValue* p = schema->get("properties");
    if (!unions && p && p->is(T::Object)) out.push_back(schema);
}

/// Two schemas for one property name in different variants: string enums are united, anything else becomes an
/// anyOf (the oracle's merge; equality is the semantic jv_equal, python's dict ==).
inline JsonValue merge_property(const JsonValue& cur, const JsonValue& add) {
    using T = JsonValue::Type;
    if (jv_equal(&cur, &add)) return cur;
    const auto string_enum = [](const JsonValue& s) {
        const JsonValue* e = s.is(T::Object) ? s.get("enum") : nullptr;
        if (!e || !e->is(T::Array)) return false;
        for (const JsonValue& v : e->items)
            if (!v.is(T::String)) return false;
        return true;
    };
    if (string_enum(cur) && string_enum(add)) {
        JsonValue merged = cur;
        JsonValue en = *cur.get("enum");
        for (const JsonValue& e : add.get("enum")->items) {
            bool seen = false;
            for (const JsonValue& x : en.items) seen = seen || x.s == e.s;
            if (!seen) en.items.push_back(e);
        }
        merged.set("enum", en);
        return merged;
    }
    JsonValue alts;
    alts.type = T::Array;
    const JsonValue* any = cur.get("anyOf");
    if (any && any->is(T::Array) && cur.members.size() == 1) alts = *any;
    else alts.items.push_back(cur);
    bool seen = false;
    for (const JsonValue& x : alts.items) seen = seen || jv_equal(&x, &add);
    if (!seen) alts.items.push_back(add);
    JsonValue merged;
    merged.type = T::Object;
    merged.set("anyOf", alts);
    return merged;
}

/// _tool_properties: a tool's parameter schemas by name. Parameters sent as a union take the properties of
/// every variant, string enums united, as the tool-call grammar does. `tool` may be null (python None).
using Props = std::vector<std::pair<std::string, JsonValue>>;

inline const JsonValue* props_find(const Props& props, std::string_view name) {
    for (const auto& kv : props)
        if (kv.first == name) return &kv.second;
    return nullptr;
}

inline Props properties_of(const JsonValue* tool) {
    using T = JsonValue::Type;
    Props out;
    const JsonValue* params = tool && tool->is(T::Object) ? tool->get("parameters") : nullptr;
    if (!params || !params->is(T::Object)) return out;
    const JsonValue* props = params->get("properties");
    if (props && props->is(T::Object) && !props->members.empty()) {
        for (const auto& m : props->members) out.emplace_back(m.first, resolve_mixed_parameter(params, &m.second));
        return out;
    }
    if (props != nullptr && !props->is(T::Object)) return out;
    std::vector<const JsonValue*> variants;
    for (const char* k : {"oneOf", "anyOf"}) {
        const JsonValue* u = params->get(k);
        if (u && u->is(T::Array))
            for (const JsonValue& alt : u->items) union_variants(params, &alt, variants);
    }
    std::vector<std::pair<std::string, JsonValue>> merged;   // first-seen order, like python's dict
    const auto find_merged = [&](const std::string& n) -> JsonValue* {
        for (auto& kv : merged)
            if (kv.first == n) return &kv.second;
        return nullptr;
    };
    for (const JsonValue* v : variants) {
        const JsonValue* vp = v->get("properties");
        for (const auto& m : vp->members) {
            const JsonValue* r = deref(params, &m.second);
            JsonValue value;
            if (r) value = *r;
            else value.type = T::Object;
            if (JsonValue* cur = find_merged(m.first)) *cur = merge_property(*cur, value);
            else merged.emplace_back(m.first, std::move(value));
        }
    }
    for (auto& kv : merged) out.emplace_back(kv.first, resolve_mixed_parameter(params, &kv.second));
    return out;
}

// ------------------------------------------------------------------------------------------------ decoding
/// A parameter's raw text as its declared value: kept as text when the schema allows a string (`null` is None
/// only where null is a type), else JSON-decoded when it parses (text when it does not).
inline Json decode_param(std::string_view value, const JsonValue* schema) {
    const auto [text, null] = text_kinds(schema);
    if (text) {
        if (null && strip_is(value, "null")) return Json();
        return Json(std::string(value));
    }
    Json decoded;
    if (!json_loads(value, decoded)) return Json(std::string(value));
    if (!schema || schema->type != JsonValue::Type::Object) return decoded;
    if (string_object_union(*schema) && !decoded.is_object() && !decoded.is_string())
        return Json(std::string(value));   // only a JSON object or quoted string has a typed interpretation here
    return decoded;
}

// ------------------------------------------------------------------------------------------------ close mechanics
/// How many `<function=NAME>(ws)(<parameter=|</function>)` quoted-open matches the text holds entirely before
/// `at` (the oracle's _QUOTED_OPEN.findall(text, 0, at)).
inline size_t count_quoted_opens(std::string_view text, size_t at) {
    size_t n = 0, i = 0;
    while ((i = text.find(FUNC_START, i)) != std::string_view::npos && i < at) {
        size_t k = i + FUNC_START.size();
        const size_t name0 = k;
        while (k < text.size()) {
            size_t next = k;
            const uint32_t cp = utf8_next(text, next);
            if (cp == '<' || cp == '>' || isspace_py(cp)) break;
            k = next;
        }
        if (k == name0 || k >= at || k >= text.size() || text[k] != '>') { ++i; continue; }
        size_t j = k + 1;
        while (j < text.size() && isspace_py((unsigned char) text[j])) ++j;
        if (j >= at) { ++i; continue; }
        if (text.compare(j, PARAM_START.size(), PARAM_START) == 0 ||
            text.compare(j, FUNC_END.size(), FUNC_END) == 0)
            ++n;
        i = j;
    }
    return n;
}

/// For the `</parameter>` at `at`: the index just past the `</function>` and `close` that follow it (the raw
/// grammar's whitespace between), or -1 when the three are not all there.
inline long full_close_end(std::string_view text, size_t at, std::string_view close = CALL_END) {
    std::string_view s = lstrip_gap(text.substr(at + PARAM_END.size()));
    if (!s.starts_with(FUNC_END)) return -1;
    s = lstrip_gap(s.substr(FUNC_END.size()));
    return s.starts_with(close) ? (long) (text.size() - s.size() + close.size()) : -1;
}

enum { kAgainNo = 0, kAgainYes = 1, kAgainUnknown = -1 };

/// The output after a whole `</parameter></function></tool_call>`: kAgainYes when it reaches another whole
/// close before any `<tool_call>` opens (the first close was then text inside the value); kAgainNo for a real
/// end; kAgainUnknown while the output cannot tell.
inline int closes_again(std::string_view rest, bool final, std::string_view close = CALL_END,
                        std::string_view opener = CALL_START) {
    if (strip_py(rest).empty()) return final ? kAgainNo : kAgainUnknown;
    const size_t opens = rest.find(opener);
    size_t at = rest.find(PARAM_END);
    while (at != std::string_view::npos && (opens == std::string_view::npos || at < opens)) {
        if (full_close_end(rest, at, close) >= 0) return kAgainYes;
        at = rest.find(PARAM_END, at + 1);
    }
    return final || opens != std::string_view::npos ? kAgainNo : kAgainUnknown;
}

/// Like param_end, also returning whether a -2 result can only resolve on a future tag. `name` null keeps the
/// reopened-parameter rule off.
inline std::pair<long, bool> param_end_info(std::string_view text, bool final, const std::string* name,
                                            std::string_view close = CALL_END,
                                            std::string_view opener = CALL_START) {
    long fallback = -1;
    size_t at = text.find(PARAM_END);
    while (at != std::string_view::npos) {
        const std::string_view after = lstrip_gap(text.substr(at + PARAM_END.size()));
        long candidate = -1;
        bool wait_tags = false;
        if (after.starts_with(PARAM_START)) {
            const size_t gt = after.find('>');
            if (gt == std::string_view::npos) {
                candidate = final ? (long) at : -2;
            } else {
                const std::string declared(strip_py(after.substr(PARAM_START.size(), gt - PARAM_START.size())));
                if (name == nullptr || declared != *name) candidate = (long) at;
            }
        } else if (after.starts_with(FUNC_END)) {
            const long end = full_close_end(text, at, close);
            if (end >= 0) {
                const int again = closes_again(text.substr((size_t) end), final, close, opener);
                if (again == kAgainUnknown) {
                    candidate = -2;
                    wait_tags = true;
                } else {
                    candidate = again == kAgainYes ? -1 : (long) at;
                }
            } else {
                const std::string_view tail = lstrip_gap(after.substr(FUNC_END.size()));
                // the </tool_call> may still be arriving: what follows it decides
                candidate = !final && (tail.empty() || close.starts_with(tail)) ? -2 : (long) at;
            }
        } else if (after.empty() || PARAM_START.starts_with(after) || FUNC_END.starts_with(after)) {
            candidate = final ? (long) at : -2;
        }
        if (candidate != -1) {
            // the close counts only when every <function=...> opener before it has its own plain </function>
            if ((long) count_quoted_opens(text, at) <= (long) count_of(text, FUNC_END, at)) {
                return {candidate, wait_tags};
            }
            if (fallback < 0) fallback = (long) at;
        }
        at = text.find(PARAM_END, at + 1);
    }
    // An unclosed quoted function must not hide the enclosing call at end of output.
    if (final) return {fallback, false};
    return {fallback >= 0 ? -2 : -1, fallback >= 0};
}

/// Find a structural parameter close, keeping quoted calls, a reopened parameter and a quoted whole call close
/// inside its value. -1: none yet; -2: candidate awaiting more output. `final` falls back to the plain close.
inline long param_end(std::string_view text, bool final = false, const std::string* name = nullptr) {
    return param_end_info(text, final, name).first;
}

/// Where a call body ends: the `</tool_call>` after its own `</function>` (found via param_end); -1: incomplete.
/// A body not in the call format ends at the first `</tool_call>`.
inline long call_end(std::string_view text, bool final = false) {
    std::string_view s = lstrip_py(text);
    size_t pos = text.size() - s.size();
    if (!s.starts_with(FUNC_START)) {
        const size_t hit = text.find(CALL_END);
        return FUNC_START.starts_with(s) ? -1 : (hit == std::string_view::npos ? -1 : (long) hit);
    }
    const size_t gt = text.find('>', pos);
    if (gt == std::string_view::npos) return -1;
    pos = gt + 1;
    while (true) {
        const std::string_view rest = text.substr(pos);
        s = lstrip_py(rest);
        pos += rest.size() - s.size();
        if (s.starts_with(PARAM_START)) {
            const size_t pgt = text.find('>', pos);
            if (pgt == std::string_view::npos) return -1;
            std::string pname(strip_py(s.substr(PARAM_START.size(), pgt - pos - PARAM_START.size())));
            const std::string_view inner = text.substr(pgt + 1);
            const long end = param_end(inner, final, &pname);
            if (end < 0) return -1;
            pos = pgt + 1 + (size_t) end + PARAM_END.size();
        } else if (s.starts_with(FUNC_END)) {
            const std::string_view after = text.substr(pos + FUNC_END.size());
            const std::string_view ls = lstrip_py(after);
            if (ls.starts_with(CALL_END)) return (long) (pos + FUNC_END.size() + (after.size() - ls.size()));
            return CALL_END.starts_with(ls) ? -1 : (long) text.find(CALL_END, pos);
        } else if (s.empty() || PARAM_START.starts_with(s) || FUNC_END.starts_with(s)) {
            return -1;
        } else {
            const size_t hit = text.find(CALL_END, pos);
            return hit == std::string_view::npos ? -1 : (long) hit;
        }
    }
}

// ------------------------------------------------------------------------------------------------ hold back
/// Length of the longest suffix of `text` (in BYTES) that is a proper prefix of one of `tags`, counted in
/// codepoints: what a streaming parser holds back until it knows whether a tag follows.
inline size_t hold_back(std::string_view text, std::vector<std::string> tags) {
    if (text.empty() || tags.empty()) return 0;
    bool any = false;
    for (const std::string& t : tags)
        if (!t.empty()) any = true;
    if (!any) return 0;
    size_t best_bytes = 0;
    for (const std::string& tag : tags) {
        const size_t n = utf8_count(tag);
        for (size_t p = 1; p < n; ++p) {
            // the first `p` codepoints of tag
            size_t prefix_bytes = 0;
            {
                std::string_view t(tag);
                size_t i = 0;
                for (size_t c = 0; c < p && i < t.size(); ++c) utf8_next(t, i);
                prefix_bytes = i;
            }
            if (prefix_bytes == 0 || prefix_bytes > text.size()) continue;
            if (text.substr(text.size() - prefix_bytes) == std::string_view(tag).substr(0, prefix_bytes))
                best_bytes = std::max(best_bytes, prefix_bytes);
        }
    }
    return best_bytes;
}

// ------------------------------------------------------------------------------------------------ parse a call
/// `<function=NAME>...</function>` -> ToolCall. Values are JSON-decoded when the schema says non-string
/// (without a schema: when they parse as JSON objects, arrays, numbers or booleans).
inline ToolCall parse_tool_call(std::string_view body_view, const JsonValue* schema, const std::string& id) {
    const std::string body = strip_py(body_view);   // a copy: the strips return fresh strings
    if (!body.starts_with(FUNC_START)) throw std::runtime_error("malformed tool call");
    const size_t gt = body.find('>');
    if (gt == std::string::npos) throw std::runtime_error("malformed tool call");
    const std::string name(body.substr(FUNC_START.size(), gt - FUNC_START.size()));
    std::string_view rest = body;   // a view into the copy, alive to the end of the function
    rest = rest.substr(gt + 1);
    const Props props = properties_of(schema);
    ToolCall call;
    call.id = id;
    call.name = name;
    while (true) {
        const size_t at = rest.find(PARAM_START);
        if (at == std::string_view::npos) break;
        rest = rest.substr(at + PARAM_START.size());
        const size_t pgt = rest.find('>');
        if (pgt == std::string_view::npos) break;
        const std::string pname(rest.substr(0, pgt));
        rest = rest.substr(pgt + 1);
        const JsonValue* prop = props_find(props, pname);
        const bool keep_reopen = may_reopen(prop, rest);
        // the body stops before its </tool_call>: put it back, so a quoted whole close inside a value is told
        // from the real one the same way as in the output; non-string schema types cannot contain a reopened
        // tag, so a repeated <parameter=X> ends the first one instead of merging them into a string (#523)
        std::string padded(rest);
        padded += "\n";
        padded += CALL_END;
        const std::string stripped_pname(strip_py(pname));
        long end = param_end(padded, true, keep_reopen ? &stripped_pname : nullptr);
        if (end >= 0 && (size_t) end >= rest.size()) end = -1;
        std::string_view value = end >= 0 ? rest.substr(0, (size_t) end) : rest;
        rest = end >= 0 ? rest.substr((size_t) end + PARAM_END.size()) : std::string_view();
        if (value.starts_with("\n")) value.remove_prefix(1);
        if (value.ends_with("\n")) value.remove_suffix(1);
        call.arguments[pname] = decode_param(value, prop);
    }
    return call;
}

// ------------------------------------------------------------------------------------------------ tool choice
/// python's truth value of a JSON value: None and False, every zero, "" and the empty containers are false.
inline bool py_truth(const Json& v) {
    if (v.is_null()) return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number_unsigned()) return v.get<unsigned long long>() != 0;
    if (v.is_number_integer()) return v.get<long long>() != 0;
    if (v.is_number_float()) return v.get<double>() != 0.0;
    if (v.is_string()) return !v.get_ref<const std::string&>().empty();
    if (v.is_array() || v.is_object()) return !v.empty();
    return true;
}

/// A client's `tool_choice` in any API's shape -> ("auto" | "none" | "required" | "named", name). Throws on a
/// value it does not know.
inline std::pair<std::string, std::string> tool_choice_of(const Json& tool_choice) {
    if (tool_choice.is_null()) return {"auto", ""};
    if (tool_choice.is_string()) {
        const std::string s = tool_choice.get<std::string>();
        if (s == "auto" || s == "none" || s == "required") return {s, ""};
    } else if (tool_choice.is_object()) {
        const Json* kind = tool_choice.contains("type") ? &tool_choice["type"] : nullptr;
        const std::string k = kind && kind->is_string() ? kind->get<std::string>() : "";
        if (k == "auto" || k == "none") return {k, ""};
        if (k == "any" || k == "required") return {"required", ""};
        if (k == "function" || k == "tool" || k == "custom") {
            // python: name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name") - the
            // wrapper's name counts when it is truthy, whatever its type; only a non-empty string names a tool
            static const Json none = nullptr;
            const Json* fn = tool_choice.contains("function") ? &tool_choice["function"] : nullptr;
            const Json& fn_name = fn && fn->is_object() && fn->contains("name") ? (*fn)["name"] : none;
            const Json& name = py_truth(fn_name) ? fn_name
                               : tool_choice.contains("name") ? tool_choice["name"] : none;
            if (name.is_string() && !name.get_ref<const std::string&>().empty()) {
                const Json& space = tool_choice.contains("namespace") ? tool_choice["namespace"] : none;
                const std::string& n = name.get_ref<const std::string&>();
                return {"named", space.is_string() && !space.get_ref<const std::string&>().empty()
                                   ? space.get_ref<const std::string&>() + "." + n : n};
            }
            throw std::runtime_error("tool_choice: a named choice needs the tool's name");
        }
    }
    std::string dumped;
    dump_json(tool_choice, true, false, dumped);
    if (dumped.size() > 120) dumped.resize(120);   // python cuts its str; the dump is ASCII
    throw std::runtime_error("tool_choice: unsupported value " + dumped +
                             "; use auto, none, required (Anthropic: any) or a named tool");
}

/// repr() of a python str: '...' unless it holds a single quote and no double one; the quote and the backslash
/// escaped, the line, tab and carriage returns as python writes them, the other C0 controls as \xNN. The bytes
/// past ASCII pass as they are (python keeps every printable codepoint).
inline std::string py_repr_str(const std::string& s) {
    const bool single = s.find('\'') != std::string::npos, dbl = s.find('"') != std::string::npos;
    const char q = single && !dbl ? '"' : '\'';
    std::string out(1, q);
    for (const char ch : s) {
        const unsigned char c = (unsigned char) ch;
        if (c == (unsigned char) q || c == '\\') { out += '\\'; out += ch; }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c == 0x7F) {
            char b[8];
            std::snprintf(b, sizeof b, "\\x%02x", c);
            out += b;
        } else out += ch;
    }
    out += q;
    return out;
}

/// The text that opens a call to the tool it is given ("" = any tool) the way a dialect's replies spell a call.
using ForcedOpening = std::function<std::string(const std::string&)>;

/// The template family's own opening: `<tool_call>`, then the function's line.
inline std::string default_forced_opening(const std::string& name) {
    return std::string(CALL_START) + (name.empty() ? "\n" : "\n<function=" + name + ">\n");
}

/// `tool_choice` -> (whether the tools are offered, the text that opens the call the reply must make; "" = none).
/// "none" offers no tools; "required" / Anthropic "any": any tool (the only one is named); a named tool: that one.
/// A forced choice with no tools, or naming a tool the request lacks, is an error. `names`: the tools' names as
/// the oracle's list spells them ("" where a tool has none); `opening`: the dialect's (absent: the family's own).
inline std::pair<bool, std::string> forced_call_of(const Json& tool_choice, const std::vector<std::string>& names,
                                                   const ForcedOpening* opening) {
    const auto [kind, name] = tool_choice_of(tool_choice);
    if (kind == "none") return {false, ""};
    if (kind == "auto") return {true, ""};
    std::string chosen = name;
    if (kind == "required") {
        if (names.empty()) throw std::runtime_error("tool_choice: required needs at least one tool in the request");
        if (names.size() == 1) chosen = names[0];
    } else if (std::find(names.begin(), names.end(), chosen) == names.end()) {
        throw std::runtime_error("tool_choice: the request has no tool named " + py_repr_str(chosen));
    }
    if (opening != nullptr) return {true, (*opening)(chosen)};
    return {true, default_forced_opening(chosen)};
}

/// `forced_call_of` over the oracle's flat tool list: the list is offered as it is (nullptr: none was given), its
/// tools' `name` keys are the names ("" where a tool has no string one).
inline std::pair<const Json*, std::string> forced_call(const Json& tool_choice, const Json* tools,
                                                       const ForcedOpening* opening = nullptr) {
    std::vector<std::string> names;
    if (tools && tools->is_array())
        for (const auto& t : *tools)
            names.push_back(t.is_object() && t.contains("name") && t["name"].is_string() ? t["name"].get<std::string>()
                                                                                         : "");
    const auto [offered, text] = forced_call_of(tool_choice, names, opening);
    return {offered ? tools : nullptr, text};
}

}  // namespace tcall
}  // namespace basalt::program::serve
