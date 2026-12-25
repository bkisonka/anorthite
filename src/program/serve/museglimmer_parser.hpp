// src/program/serve/museglimmer_parser.hpp - the Muse Glimmer dialect's reply parser, ported 1:1 from the
// python oracle's serve/models/museglimmer.py (F4): the reply's messages ` to=RECIPIENT<|message|>`, a body,
// then `<|eom|>` (more messages follow) or `<|eot|>` (the turn is over). Fed the Detokenizer's marks for the
// framing tokens (<|start|>, <|message|>, <|eom|>, <|eot|>); a tool message's body is
// `<atem:function_calls>` holding `<atem:invoke name="NAME">` with `<atem:parameter name="KEY">VALUE`
// elements - a string value written as it is, any other as JSON.
#pragma once

#include "output_parser.hpp"

namespace basalt::program::serve {
namespace tcall {

struct GlimmerParser {
    inline static const std::string START = "<|start|>";
    inline static const std::string MESSAGE = "<|message|>";
    inline static const std::string EOM = "<|eom|>";
    inline static const std::string EOT = "<|eot|>";
    inline static const std::string ROLE = "assistant";
    inline static const std::string CALLS = "<atem:function_calls>";
    inline static const std::string CALLS_END = "</atem:function_calls>";
    inline static const std::string INVOKE_END = "</atem:invoke>";
    inline static const std::string PARAM_END = "</atem:parameter>";
    inline static const std::string INVOKE_START = "<atem:invoke";
    inline static const std::string PARAM_START = "<atem:parameter";
    inline static const std::string CONSTRAIN = " constrain=";
    inline static const size_t BARE_MAX = 512;

    std::string m_start, m_message, m_eom, m_eot;   // the framing tokens' marks

    std::string state = "header";   // header | reasoning | content | call
    std::string buf;
    bool stream_tools = true;
    std::vector<std::pair<std::string, JsonValue>> tools;   // name -> tool schema
    std::string recipient;
    bool json_answer = false;
    bool prev_word = false;
    std::string header_prefix;   // the initial prompt already ends in <|start|>assistant
    // the call state
    std::string sub = "between";
    std::shared_ptr<ToolCall> call;
    Json args = Json::object();
    bool first = true;
    std::string key;
    const JsonValue* schema = nullptr;
    Props call_props;   // the schemas of the call in flight (the pointer must outlive the branch that made it)
    bool text_value = false;
    std::string raw_text;
    bool block_called = false;
    bool after_calls = false;
    bool started = false;
    long call_counter = 0;

    GlimmerParser(bool thinking = true, const Json* tools_in = nullptr, bool streaming = true) {
        (void) thinking;   // the model names its recipient itself; the parser starts in "header"
        stream_tools = streaming;
        if (tools_in && tools_in->is_array())
            for (const auto& t : *tools_in) {
                if (!t.is_object() || !t.contains("name") || !t["name"].is_string()) continue;
                JsonValue jv;
                json_to_jv(t, jv);
                tools.emplace_back(t["name"].get<std::string>(), std::move(jv));
            }
        // the marks of the framing tokens, OWN_TOKENS order: BOS, END_TEXT, START, MESSAGE, EOM, EOT, ...
        m_start = utf8_encode(0xF2600 + 2);
        m_message = utf8_encode(0xF2600 + 3);
        m_eom = utf8_encode(0xF2600 + 4);
        m_eot = utf8_encode(0xF2600 + 5);
        reset_call();
    }

    /// Finish a truncated header before a forced call's recipient goes in (the oracle's message_prefix): the header
    /// the prompt left open, the rest of the role the model began, or the close of a recipient it started and a new one.
    std::string message_prefix() const {
        if (buf.empty()) return header_prefix;
        if (ROLE.compare(0, buf.size(), buf) == 0) return ROLE.substr(buf.size());
        return MESSAGE + EOM + START + ROLE;
    }

    std::vector<std::string> mark_tag_strings() const {
        return {PARAM_START, INVOKE_END, CALLS_END, m_eom, m_eot, m_start};
    }

    void reset_call() {
        sub = "between";
        call = nullptr;
        args = Json::object();
        first = true;
        key.clear();
        schema = nullptr;
        text_value = false;
        raw_text.clear();
        block_called = false;
        after_calls = false;
        started = false;
    }

    const JsonValue* tool_of(const std::string& name) const {
        for (const auto& [n, t] : tools)
            if (n == name) return &t;
        return nullptr;
    }

    /// The fixture names each call call_N in first-seen order, so the id is assigned when the call first
    /// appears in an event (the oracle's ToolCall is born with its id; only its first appearance is compared).
    void ensure_id(const std::shared_ptr<ToolCall>& c) {
        if (c != nullptr && c->id.empty()) c->id = "call_" + std::to_string(++call_counter);
    }

    void args_piece(std::vector<Event>& out, std::string_view piece) {
        if (!piece.empty() && stream_tools && call != nullptr) {
            ensure_id(call);
            Event e;
            e.kind = "tool_args";
            e.text = std::string(piece);
            e.call = call;
            out.push_back(std::move(e));
        }
    }

    void emit_call_end(std::vector<Event>& out) {
        if (call == nullptr) return;
        if (!started) {
            ensure_id(call);
            Event e;
            e.kind = "tool_start";
            e.call = call;
            out.push_back(std::move(e));
            args_piece(out, "{");
        }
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
        sub = "between";
        raw_text.clear();
        started = false;
    }

    void close_cut(std::vector<Event>& out, std::string_view tail) {
        if (call == nullptr) return;
        if (!started) {
            call = nullptr;
            sub = "between";
            raw_text.clear();
            return;
        }
        if (sub == "value") {
            raw_text += std::string(tail);
            if (text_value) args_piece(out, escape_str(tail, false) + "\"");
            else {
                args[key] = decode_param(raw_text, schema);
                args_piece(out, dump_json_str(args[key], false, true));
            }
        }
        args_piece(out, "}");
        call = nullptr;
        sub = "between";
        raw_text.clear();
    }

    bool end_message(std::vector<Event>& out) {
        long i = -1;
        size_t n = 0;
        end_marker(i, n);
        if (i < 0) return false;
        if (call != nullptr) close_cut(out, "");
        else if (!block_called && !buf.substr(0, (size_t) i).empty()) {
            Event e;
            e.kind = "content";
            e.text = buf.substr(0, (size_t) i);
            out.push_back(std::move(e));
        }
        buf = buf.substr((size_t) i + n);
        state = "header";
        reset_call();
        header_prefix = START + ROLE;
        return true;
    }

    /// Whether the codepoint ending at s[k] is a word char (re's \b before a word char at k).
    static bool word_before(std::string_view s, size_t k) {
        if (k == 0) return false;
        size_t st = k - 1;
        while (st > 0 && ((unsigned char) s[st] & 0xC0) == 0x80) --st;
        size_t j = st;
        return is_word_py(utf8_next(s, j));
    }

    /// Whether the ASCII byte c is in the lookbehind class [A-Za-z0-9_] (the bare header's, ASCII only).
    static bool word_byte_ascii(char c) {
        const unsigned char u = (unsigned char) c;
        return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9') || u == '_';
    }

    /// The codepoint at s[at].
    static uint32_t cp_at(std::string_view s, size_t at) {
        size_t j = at;
        return utf8_next(s, j);
    }

    /// The codepoint ending at s[k], and where it starts (its lead byte; 0 when k == 0).
    static uint32_t cp_before(std::string_view s, size_t k, size_t& lead) {
        lead = k == 0 ? 0 : k - 1;
        while (lead > 0 && ((unsigned char) s[lead] & 0xC0) == 0x80) --lead;
        size_t j = lead;
        return k == 0 ? 0 : utf8_next(s, j);
    }

    /// `^<atem:invoke\b[^>]*?\bname="([^"]+)">` at s[0]: 1 with the name and the match end in `head_end`,
    /// -1 while arriving, 0 on a definitive no-match.
    static int atem_invoke_head(std::string_view s, std::string& name, size_t& head_end) {
        if (!s.starts_with(INVOKE_START)) return INVOKE_START.starts_with(s) ? -1 : 0;
        const size_t lit = INVOKE_START.size();
        if (s.size() == lit) return -1;              // \b holds at the end of s: the head may still arrive
        {
            size_t j = lit;
            if (is_word_py(utf8_next(s, j))) return 0;   // \b fails between word chars: definitive
        }
        // the lazy [^>]*?: candidate positions k, the chars s[lit..k-1] all not '>' - the first '>' ends the tag
        size_t k = lit;
        while (true) {
            if (k >= s.size()) return -1;
            if (k + 6 <= s.size() && s.compare(k, 6, "name=\"") == 0 && !word_before(s, k)) {
                const size_t q0 = k + 6;
                const size_t qend = s.find('"', q0);
                if (qend == std::string_view::npos) return -1;   // the name may still arrive
                if (qend > q0) {                                 // ([^"]+) needs one char
                    if (qend + 1 >= s.size()) return -1;         // the '>' may still arrive
                    if (s[qend + 1] == '>') {                    // the head closes: '>' right after the name
                        name = std::string(s.substr(q0, qend - q0));
                        head_end = qend + 2;
                        return 1;
                    }
                }
            }
            if (s[k] == '>') return 0;   // [^>]*? cannot pass it: no name= in the tag
            ++k;
        }
    }

    /// `^<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>` at s[0]: the same return contract.
    static int atem_param_head(std::string_view s, std::string& name, size_t& head_end) {
        const std::string_view LIT = "<atem:parameter";
        if (!s.starts_with(LIT)) return LIT.starts_with(s) ? -1 : 0;
        const size_t lit = LIT.size();
        if (s.size() == lit) return -1;
        {
            size_t j = lit;
            if (is_word_py(utf8_next(s, j))) return 0;
        }
        size_t k = lit;
        while (true) {
            if (k >= s.size()) return -1;
            if (k + 6 <= s.size() && s.compare(k, 6, "name=\"") == 0 && !word_before(s, k)) {
                const size_t q0 = k + 6;
                const size_t qend = s.find('"', q0);
                if (qend == std::string_view::npos) return -1;
                if (qend > q0) {
                    // [^>]*?> after the name: the first '>' at or after the closing quote completes
                    const size_t gt = s.find('>', qend + 1);
                    if (gt == std::string_view::npos) return -1;
                    name = std::string(s.substr(q0, qend - q0));
                    head_end = gt + 1;
                    return 1;
                }
            }
            if (s[k] == '>') return 0;
            ++k;
        }
    }

    /// A name as the template's esc_attr wrote it, back to its text (the oracle's _unattr).
    static std::string unattr(std::string s) {
        const std::pair<const char*, const char*> table[] = {{"&quot;", "\""}, {"&#39;", "'"}, {"&lt;", "<"},
                                                             {"&gt;", ">"},   {"&amp;", "&"}};
        for (const auto& [from, to] : table)
            for (size_t at; (at = s.find(from)) != std::string::npos;) s.replace(at, std::strlen(from), to);
        return s;
    }

    /// Whether a partial tag may still complete (the oracle's _partial_tag).
    static bool partial_tag(std::string_view s, std::string_view tag) {
        return tag.starts_with(s) || (s.starts_with(tag) && s.find('>') == std::string_view::npos);
    }

    static bool is_word_byte(char c) {
        return (unsigned char) c < 0x80 && (std::isalnum((unsigned char) c) || c == '_');
    }

    /// Start index of the earliest bare header at/after `after` whose `to=...<|message|>` core is at most
    /// BARE_MAX characters, or -1 (the oracle's _find_bare_header).
    long find_bare_header(const std::string& b, size_t after) const {
        size_t at = after;
        size_t min_start = after;   // a rejected match moves the earliest allowed start past itself
        while ((at = b.find("to=", at)) != std::string::npos) {
            // the optional single whitespace before "to="; the lookbehind (?<![A-Za-z0-9_]) applies after it,
            // so a whitespace before "to=" satisfies it by itself; a match may not start before `min_start`
            size_t start = at;
            if (at > 0) {
                size_t lead = at;
                const uint32_t pc = cp_before(b, at, lead);
                if (isspace_py(pc)) {
                    if (lead >= min_start) start = lead;   // the \s? variant: the whitespace satisfies the lookbehind
                    // before min_start the at-start variant takes over; the lookbehind passes either way
                } else if (word_byte_ascii(b[at - 1])) {
                    ++at;
                    continue;
                }
            }
            // RECIPIENT: [A-Za-z_][A-Za-z0-9_\-]*(\.[A-Za-z0-9_\-]+)*
            size_t p = at + 3;
            if (p >= b.size() || !(std::isalpha((unsigned char) b[p]) || b[p] == '_')) {
                ++at;
                continue;
            }
            ++p;
            while (p < b.size() && (std::isalnum((unsigned char) b[p]) || b[p] == '_' || b[p] == '-')) ++p;
            while (p < b.size() && b[p] == '.') {
                size_t q = p + 1;
                if (q < b.size() && (std::isalnum((unsigned char) b[q]) || b[q] == '_' || b[q] == '-')) {
                    ++q;
                    while (q < b.size() && (std::isalnum((unsigned char) b[q]) || b[q] == '_' || b[q] == '-'))
                        ++q;
                    p = q;
                } else {
                    break;
                }
            }
            // the optional ` constrain=` + IDENT, then the mark; without a constraining the mark ends the header
            size_t end_pos = std::string::npos;
            if (b.compare(p, CONSTRAIN.size(), CONSTRAIN) == 0) {
                size_t q = p + CONSTRAIN.size();
                if (q < b.size() && (std::isalnum((unsigned char) b[q]) || b[q] == '_' || b[q] == '-')) {
                    ++q;
                    while (q < b.size() && (std::isalnum((unsigned char) b[q]) || b[q] == '_' || b[q] == '-'))
                        ++q;
                    if (b.compare(q, m_message.size(), m_message) == 0) end_pos = q + m_message.size();
                }
            }
            if (end_pos == std::string::npos && b.compare(p, m_message.size(), m_message) == 0)
                end_pos = p + m_message.size();
            if (end_pos == std::string::npos) {
                ++at;
                continue;
            }
            // the spelled-out marker counts even though the detokenizer sends it as one character
            const size_t core = utf8_count(std::string_view(b).substr(start, end_pos - start)) + MESSAGE.size() -
                                1 - (isspace_py(cp_at(b, start)) ? 1 : 0);
            if (core <= BARE_MAX) return (long) start;
            min_start = start + 1;
            at = start + 1 > at ? start + 1 : at;
        }
        return -1;
    }

    /// Where the current message ends: (index, marker length), or (-1, 0) while it goes on.
    void end_marker(long& out_i, size_t& out_n) {
        std::vector<std::pair<long, size_t>> ends;
        for (const std::string* m : {&m_eom, &m_eot, &m_start}) {
            const size_t at = buf.find(*m);
            if (at != std::string::npos) ends.emplace_back((long) at, m->size());
        }
        size_t after;
        if (state == "call") {
            // A bare header follows the block's end; once that end is consumed (after_calls), the next
            // CALLS_END in buf belongs to a later block, so the search must start at 0.
            const size_t ce = buf.find(CALLS_END);
            after = after_calls ? 0 : (ce == std::string::npos ? std::string::npos : ce);
        } else {
            after = prev_word && !buf.empty() && !isspace_py(cp_at(buf, 0)) ? 1 : 0;
        }
        if (after != std::string::npos) {
            const long h = find_bare_header(buf, after);
            if (h >= 0) ends.emplace_back(h, (size_t) -1);   // a bare header: the message ends here
        }
        if (ends.empty()) {
            out_i = -1;
            out_n = 0;
            return;
        }
        long best_i = ends[0].first;
        size_t best_n = ends[0].second;
        for (const auto& [i, n] : ends)
            if (i < best_i) {
                best_i = i;
                best_n = n;
            }
        out_i = best_i;
        out_n = best_n == (size_t) -1 || buf.compare((size_t) best_i, m_start.size(), m_start) == 0 ? 0 : best_n;
    }

    bool text_state(std::vector<Event>& out) {
        long i = -1;
        size_t n = 0;
        end_marker(i, n);
        const std::string kind = state;
        if (i >= 0) {
            if (i) {
                Event e;
                e.kind = kind;
                e.text = replace_message(buf.substr(0, (size_t) i));
                out.push_back(std::move(e));
            }
            buf = buf.substr((size_t) i + n);
            state = "header";
            prev_word = false;
            header_prefix = START + ROLE;
            return true;
        }
        const size_t keep = bare_tail(prev_word);
        if (buf.size() > keep) {
            const std::string chunk = buf.substr(0, buf.size() - keep);
            Event e;
            e.kind = kind;
            e.text = replace_message(chunk);
            out.push_back(std::move(e));
            prev_word = !chunk.empty() && is_word_byte(chunk.back());
            buf = buf.substr(buf.size() - keep);
        }
        return false;
    }

    std::string replace_message(const std::string& text) const {
        std::string out = text;
        for (size_t at; (at = out.find(m_message)) != std::string::npos;)
            out.replace(at, m_message.size(), MESSAGE);
        return out;
    }

    /// How many characters at the end of buf may still grow into a bare header (the oracle's _bare_tail):
    /// _BARE_START (`\s\Z|\s?(?<![A-Za-z0-9_])t`) matched over buf's last BARE_MAX characters, non-overlapping,
    /// the first match whose tail may still grow into a whole header wins.
    size_t bare_tail(bool prev) const {
        const std::string_view b = buf;
        const size_t from = b.size() > BARE_MAX ? b.size() - BARE_MAX : 0;
        const size_t last_lead = [&] {   // the byte index of the last character's lead
            size_t i = b.size();
            if (i == 0) return i;
            for (--i; i > 0 && (b[i] & 0xC0) == 0x80; --i) {
            }
            return i;
        }();
        size_t p = from;
        while (p < b.size()) {
            // _BARE_START at p: `\s\Z`, then `\s?(?<![A-Za-z0-9_])t`
            size_t advance = 1;
            bool matched = false;
            if (p == last_lead && isspace_py(cp_at(b, p))) {
                matched = true;                                   // \s\Z: the last character is whitespace
            } else if (b[p] == 't' && !word_byte_ascii(p > 0 ? b[p - 1] : '\0')) {
                matched = true;                                   // (?<!word)t, the \s? empty
            } else if (p < last_lead && isspace_py(cp_at(b, p)) && b[p + 1] == 't') {
                matched = true;                                   // \s?t
                size_t j = p;
                utf8_next(b, j);
                advance = j - p + 1;                              // the whitespace character's bytes, then the t
            }
            if (matched) {
                const std::string_view rest = b.substr(p);
                if (p == 0 && prev && !isspace_py(cp_at(rest, 0))) {
                    p += advance;
                    continue;
                }
                bool all_ws = !rest.empty();
                for (size_t x = 0; x < rest.size() && all_ws;) {
                    size_t y = x;
                    if (!isspace_py(utf8_next(rest, y))) all_ws = false;
                    x = y;
                }
                if (all_ws || std::string_view("to=").starts_with(lstrip_py(rest))) return rest.size();
                // _BARE_RECIP: \s?to=RECIPIENT
                size_t r = 0;
                if (isspace_py(cp_at(rest, 0))) {
                    size_t j = 0;
                    utf8_next(rest, j);
                    r = j;
                }
                if (rest.compare(r, 3, "to=") != 0) {
                    p += advance;
                    continue;
                }
                r += 3;
                if (r >= rest.size() || !(std::isalpha((unsigned char) rest[r]) || rest[r] == '_')) {
                    p += advance;
                    continue;
                }
                ++r;
                while (r < rest.size() && (std::isalnum((unsigned char) rest[r]) || rest[r] == '_' ||
                                           rest[r] == '-'))
                    ++r;
                while (r < rest.size() && rest[r] == '.') {
                    size_t q = r + 1;
                    if (q < rest.size() && (std::isalnum((unsigned char) rest[q]) || rest[q] == '_' ||
                                            rest[q] == '-')) {
                        ++q;
                        while (q < rest.size() && (std::isalnum((unsigned char) rest[q]) ||
                                                   rest[q] == '_' || rest[q] == '-'))
                            ++q;
                        r = q;
                    } else {
                        break;
                    }
                }
                const size_t core = utf8_count(rest) - (isspace_py(cp_at(rest, 0)) ? 1 : 0);
                const std::string_view tail = rest.substr(r);
                size_t need = 0;
                if (tail == ".") need = 1 + MESSAGE.size();
                else if (tail.empty()) need = MESSAGE.size();
                else if (CONSTRAIN.starts_with(tail)) need = CONSTRAIN.size() - tail.size() + 1 + MESSAGE.size();
                else if (tail.starts_with(CONSTRAIN)) {
                    size_t q = CONSTRAIN.size();
                    if (q >= tail.size() ||
                        !(std::isalnum((unsigned char) tail[q]) || tail[q] == '_' || tail[q] == '-')) {
                        p += advance;
                        continue;
                    }
                    ++q;
                    while (q < tail.size() && (std::isalnum((unsigned char) tail[q]) || tail[q] == '_' ||
                                               tail[q] == '-'))
                        ++q;
                    if (q != tail.size()) {
                        p += advance;
                        continue;
                    }
                    need = MESSAGE.size();
                } else {
                    p += advance;
                    continue;
                }
                if (core + need <= BARE_MAX) return rest.size();
            }
            p += advance;
        }
        return 0;
    }

    bool header_state(std::vector<Event>& out) {
        const std::string& b = buf;
        if (b.starts_with(m_start)) {
            header_prefix = ROLE;
            buf = b.substr(m_start.size());
            return true;
        }
        const size_t at = b.find(m_message);
        if (at == std::string::npos) {
            // a header that cannot be one (an end, or too long): the text is the answer's
            long stray = -1;
            for (const std::string* m : {&m_eom, &m_eot}) {
                const size_t p = b.find(*m);
                if (p != std::string::npos && (stray < 0 || (long) p < stray)) stray = (long) p;
            }
            if (stray >= 0 || utf8_count(b) > 512) {
                state = "content";
                recipient = "user";
                return true;
            }
            return false;
        }
        std::string head(strip_py(b.substr(0, at)));
        if (head.starts_with(ROLE)) head = strip_py(head.substr(ROLE.size()));
        std::string rcpt = head;
        if (head.starts_with("to=")) {
            const size_t c = head.find(CONSTRAIN);
            rcpt = strip_py(c == std::string::npos ? head.substr(3) : head.substr(3, c - 3));
        }
        buf = b.substr(at + m_message.size());
        recipient = rcpt;
        prev_word = false;
        if (rcpt == "self" || (rcpt == "commentary" && json_answer)) state = "reasoning";
        else if (rcpt == "user" || rcpt == "commentary" || rcpt.empty() || tools.empty()) state = "content";
        else {
            state = "call";
            reset_call();
        }
        return true;
    }

    /// The calls of a tool message's body: [(name, arguments)], or false when it holds no whole invoke
    /// (the oracle's parse_calls).
    bool parse_calls_of(const std::string& body, std::vector<std::pair<std::string, Json>>& out_calls) {
        out_calls.clear();
        size_t search = 0;
        while (true) {
            // _INVOKE.finditer: the scan walks the whole body, one position at a time
            std::string name;
            size_t head_end = 0;
            int mh = 0;
            while (search <= body.size()) {
                mh = atem_invoke_head(std::string_view(body).substr(search), name, head_end);
                if (mh == 1) break;
                ++search;   // no match at this position: the scan moves on
            }
            if (mh != 1) break;
            const size_t m_end = search + head_end;
            const size_t end = body.find(INVOKE_END, m_end);
            if (end == std::string::npos) break;
            const std::string tool_name = unattr(name);
            const JsonValue* tool = tool_of(tool_name);
            Props props = properties_of(tool);
            Json call_args = Json::object();
            // _PARAM.finditer over body[m_end:end]
            const size_t slen = end - m_end;
            size_t q = 0;
            while (q <= slen) {
                std::string pkey;
                size_t ph_end = 0;
                const int ph = atem_param_head(std::string_view(body).substr(m_end + q, slen - q), pkey, ph_end);
                if (ph != 1) {
                    ++q;   // no element at this position: the scan moves on
                    continue;
                }
                const size_t val_at = q + ph_end;   // slice coords, just past the head
                const size_t pe = body.find(PARAM_END, m_end + val_at);
                if (pe == std::string::npos || pe + PARAM_END.size() > end) {
                    ++q;   // this element cannot close inside the invoke: the scan moves on
                    continue;
                }
                call_args[unattr(pkey)] = decode_param(body.substr(m_end + val_at, pe - m_end - val_at),
                                                       props_find(props, pkey));
                q = val_at + (pe - (m_end + val_at)) + PARAM_END.size();
            }
            out_calls.emplace_back(tool_name, std::move(call_args));
            search = m_end;   // finditer continues from the head's end
        }
        return !out_calls.empty();
    }

    void emit_calls(std::vector<Event>& out, const std::string& body) {
        std::vector<std::pair<std::string, Json>> found;
        if (!parse_calls_of(body, found)) {   // a message to a tool with no call in it: text
            if (!body.empty()) {
                Event e;
                e.kind = "content";
                e.text = body;
                out.push_back(std::move(e));
            }
            return;
        }
        for (auto& [name, call_args] : found) {
            auto c = std::make_shared<ToolCall>();
            c->name = name;
            c->arguments = call_args;
            if (stream_tools) {
                ensure_id(c);
                Event e;
                e.kind = "tool_start";
                e.call = c;
                out.push_back(std::move(e));
                Event a;
                a.kind = "tool_args";
                a.text = dump_json_str(call_args, false, true);
                a.call = c;
                out.push_back(std::move(a));
            }
            ensure_id(c);
            Event e;
            e.kind = "tool_call";
            e.call = std::move(c);
            out.push_back(std::move(e));
        }
    }

    bool call_state(std::vector<Event>& out) {
        if (!stream_tools) {
            long i = -1;
            size_t n = 0;
            end_marker(i, n);
            if (i < 0) return false;
            emit_calls(out, replace_message(buf.substr(0, (size_t) i)));
            buf = buf.substr((size_t) i + n);
            state = "header";
            reset_call();
            header_prefix = START + ROLE;
            return true;
        }
        if (sub == "value") {
            const size_t end = buf.find(PARAM_END);
            if (end == std::string::npos) {
                const size_t keep = hold_back(buf, {PARAM_END});
                const std::string text = buf.substr(0, buf.size() - keep);
                buf = buf.substr(buf.size() - keep);
                raw_text += text;
                if (text_value) args_piece(out, escape_str(text, false));
                return false;
            }
            const std::string chunk = buf.substr(0, end);
            raw_text += chunk;
            args[key] = decode_param(raw_text, schema);
            if (text_value) args_piece(out, escape_str(chunk, false) + "\"");
            else args_piece(out, dump_json_str(args[key], false, true));
            buf = buf.substr(end + PARAM_END.size());
            sub = "invoke";
            raw_text.clear();
            return true;
        }
        if (after_calls) {
            return end_message(out);
        }
        const std::string s(lstrip_py(buf));
        if (sub == "between") {
            if (s.starts_with(CALLS_END) && block_called) {
                buf = s.substr(CALLS_END.size());
                after_calls = true;
                return true;
            }
            std::string rest = s;
            std::string name;
            size_t head_end = 0;
            int m = atem_invoke_head(rest, name, head_end);
            if (m != 1 && rest.starts_with(CALLS)) {
                rest = std::string(lstrip_py(rest.substr(CALLS.size())));
                m = atem_invoke_head(rest, name, head_end);
            }
            if (m == 1) {
                call = std::make_shared<ToolCall>();
                call->name = unattr(name);
                args = Json::object();
                first = true;
                sub = "invoke";
                block_called = true;
                buf = rest.substr(head_end);
                return true;
            }
            return end_message(out);
        }
        if (s.starts_with(INVOKE_END)) {
            buf = s.substr(INVOKE_END.size());
            emit_call_end(out);
            return true;
        }
        if (s.starts_with(CALLS_END)) {
            close_cut(out, "");
            buf = s.substr(CALLS_END.size());
            after_calls = true;
            return true;
        }
        std::string pname;
        size_t ph_end = 0;
        const int mh = atem_param_head(s, pname, ph_end);
        if (mh == 1 && call != nullptr) {
            key = unattr(pname);
            call_props = properties_of(tool_of(call->name));
            schema = props_find(call_props, key);
            const auto [text_kind, null_kind] = text_kinds(schema);
            text_value = text_kind && !null_kind;
            raw_text.clear();
            if (!started) {
                ensure_id(call);
                Event e;
                e.kind = "tool_start";
                e.call = call;
                out.push_back(std::move(e));
                args_piece(out, "{");
                started = true;
            }
            args_piece(out, (first ? "" : ",") + dump_json_str(Json(key), false, true) + ":");
            first = false;
            if (text_value) args_piece(out, "\"");
            buf = s.substr(ph_end);
            sub = "value";
            return true;
        }
        if (s.empty() || INVOKE_END.starts_with(s) || CALLS_END.starts_with(s) ||
            partial_tag(s, PARAM_START)) {
            return end_message(out);
        }
        if (call != nullptr && !first) {
            const std::string* mark_tags[] = {&PARAM_START, &INVOKE_END, &CALLS_END, &m_eom, &m_eot, &m_start};
            std::vector<std::pair<const std::string*, size_t>> marks;
            for (const std::string* tag : mark_tags) {
                const size_t at = buf.find(*tag);
                if (at != std::string::npos) marks.emplace_back(tag, at);
            }
            if (!marks.empty()) {
                const std::string* best_tag = marks[0].first;
                size_t best_at = marks[0].second;
                for (const auto& [tag, at] : marks)
                    if (at < best_at) {
                        best_tag = tag;
                        best_at = at;
                    }
                if (best_tag == &m_eom || best_tag == &m_eot || best_tag == &m_start) {
                    if (end_message(out)) return true;
                } else if (best_at > 0) {
                    buf = buf.substr(best_at);
                    return true;
                }
            }
            const size_t keep = hold_back(buf, mark_tag_strings());
            const std::string old = buf;
            buf = keep ? buf.substr(buf.size() - keep) : "";
            return buf != old;
        }
        close_cut(out, "");
        std::string name;
        size_t head_end2 = 0;
        const int mh2 = atem_invoke_head(s, name, head_end2);
        if (mh2 == 1 || partial_tag(s, INVOKE_START)) {
            buf = s;
            sub = "between";
        } else {
            buf.clear();
            sub = "between";
        }
        return true;
    }

    std::vector<Event> feed(std::string_view delta) {
        buf += std::string(delta);
        std::vector<Event> out;
        while (true) {
            bool more = false;
            if (state == "header") more = header_state(out);
            else if (state == "call") more = call_state(out);
            else more = text_state(out);
            if (!more) return out;
        }
    }

    /// End of generation: the message in flight ends here. A tool message whose invoke is whole is still a
    /// call; one cut before that is dropped, not sent as text.
    std::vector<Event> finish() {
        std::vector<Event> out;
        if (state == "call") {
            if (!stream_tools) {
                const std::string body = replace_message(buf);
                std::vector<std::pair<std::string, Json>> found;
                if (parse_calls_of(body, found)) emit_calls(out, body);
            } else if (call != nullptr) {
                close_cut(out, buf);
            }
        } else if (state == "reasoning" || state == "content") {
            if (!buf.empty()) {
                Event e;
                e.kind = state;
                e.text = buf;
                out.push_back(std::move(e));
            }
        } else if (!strip_py(buf).empty() && buf.find(m_message) == std::string::npos) {
            std::string text = buf;
            if (text.starts_with(m_start)) text = text.substr(m_start.size());
            std::string stripped(strip_py(text));
            if (!stripped.empty() && !stripped.starts_with("to=") && !stripped.starts_with(ROLE)) {
                Event e;
                e.kind = "content";
                e.text = text;
                out.push_back(std::move(e));
            }
        }
        buf.clear();
        return out;
    }
};

}  // namespace tcall
}  // namespace basalt::program::serve
