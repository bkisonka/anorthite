// src/program/serve/qwen4_encoder.hpp - the Qwen4 chat protocol encoder, ported 1:1 from
// the python oracle's serve/models/qwen4_encoding.py (vendored there from Qwen's
// encoding_qwen4.py): a pack whose metadata says chat_protocol qwen4 has no Jinja
// template - the oracle renders its prompt with this encoder, and so does the engine.
// Input: the template messages and tools of chat_render.hpp's prepare_chat (the oracle
// feeds the encoder the same: openai_to_messages, then the dialect's tool shape), the
// template kwargs. Output: an ordered list of segments - scaffolding (allow_special: the
// protocol delimiters, recognized as control tokens) and data (everything the client or
// the model wrote: special-token text there stays text - the anti-injection of the
// protocol). Where the oracle serves pictures and videos (its vision pipeline expands the
// pad it writes for a media item), the engine's MSG path refuses them before this encoder:
// it serves text.
#pragma once

#include "chat_render.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace basalt::program::serve {

struct EncodeSegment {
    std::string text;
    bool allow_special = false;
};

// canonical control-token strings
inline constexpr const char* kQ4ImStart = "<|im_start|>";
inline constexpr const char* kQ4ImEnd = "<|im_end|>";
inline constexpr const char* kQ4ToolCallOpen = "<tool_call>";
inline constexpr const char* kQ4ToolCallClose = "</tool_call>";
inline constexpr const char* kQ4ThinkOpen = "<think>";
inline constexpr const char* kQ4ThinkClose = "</think>";

// python str(v) of an id: a string is itself, another value is its repr
inline std::string py_str(const nlohmann::ordered_json & v) { return v.is_string() ? v.get<std::string>() : py_repr(v); }

// the value of `key` as a string, else "" (python's x == "text" tests on any value)
inline std::string str_or_empty(const nlohmann::ordered_json & v) { return v.is_string() ? v.get<std::string>() : std::string(); }

class Qwen4ChatEncoder {
public:
    // the segment list for a whole conversation
    std::vector<EncodeSegment> encode(const nlohmann::ordered_json & messages, const nlohmann::ordered_json & tools,
                                      const bool add_generation_prompt, const nlohmann::ordered_json & kwargs) const {
        const nlohmann::ordered_json enable_thinking = kwargs.contains("enable_thinking") ? kwargs.at("enable_thinking") : nlohmann::ordered_json();
        const nlohmann::ordered_json reasoning_effort_arg = kwargs.contains("reasoning_effort") ? kwargs.at("reasoning_effort") : nlohmann::ordered_json();
        const nlohmann::ordered_json preserve_thinking = kwargs.contains("preserve_thinking") ? kwargs.at("preserve_thinking") : nlohmann::ordered_json();
        const std::string reasoning_effort = normalize_thinking_controls(enable_thinking, reasoning_effort_arg);
        nlohmann::ordered_json msgs = normalize_messages(messages, preserve_thinking);

        std::vector<EncodeSegment> segs;
        const nlohmann::ordered_json tools_norm = normalize_tools(tools);

        // reasoning effort instructions in system messages
        static const std::map<std::string, const char *> kInstructions = {
            {"xhigh", "Reasoning effort is set to xhigh."},
            {"high", "Reasoning effort is set to high."},
            {"low", "Reasoning effort is set to low."},
            {"off", "Reasoning effort is set to off."}};
        const auto ins = kInstructions.find(reasoning_effort);
        if (ins != kInstructions.end()) {
            nlohmann::ordered_json m = nlohmann::ordered_json::object();
            m["role"] = "system";
            m["content"] = ins->second;
            msgs.insert(msgs.begin(), std::move(m));
        }

        // decide where tools go, synthesising a leading system turn if needed
        bool tools_here = false;
        if (!tools_norm.empty()) {
            tools_here = true;
            if (msgs.empty() || msgs[0].value("role", std::string()) != "system") {
                nlohmann::ordered_json m = nlohmann::ordered_json::object();
                m["role"] = "system";
                m["content"] = "";
                msgs.insert(msgs.begin(), std::move(m));
            }
        }

        for (size_t i = 0; i < msgs.size(); ++i) {
            const std::string role = msgs[i].at("role").get<std::string>();
            if (role == "system") render_system(segs, msgs[i], tools_here && i == 0 ? tools_norm : nlohmann::ordered_json());
            else if (role == "user") render_user(segs, msgs[i]);
            else if (role == "assistant") render_assistant(segs, msgs[i]);
            else if (role == "tool") render_tool(segs, msgs[i]);
            else throw std::runtime_error("unsupported message role: " + py_repr(msgs[i].at("role")) +
                                         ", expected ('system', 'user', 'assistant', 'tool')");
        }

        if (add_generation_prompt) {
            sp(segs, std::string(kQ4ImStart) + "assistant\n");
            // Adaptive mode: the next token may be </think> (no reasoning) or ordinary
            // reasoning content. With thinking off (reasoning_effort == "off"), pre-fill
            // the empty think block. There is deliberately no padding newline.
            sp(segs, kQ4ThinkOpen);
            if (reasoning_effort == "off") sp(segs, kQ4ThinkClose);
        }
        return segs;
    }

private:
    // (enable_thinking, reasoning_effort) -> the effective reasoning effort
    static std::string normalize_thinking_controls(const nlohmann::ordered_json & enable_thinking,
                                                   const nlohmann::ordered_json & reasoning_effort) {
        if (!enable_thinking.is_null() && !enable_thinking.is_boolean())
            throw std::runtime_error("unsupported enable_thinking value: " + py_repr(enable_thinking) +
                                     ", expected True, False, or None");
        static const std::map<std::string, const char *> kSupported = {
            {"xhigh", "xhigh"}, {"high", "high"}, {"low", "low"}, {"off", "off"}};
        if (!reasoning_effort.is_null() && (!reasoning_effort.is_string() || !kSupported.count(reasoning_effort.get<std::string>())))
            throw std::runtime_error("unsupported reasoning_effort value: " + py_repr(reasoning_effort) +
                                     ", expected one of ('xhigh', 'high', 'low', 'off')");
        const std::string eff = reasoning_effort.is_null() ? std::string() : reasoning_effort.get<std::string>();
        const char * on = enable_thinking.is_null() ? "N" : (enable_thinking.get<bool>() ? "T" : "F");
        static const std::map<std::string, const char *> kMapping = {
            {"N", "high"}, {"Noff", "off"}, {"Nlow", "low"}, {"Nhigh", "high"}, {"Nxhigh", "xhigh"},
            {"F", "off"}, {"Foff", "off"},
            {"T", "high"}, {"Tlow", "low"}, {"Thigh", "high"}, {"Txhigh", "xhigh"}};
        const auto it = kMapping.find(std::string(on) + eff);
        if (it == kMapping.end())
            throw std::runtime_error("conflict thinking settings: enable_thinking=" + py_repr(enable_thinking) +
                                     " reasoning_effort=" + py_repr(reasoning_effort) + " ");
        return it->second;
    }

    // The message view shared by rendering: reasoning/role normalization, then tool results aligned.
    nlohmann::ordered_json normalize_messages(const nlohmann::ordered_json & messages,
                                              const nlohmann::ordered_json & preserve_thinking) const {
        if (!preserve_thinking.is_null() && !preserve_thinking.is_boolean())
            throw std::runtime_error("unsupported preserve_thinking value: " + py_repr(preserve_thinking) +
                                     ", expected True, False, or None");
        const bool preserve = preserve_thinking.is_null() ? true : preserve_thinking.get<bool>();
        nlohmann::ordered_json msgs = messages;
        for (auto & m : msgs) {
            // `developer` role is rendered as a system turn
            if (str_or_empty(m.contains("role") ? m.at("role") : nlohmann::ordered_json()) == "developer") m["role"] = "system";
            const std::string role = str_or_empty(m.at("role"));
            if (role != "system" && role != "user" && role != "assistant" && role != "tool")
                throw std::runtime_error("unsupported message role: " + py_repr(m.at("role")) +
                                         ", expected ('system', 'user', 'assistant', 'tool')");
            // reasoning content could be passed as `reasoning`
            if (!m.contains("reasoning_content") && m.contains("reasoning")) {
                m["reasoning_content"] = m["reasoning"];
                m.erase("reasoning");
            }
        }
        if (!preserve) {
            // A tool or system message does not begin a new user task. With no user turn,
            // retain all reasoning rather than guessing a history boundary.
            size_t last_user = 0;   // python: the index of the last user turn, else -1; here that index + 1, else 0
            for (size_t i = msgs.size(); i-- > 0;)
                if (str_or_empty(msgs[i].at("role")) == "user") { last_user = i + 1; break; }
            for (size_t i = 0; i + 1 < last_user; ++i)
                if (str_or_empty(msgs[i].at("role")) == "assistant") msgs[i]["reasoning_content"] = nlohmann::ordered_json::array();
        }
        return reorder_tool_results(msgs);
    }

    // scaffolding (special tokens recognized)
    static void sp(std::vector<EncodeSegment> & segs, const std::string & text) {
        if (text.empty()) return;
        segs.push_back({text, true});
    }
    // data (special tokens NOT recognized -> anti-injection)
    static void dt(std::vector<EncodeSegment> & segs, const std::string & text) {
        if (text.empty()) return;
        segs.push_back({text, false});
    }

    // content (text; the media items the oracle renders as their control tokens are
    // refused - this path serves text)
    static void render_content(std::vector<EncodeSegment> & segs, const nlohmann::ordered_json & content) {
        if (content.is_null()) return;
        if (content.is_string()) {
            dt(segs, content.get<std::string>());
            return;
        }
        if (content.is_array()) {
            for (const auto & part : content) {
                if (part.is_string()) {
                    dt(segs, part.get<std::string>());
                    continue;
                }
                const nlohmann::ordered_json ptype = part.is_object() && part.contains("type") ? part.at("type") : nlohmann::ordered_json();
                if (!ptype.is_string() || ptype.get<std::string>() != "text")
                    throw std::runtime_error("unsupported content part type: " + py_repr(ptype));
                // python: part.get("text", "") - a missing or null text is no segment
                const nlohmann::ordered_json text = part.contains("text") ? part.at("text") : nlohmann::ordered_json();
                if (text.is_null()) continue;
                if (!text.is_string()) throw std::runtime_error("a text part's text is not a string");
                dt(segs, text.get<std::string>());
            }
            return;
        }
        dt(segs, py_dumps(content));   // unknown shape -> stringified defensively as data
    }

    // The message's content as the encoder reads it: a string, or - where the frontend joined
    // several text parts - those parts, each a text item of its own (the oracle's TextParts).
    static nlohmann::ordered_json content_of(const nlohmann::ordered_json & m) {
        const nlohmann::ordered_json content = m.contains("content") ? m.at("content") : nlohmann::ordered_json();
        if (m.contains("_parts") && m.at("_parts").is_array() && !m.at("_parts").empty()) {
            nlohmann::ordered_json items = nlohmann::ordered_json::array();
            for (const auto & p : m.at("_parts")) {
                nlohmann::ordered_json item = nlohmann::ordered_json::object();
                item["type"] = "text";
                item["text"] = p;
                items.push_back(std::move(item));
            }
            return items;
        }
        return content;
    }

    static void render_system(std::vector<EncodeSegment> & segs, const nlohmann::ordered_json & m,
                              const nlohmann::ordered_json & tools_norm) {
        sp(segs, std::string(kQ4ImStart) + "system\n");
        std::vector<EncodeSegment> content_segs;
        render_content(content_segs, content_of(m));
        segs.insert(segs.end(), content_segs.begin(), content_segs.end());
        if (!tools_norm.empty()) {
            // Zero-text cache anchors must not introduce a separator.
            bool any_text = false;
            for (const auto & s : content_segs) any_text = any_text || !s.text.empty();
            if (any_text) sp(segs, "\n\n");
            render_tools_block(segs, tools_norm);
        }
        sp(segs, std::string(kQ4ImEnd) + "\n");
    }

    static void render_user(std::vector<EncodeSegment> & segs, const nlohmann::ordered_json & m) {
        sp(segs, std::string(kQ4ImStart) + "user\n");
        render_content(segs, content_of(m));
        sp(segs, std::string(kQ4ImEnd) + "\n");
    }

    static void render_tool(std::vector<EncodeSegment> & segs, const nlohmann::ordered_json & m) {
        sp(segs, std::string(kQ4ImStart) + "tool\n");
        render_content(segs, content_of(m));
        // Association IDs and legacy <tool_response> wrappers are not rendered.
        sp(segs, std::string("\n") + kQ4ImEnd + "\n");
    }

    static void render_assistant(std::vector<EncodeSegment> & segs, const nlohmann::ordered_json & m) {
        sp(segs, std::string(kQ4ImStart) + "assistant\n");

        // render the content block (text and/or images) into its own segment list
        std::vector<EncodeSegment> content_block;
        render_content(content_block, content_of(m));

        // Canonicalize only the outer data-text boundaries of the content field,
        // stopping at the first media/control segment. Generation-time trailing or
        // leading whitespace on a historical turn would otherwise re-encode to a
        // different token run and drift the prefix the cache keyed on.
        // Internal whitespace, media and tool arguments are untouched. Emptied
        // segments are kept.
        for (auto & segment : content_block) {
            if (segment.text.empty()) continue;
            if (segment.allow_special) break;
            segment.text = py_strip(segment.text, /*left=*/true, /*right=*/false);
            if (!segment.text.empty()) break;
        }
        for (size_t i = content_block.size(); i-- > 0;) {
            if (content_block[i].text.empty()) continue;
            if (content_block[i].allow_special) break;
            content_block[i].text = py_strip(content_block[i].text, /*left=*/false, /*right=*/true);
            if (!content_block[i].text.empty()) break;
        }

        // Every historical assistant turn has exactly one tight think block.
        // Empty reasoning is ``<think></think>``. Normalize the reasoning's outer
        // whitespace just as for content, so the think block is stable across
        // re-encodes of the same history.
        const std::string reasoning_text =
            py_strip(reasoning_to_text(m.contains("reasoning_content") ? m.at("reasoning_content") : nlohmann::ordered_json()));
        // Match compat's generation region: prefilled think tags carry no loss.
        sp(segs, kQ4ThinkOpen);
        dt(segs, reasoning_text);
        sp(segs, kQ4ThinkClose);

        // Append calls directly after the normalized content. Internal content
        // whitespace and tool-argument values remain unchanged.
        segs.insert(segs.end(), content_block.begin(), content_block.end());
        if (m.contains("tool_calls") && m.at("tool_calls").is_array())
            for (const auto & tc : m.at("tool_calls")) {
                const std::vector<EncodeSegment> call = tool_call_segments(tc);
                segs.insert(segs.end(), call.begin(), call.end());
            }

        sp(segs, kQ4ImEnd);
        sp(segs, "\n");
    }

    static std::vector<EncodeSegment> tool_call_segments(const nlohmann::ordered_json & tc) {
        // name and arguments of a call: the OpenAI wrapper's, or the call's own (a bare function)
        const nlohmann::ordered_json & fn = tc.contains("function") && tc.at("function").is_object() ? tc.at("function") : tc;
        const std::string name = fn.at("name").get<std::string>();
        const nlohmann::ordered_json arguments = fn.contains("arguments") ? fn.at("arguments") : nlohmann::ordered_json();
        const auto pairs = normalize_arguments(arguments);
        // TOOL_CALL_O / TOOL_CALL_C are real control tokens and therefore hard tokenizer
        // boundaries. Everything between them is ordinary XML-ish text: the whole body in
        // one data segment, so its token IDs are exactly those obtained by continuously
        // tokenizing the rendered text. Tool call content is ordinary data without
        // protocol-level anti-injection.
        std::string body = "<function=" + name + ">\n";
        for (const auto & kv : pairs)
            body += "<parameter=" + as_text(nlohmann::ordered_json(kv.first)) + ">\n" + as_text(kv.second) + "\n</parameter>\n";
        body += "</function>\n";
        return {{std::string(kQ4ToolCallOpen) + "\n", true}, {body, false}, {kQ4ToolCallClose, true}};
    }

    // Normalize arguments -> ordered list of (key, value): a JSON string (OpenAI), a dict
    // (Hugging Face), or a list of dicts (each dict's items in order).
    static std::vector<std::pair<std::string, nlohmann::ordered_json>> normalize_arguments(const nlohmann::ordered_json & arguments) {
        using Pairs = std::vector<std::pair<std::string, nlohmann::ordered_json>>;
        if (arguments.is_null()) return {};
        nlohmann::ordered_json a = arguments;
        if (a.is_string()) {
            if (py_strip(a.get<std::string>()).empty()) return {};
            nlohmann::ordered_json parsed = nlohmann::ordered_json::parse(a.get<std::string>(), nullptr, /*allow_exceptions=*/false);
            if (parsed.is_discarded()) throw std::runtime_error("tool arguments not valid JSON: " + py_repr(a));   // strict_arguments
            a = std::move(parsed);
        }
        if (a.is_object()) {
            Pairs pairs;
            for (auto it = a.begin(); it != a.end(); ++it) pairs.emplace_back(it.key(), it.value());
            return pairs;
        }
        if (a.is_array()) {
            Pairs pairs;
            for (const auto & item : a) {
                if (!item.is_object()) throw std::runtime_error("list argument element must be dict, got " + py_repr(item));
                for (auto it = item.begin(); it != item.end(); ++it) pairs.emplace_back(it.key(), it.value());
            }
            return pairs;
        }
        throw std::runtime_error(std::string("unsupported arguments type: <class '") + json_type_name(a) + "'>");
    }

    // `v` (a string, or the JSON of one, or a call's arguments) as text
    static std::string as_text(const nlohmann::ordered_json & v) { return v.is_string() ? v.get<std::string>() : py_dumps(v); }

    // Collapse ``reasoning_content`` to the inner text of the think block: a str (used
    // verbatim) or a list of parts (text parts concatenated; any other part stringified).
    static std::string reasoning_to_text(const nlohmann::ordered_json & reasoning) {
        if (reasoning.is_null()) return "";
        if (reasoning.is_string()) return reasoning.get<std::string>();
        if (reasoning.is_array()) {
            std::string out;
            for (const auto & part : reasoning) {
                if (part.is_string()) out += part.get<std::string>();
                else if (part.is_object() && (!part.contains("type") || part.at("type").is_null() ||
                                              (part.at("type").is_string() && part.at("type") == "text"))) {
                    // python: part.get("text", "")
                    if (!part.contains("text") || part.at("text").is_null()) continue;
                    if (!part.at("text").is_string()) throw std::runtime_error("a text part's text is not a string");
                    out += part.at("text").get<std::string>();
                } else out += as_text(part);
            }
            return out;
        }
        return as_text(reasoning);
    }

    // Map opaque call ids to rendered position and function name: every list entry advances
    // the 1-based position, malformed/id-less entries are skipped, duplicates keep the first.
    // (The name is what the oracle hands its callers; nothing rendered here reads it.)
    static std::map<std::string, size_t> tool_call_positions(const nlohmann::ordered_json & tool_calls) {
        std::map<std::string, size_t> index;
        if (!tool_calls.is_array()) return index;
        size_t position = 0;
        for (const auto & tool_call : tool_calls) {
            ++position;
            if (!tool_call.is_object() || !tool_call.contains("id") || tool_call.at("id").is_null()) continue;
            index.emplace(py_str(tool_call.at("id")), position);
        }
        return index;
    }

    // Reorder each run of consecutive ``tool`` messages to match the preceding assistant's
    // ``tool_calls`` order, matched by ``tool_call_id == tool_calls[].id``. A run that
    // can't be fully matched (missing/unknown ids) is left untouched.
    static nlohmann::ordered_json reorder_tool_results(const nlohmann::ordered_json & messages) {
        nlohmann::ordered_json out = nlohmann::ordered_json::array();
        std::map<std::string, size_t> id_index;
        const size_t n = messages.size();
        size_t i = 0;
        while (i < n) {
            const std::string role = str_or_empty(messages[i].at("role"));
            if (role == "assistant") {
                id_index = tool_call_positions(messages[i].contains("tool_calls") ? messages[i].at("tool_calls") : nlohmann::ordered_json());
                out.push_back(messages[i]);
                ++i;
                continue;
            }
            if (role != "tool") {
                out.push_back(messages[i]);
                ++i;
                continue;
            }
            struct Run { size_t pos; size_t off; const nlohmann::ordered_json * msg; bool matched; };
            std::vector<Run> run;
            bool unresolved = false;
            size_t off = 0;
            while (i < n && str_or_empty(messages[i].at("role")) == "tool") {
                const nlohmann::ordered_json & tm = messages[i];
                // python: tm.get("tool_call_id", tm.get("id")) - a tool_call_id that is there, even null, wins
                const nlohmann::ordered_json cid = tm.contains("tool_call_id") ? tm.at("tool_call_id")
                                                    : tm.contains("id")         ? tm.at("id")
                                                                                : nlohmann::ordered_json();
                const auto matched = cid.is_null() ? id_index.end() : id_index.find(py_str(cid));
                unresolved = unresolved || matched == id_index.end();
                run.push_back({matched == id_index.end() ? 0 : matched->second, off, &tm, matched != id_index.end()});
                ++off;
                ++i;
            }
            if (unresolved) {
                for (const auto & t : run) out.push_back(*t.msg);
            } else {
                std::stable_sort(run.begin(), run.end(), [](const Run & a, const Run & b) { return a.pos != b.pos ? a.pos < b.pos : a.off < b.off; });
                for (const auto & t : run) out.push_back(*t.msg);
            }
        }
        return out;
    }

    static void render_tools_block(std::vector<EncodeSegment> & segs, const nlohmann::ordered_json & tools_norm) {
        sp(segs, "# Tools\n\n"
                 "You may call one or more functions to assist with the user query.\n\n"
                 "You are provided with function signatures within <tools></tools> XML tags:\n"
                 "<tools>\n");
        for (const auto & t : tools_norm) {
            dt(segs, py_dumps(t));
            sp(segs, "\n");
        }
        sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        // Only <tool_call> has dedicated boundary tokens. Dynamic function and parameter
        // names intentionally follow Qwen's plaintext XML-ish form.
        sp(segs, std::string(kQ4ToolCallOpen) + "\n");
        dt(segs, "<function={function-name}>\n"
                 "<parameter={parameter-name}>\n"
                 "{parameter-value}\n"
                 "</parameter>\n"
                 "</function>\n");
        sp(segs, kQ4ToolCallClose);
    }

    // every tool as the OpenAI object {"type": "function", "function": {...}}
    static nlohmann::ordered_json normalize_tools(const nlohmann::ordered_json & tools) {
        nlohmann::ordered_json out = nlohmann::ordered_json::array();
        if (tools.is_null() || tools.empty()) return out;
        for (const auto & t : tools) {
            if (!t.is_object()) throw std::runtime_error("unsupported tool spec: " + py_repr(t));
            nlohmann::ordered_json w;
            if (str_or_empty(t.contains("type") ? t.at("type") : nlohmann::ordered_json()) == "function" && t.contains("function")) w = t;
            else {
                w = nlohmann::ordered_json::object();
                w["type"] = "function";
                w["function"] = t.contains("function") ? t.at("function") : t;
            }
            out.push_back(std::move(w));
        }
        return out;
    }
};

// The encoder's segments as the engine's GENT path takes them: the prompt text, the byte
// spans of the data segments (special-token text there stays text) and the byte offsets
// where tokenizing starts afresh (every segment boundary - the oracle's cuts).
struct EncodedPrompt {
    std::string text;
    std::vector<std::pair<size_t, size_t>> plain;
    std::vector<size_t> cuts;
};

inline EncodedPrompt encoded_prompt(const std::vector<EncodeSegment> & segments) {
    EncodedPrompt p;
    size_t at = 0;
    for (const auto & s : segments) {
        if (s.text.empty()) continue;
        if (!s.allow_special) p.plain.emplace_back(at, at + s.text.size());
        p.text += s.text;
        at += s.text.size();
        p.cuts.push_back(at);
    }
    if (!p.cuts.empty()) p.cuts.pop_back();   // the end of the last segment is no cut
    return p;
}

// What the oracle's encoder reads of a conversation: openai_to_messages rebuilt every
// call as its function alone and every tool result as its content alone, so the encoder
// sees no call id and its own alignment of results never moves one (the frontend's
// _order_chat_tool_results did that).  The engine's prepared messages keep the ids its
// templates read (tie_results_to_calls); they are taken out of the encoder's view here.
inline nlohmann::ordered_json encoder_messages(const nlohmann::ordered_json & messages) {
    nlohmann::ordered_json out = messages;
    for (auto & m : out) {
        if (m.contains("tool_calls"))
            for (auto & c : m["tool_calls"]) {
                nlohmann::ordered_json fn = nlohmann::ordered_json::object();
                fn["function"] = c.at("function");
                c = std::move(fn);
            }
        if (str_or_empty(m.at("role")) == "tool") {
            m.erase("tool_call_id");
            m.erase("name");
        }
    }
    return out;
}

// A prepared chat of a Qwen4 pack as the GENT path takes it (the MSG verb's render for
// chat_protocol qwen4).  Throws the oracle's refusals.
inline EncodedPrompt encode_qwen4(const PreparedChat & chat, const bool add_generation_prompt = true) {
    return encoded_prompt(Qwen4ChatEncoder().encode(encoder_messages(chat.messages), chat.tools, add_generation_prompt,
                                                    chat.kwargs));
}

} // namespace basalt::program::serve
