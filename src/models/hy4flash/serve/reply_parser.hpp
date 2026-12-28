// src/program/serve/hy4flash_parser.hpp - the Hy4-flash dialect's reply parser, ported 1:1 from the python
// oracle's serve/models/hy4flash.py (F4): optional `<think:opensource>` reasoning, the answer, then
// `<tool_calls:opensource>` holding `<tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource>
// <arg_value:opensource>V</arg_value:opensource>...</tool_call:opensource>` elements: a string value written
// as it is, any other value as JSON. The official token suffix rides in the tags.
#pragma once

#include "program/serve/output_parser.hpp"

namespace basalt::program::serve {
namespace tcall {

struct Hy4Tags {
    inline static const std::string SUFFIX = ":opensource";
    std::string think, think_end, calls, calls_end, call, call_end, key, key_end, value, value_end, response,
        response_end;

    Hy4Tags() {
        think = "<think" + SUFFIX + ">";
        think_end = "</think" + SUFFIX + ">";
        calls = "<tool_calls" + SUFFIX + ">";
        calls_end = "</tool_calls" + SUFFIX + ">";
        call = "<tool_call" + SUFFIX + ">";
        call_end = "</tool_call" + SUFFIX + ">";
        key = "<arg_key" + SUFFIX + ">";
        key_end = "</arg_key" + SUFFIX + ">";
        value = "<arg_value" + SUFFIX + ">";
        value_end = "</arg_value" + SUFFIX + ">";
        response = "<tool_response" + SUFFIX + ">";
        response_end = "</tool_response" + SUFFIX + ">";
    }
};

struct Hy4Parser {
    Hy4Tags t;
    std::string state = "reasoning";
    std::string buf;
    bool stream_tools = true;
    Props props;   // tool name -> its parameter schemas
    std::vector<std::pair<std::string, const JsonValue*>> tools_order;
    std::string sub = "between";   // inside a call block: between | name | args | key | open | value
    std::shared_ptr<ToolCall> call;
    Json args = Json::object();
    bool first = true;
    std::string key;
    const JsonValue* schema = nullptr;
    bool text_value = false;
    std::vector<std::string> raw_parts;
    bool block_called = false;
    long call_counter = 0;

    Hy4Parser(bool thinking = true, const Json* tools = nullptr, bool streaming = true) {
        state = thinking ? "reasoning" : "content";
        stream_tools = streaming;
        if (tools && tools->is_array()) {
            for (const auto& tool : *tools) {
                if (!tool.is_object() || !tool.contains("name") || !tool["name"].is_string()) continue;
                JsonValue jv;
                json_to_jv(tool, jv);
                // the oracle's props dict is keyed by tool name, so a tool declared twice replaces the first
                // one's schemas outright; drop the earlier entries here the same way
                const std::string name = tool["name"].get<std::string>();
                const std::string prefix = name + "::";
                props.erase(std::remove_if(props.begin(), props.end(),
                                           [&prefix](const std::pair<std::string, JsonValue>& kv) {
                                               return kv.first.rfind(prefix, 0) == 0;
                                           }),
                            props.end());
                tools_order.emplace_back(name, nullptr);
                Props p = properties_of(&jv);
                for (auto& kv : p) props.push_back({name + "::" + kv.first, std::move(kv.second)});
            }
        }
    }

    const JsonValue* prop_of(const std::string& tool, const std::string& name) const {
        const std::string k = tool + "::" + name;
        for (const auto& kv : props)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }

    std::string raw() const {
        std::string out;
        for (const std::string& p : raw_parts) out += p;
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

    bool reasoning_state(std::vector<Event>& out) {
        if (buf.empty()) return false;
        if (buf.find('<') == std::string::npos) {
            Event e;
            e.kind = "reasoning";
            e.text = buf;
            out.push_back(std::move(e));
            buf.clear();
            return false;
        }
        const size_t end = buf.find(t.think_end);
        const size_t calls = buf.find(t.calls);
        if (end != std::string::npos && (calls == std::string::npos || end < calls)) {
            if (end) {
                Event e;
                e.kind = "reasoning";
                e.text = buf.substr(0, end);
                out.push_back(std::move(e));
            }
            buf.erase(0, end + t.think_end.size());
            state = "content";
            return true;
        }
        if (calls != std::string::npos) {   // the thinking ran straight into the calls
            if (calls) {
                Event e;
                e.kind = "reasoning";
                e.text = buf.substr(0, calls);
                out.push_back(std::move(e));
            }
            buf.erase(0, calls + t.calls.size());
            state = "call";
            sub = "between";
            block_called = false;
            return true;
        }
        const size_t keep = hold_back(buf, {t.think_end, t.calls});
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
        if (buf.empty()) return false;
        if (buf.find('<') == std::string::npos) {
            Event e;
            e.kind = "content";
            e.text = buf;
            out.push_back(std::move(e));
            buf.clear();
            return false;
        }
        const size_t calls = buf.find(t.calls);
        if (calls != std::string::npos) {
            if (calls) {
                Event e;
                e.kind = "content";
                e.text = buf.substr(0, calls);
                out.push_back(std::move(e));
            }
            buf.erase(0, calls + t.calls.size());
            state = "call";
            sub = "between";
            block_called = false;
            return true;
        }
        const size_t keep = hold_back(buf, {t.calls});
        if (buf.size() > keep) {
            Event e;
            e.kind = "content";
            e.text = buf.substr(0, buf.size() - keep);
            out.push_back(std::move(e));
            buf.erase(0, buf.size() - keep);
        }
        return false;
    }

    bool call_state(std::vector<Event>& out) {
        if (sub == "value") {
            std::string b = buf;
            if (b.find('<') == std::string::npos) {
                if (!b.empty()) {
                    raw_parts.push_back(b);
                    if (text_value && stream_tools) args_piece(out, escape_str(b, false));
                    buf.clear();
                }
                return false;
            }
            const size_t end = b.find(t.value_end);
            if (end != std::string::npos) {
                const std::string text = b.substr(0, end);
                if (!text.empty()) raw_parts.push_back(text);
                const std::string value = raw();
                raw_parts.clear();
                args[key] = decode_param(value, schema);
                if (stream_tools) {
                    if (text_value) args_piece(out, escape_str(text, false) + "\"");
                    else args_piece(out, dump_json_str(args[key], false, false));
                }
                buf = b.substr(end + t.value_end.size());
                sub = "args";
                return true;
            }
            const size_t keep = hold_back(b, {t.value_end});
            const size_t cut = b.size() - keep;
            if (cut) {
                const std::string text = b.substr(0, cut);
                buf = b.substr(cut);
                raw_parts.push_back(text);
                if (text_value && stream_tools) args_piece(out, escape_str(text, false));
            }
            return false;
        }
        if (sub == "between") {
            const std::string s(lstrip_py(buf));
            if (s.starts_with(t.calls_end)) {
                buf = s.substr(t.calls_end.size());
                state = "content";
                return true;
            }
            if (s.starts_with(t.call)) {
                buf = s.substr(t.call.size());
                sub = "name";
                return true;
            }
            if (!s.empty() && !(t.calls_end.starts_with(s) || t.call.starts_with(s))) {
                if (!block_called) {
                    Event e;
                    e.kind = "content";
                    e.text = t.calls;   // not a call block: the opener is text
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
        if (sub == "name") {   // the name ends at the first argument or at the close of the call
            long best = -1;
            std::string tag;
            for (const std::string* mark : {&t.key, &t.call_end, &t.calls_end, &t.call}) {
                const size_t at = buf.find(*mark);
                if (at != std::string::npos && (best < 0 || (long) at < best)) {
                    best = (long) at;
                    tag = *mark;
                }
            }
            if (best < 0) return false;
            const size_t end = (size_t) best;
            if (tag == t.calls_end) {   // block closed before any valid call header: recover to content
                buf = buf.substr(end + t.calls_end.size());
                state = "content";
                sub = "between";
                return true;
            }
            if (tag == t.call) {   // a new call opened before this one ended: skip the broken name
                buf = buf.substr(end + t.call.size());
                return true;
            }
            call = std::make_shared<ToolCall>();
            call->id = "call_" + std::to_string(++call_counter);
            call->name = strip_py(buf.substr(0, end));
            args = Json::object();
            first = true;
            sub = "args";
            block_called = true;
            buf = buf.substr(end);
            if (stream_tools) {
                Event e;
                e.kind = "tool_start";
                e.call = call;
                out.push_back(std::move(e));
            }
            args_piece(out, "{");
            return true;
        }
        if (sub == "args") {
            const std::string s(lstrip_py(buf));
            if (s.starts_with(t.call_end)) {
                buf = s.substr(t.call_end.size());
                sub = "between";
                end_call(out);
                return true;
            }
            if (s.starts_with(t.key)) {
                buf = s.substr(t.key.size());
                sub = "key";
                key.clear();
                return true;
            }
            if (s.empty() || t.call_end.starts_with(s) || t.key.starts_with(s)) return false;
            // malformed tag or unexpected text inside a call: close streamed JSON (no tool_call) and recover
            args_piece(out, "}");
            call = nullptr;
            if (s.starts_with(t.calls_end) || t.calls_end.starts_with(s) || s.starts_with(t.call) ||
                t.call.starts_with(s)) {
                buf = s;
                sub = "between";
                return true;
            }
            state = "content";
            sub = "between";
            return true;
        }
        if (sub == "key") {
            long best = -1;
            std::string tag;
            for (const std::string* mark : {&t.key_end, &t.call_end, &t.calls_end}) {
                const size_t at = buf.find(*mark);
                if (at != std::string::npos && (best < 0 || (long) at < best)) {
                    best = (long) at;
                    tag = *mark;
                }
            }
            if (best < 0) return false;
            const size_t end = (size_t) best;
            if (tag == t.key_end) {
                key = buf.substr(0, end);
                buf = buf.substr(end + t.key_end.size());
                sub = "open";
                return true;
            }
            args_piece(out, "}");
            call = nullptr;
            if (tag == t.calls_end) {
                buf = buf.substr(end + t.calls_end.size());
                state = "content";
                sub = "between";
            } else {
                buf = buf.substr(end + t.call_end.size());
                sub = "between";
            }
            return true;
        }
        // open: the value's opening follows the key
        const std::string s(lstrip_py(buf));
        if (!s.starts_with(t.value)) {
            if (!s.empty() && !t.value.starts_with(s)) {   // a key with no value: skip it
                buf = s;
                sub = "args";
                return true;
            }
            return false;
        }
        buf = s.substr(t.value.size());
        sub = "value";
        raw_parts.clear();
        schema = call ? prop_of(call->name, key) : nullptr;
        const auto [text_kind, null_kind] = text_kinds(schema);
        text_value = text_kind && !null_kind;   // streamed as the text it is; any other value decoded whole
        if (stream_tools)
            args_piece(out, (first ? "" : ",") + std::string("\"") + escape_str(key, false) + "\":");
        first = false;
        if (text_value) args_piece(out, "\"");
        return true;
    }

    std::vector<Event> feed(std::string_view delta) {
        if (buf.empty() && !delta.empty() && delta.find('<') == std::string_view::npos) {
            if (state == "call") {
                if (sub == "value") {
                    raw_parts.push_back(std::string(delta));
                    if (text_value && stream_tools) {
                        std::vector<Event> out;
                        args_piece(out, escape_str(delta, false));
                        return out;
                    }
                    return {};
                }
            } else {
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
        if (state == "call") {
            if (call != nullptr) {
                if (sub == "value") {
                    if (!buf.empty()) raw_parts.push_back(buf);
                    if (stream_tools) {
                        if (text_value) args_piece(out, escape_str(buf, false) + "\"");
                        else args_piece(out, dump_json_str(decode_param(raw(), schema), false, false));
                    }
                    raw_parts.clear();
                }
                args_piece(out, "}");
                call = nullptr;
            } else if (!block_called) {
                const std::string prefix = t.calls + (sub == "name" ? t.call : "");
                Event e;
                e.kind = "content";
                e.text = prefix + buf;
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
