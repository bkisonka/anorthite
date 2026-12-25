// src/program/serve/chat_render.hpp - the MSG verb's render path (F2 of the
// daemon-serve plan): the client's messages and tools prepare the way the python
// server did before jinja2 saw them (openai_to_messages in serve/frontend.py, and
// the two steps the Gemma-4 renderer takes for it: a tool result is tied to its
// call, the template reads each tool in its OpenAI wrapper), the pack's chat
// template (tokenizer/chat_template.jinja, else the compiled-in default) renders
// through minja, and the result goes down the plain GENT path (tokenize, GEN @seq).
#pragma once

#include "minja/minja.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::program::serve {

// The python server's content handling: a string stays, an array of parts
// flattens to the text parts joined, null becomes an empty string.
inline std::string flatten_content(const nlohmann::ordered_json & content, std::string & err) {
    if (content.is_null()) return {};
    if (content.is_string()) return content.get<std::string>();
    if (content.is_array()) {
        std::string text;
        for (const auto & part : content) {
            if (part.is_string()) {
                text += part.get<std::string>();
                continue;
            }
            if (part.is_object()) {
                const auto type = part.contains("type") && part["type"].is_string()
                                      ? part["type"].get<std::string>()
                                      : std::string();
                if (type == "text" || type == "input_text" || type.empty()) {
                    if (part.contains("text") && part["text"].is_string())
                        text += part["text"].get<std::string>();
                    continue;
                }
            }
            err = "content part is neither text nor a text part";
            return {};
        }
        return text;
    }
    err = "content must be a string, an array of parts, or null";
    return {};
}

// The template context of a history tool call: function.name (a non-empty
// string) and function.arguments as a mapping - the oracle's shape at the
// template (openai_to_messages + _checked_tool_call in serve/frontend.py).
// The wire format's arguments is a JSON string: it is deserialized here (an
// unparsable string is history like any other - it rides as written, so the model
// sees what it sent); whatever is still not a mapping is wrapped as
// {"arguments": ...}. The call's other fields (type, id) ride as given -
// only "function" is rebuilt.
inline nlohmann::ordered_json normalized_tool_calls(const nlohmann::ordered_json & tool_calls,
                                                    std::string & err) {
    nlohmann::ordered_json out = nlohmann::ordered_json::array();
    for (const auto & c : tool_calls) {
        if (!c.is_object()) {
            err = "tool_calls must be a list of objects";
            return {};
        }
        const nlohmann::ordered_json & fn = c.contains("function") ? c["function"] : c;
        if (!fn.is_object()) {
            err = "tool_calls must be a list of objects (each with a \"function\" object)";
            return {};
        }
        if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty()) {
            err = "each tool call must have a string name";
            return {};
        }
        nlohmann::ordered_json nf;
        nf["name"] = fn["name"];
        nlohmann::ordered_json args = fn.contains("arguments") ? fn["arguments"] : nlohmann::ordered_json();
        if (args.is_null()) {
            nf["arguments"] = nlohmann::ordered_json::object();
        } else if (args.is_string()) {
            const std::string raw = args.get<std::string>();
            nlohmann::ordered_json parsed = raw.find_first_not_of(" \t\r\n\f\v") == std::string::npos
                                        ? nlohmann::ordered_json::object()
                                        : nlohmann::ordered_json::parse(raw, nullptr, /*allow_exceptions=*/false);
            if (parsed.is_discarded()) parsed = std::move(args); // unparsable: as written
            if (parsed.is_object()) nf["arguments"] = std::move(parsed);
            else {
                nlohmann::ordered_json wrapped;
                wrapped["arguments"] = std::move(parsed);
                nf["arguments"] = std::move(wrapped);
            }
        } else if (args.is_object()) {
            nf["arguments"] = std::move(args);
        } else {
            nlohmann::ordered_json wrapped;
            wrapped["arguments"] = std::move(args);
            nf["arguments"] = std::move(wrapped);
        }
        nlohmann::ordered_json call = c;
        call["function"] = std::move(nf);
        out.push_back(std::move(call));
    }
    return out;
}

// The shape a template reads a tool in - a property of the model's dialect in
// the oracle (serve/models/*): the Qwen Jinja templates and Gemma-4's serialize
// the OpenAI object, {"type": "function", "function": {...}}; the base dialect
// hands the template each tool as its bare function object.
enum class ToolShape {
    Wrapped,
    Flat,
};

// What else of a model's chat is the dialect's (the oracle's serve/models/Dialect
// subclasses): the tool shape and the late-system rule above, how the frontend's
// reasoning level is spelled for the template (effort_level), and the template's
// own kwarg names (template_kwargs).
struct ChatDialect {
    // the oracle's dialect, as far as its prompt is a Jinja template (the dialects whose
    // prompt is an encoder of their own - Qwen4's, DeepSeek's, Mistral-5's, Ernie's - are
    // not rendered through a template; their effort rules are here for completeness)
    enum class Kind {
        Base,       // no names of its own
        Qwen,       // the Qwen Jinja family
        Qwen4,
        Gemma4,
        Hy4flash,
        Inkling2,
        Deepseek41,
        Mistral5,
        Muse,
    };
    ToolShape tool_shape = ToolShape::Wrapped;
    bool late_system = false;
    Kind kind = Kind::Base;
    bool minimal_effort = false;           // the template has a `minimal` level (else minimal is thinking off)
    bool thinking_on_by_default = false;   // Gemma-4: enable_thinking unless the request turned it off (the template's own default is off)
    const char * bos_token = nullptr;      // Gemma-4: the template's bos_token - the prompt opens with it
};

// python's type(x).__name__ for the refusal texts.
inline const char* json_type_name(const nlohmann::ordered_json & v) {
    if (v.is_string()) return "str";
    if (v.is_array()) return "list";
    if (v.is_boolean()) return "bool";
    if (v.is_number_integer()) return "int";
    if (v.is_number_float()) return "float";
    return "NoneType";
}

inline bool nonempty_string(const nlohmann::ordered_json & v) {
    return v.is_string() && !v.get<std::string>().empty();
}

// The request's tools as the template takes them (the oracle's _tool_list, then
// the dialect's shape): a list of objects, each with a non-empty string name;
// an MCP tools/list entry's inputSchema is the schema under its other name; a
// tool's schema ("parameters") is an object when it is there - a string or a
// list would otherwise fail on the model's first call of that tool.
inline nlohmann::ordered_json normalized_tools(const nlohmann::ordered_json & tools, ToolShape shape) {
    if (tools.is_null() || (tools.is_array() && tools.empty())) return nlohmann::ordered_json::array();
    const std::string shape_text = shape == ToolShape::Wrapped
        ? "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}"
        : "{\"name\": ..., \"parameters\": {...}}";
    const auto refuse = [&](const std::string & what) {
        throw std::runtime_error("tools must be a list of tool objects, each " + shape_text + what);
    };
    if (!tools.is_array()) refuse("");
    nlohmann::ordered_json out = nlohmann::ordered_json::array();
    for (size_t i = 0; i < tools.size(); ++i) {
        const nlohmann::ordered_json & t = tools[i];
        if (!t.is_object()) refuse("");
        const bool wrapped = t.contains("type") && t["type"] == "function";
        nlohmann::ordered_json fn = wrapped && t.contains("function") ? t["function"] : t;   // python: t.get(wrapper, t)
        if (!fn.is_object() || !nonempty_string(fn.contains("name") ? fn["name"] : nlohmann::ordered_json()))
            throw std::runtime_error("tools[" + std::to_string(i) + "] has no name: each tool must be " + shape_text);
        // MCP tools/list entries can arrive alongside native function definitions.
        // Normalize before validation so the template and the grammar see the same schema.
        if (fn.contains("inputSchema") && !fn.contains("parameters")) {
            fn["parameters"] = fn["inputSchema"];
            fn.erase("inputSchema");
        }
        const std::string name = fn["name"].get<std::string>();
        if (fn.contains("parameters") && !fn["parameters"].is_null() && !fn["parameters"].is_object())
            throw std::runtime_error("tools[" + std::to_string(i) + "] (" + name + "): \"parameters\" must be an object (the "
                                     "JSON schema of its parameters), not " + json_type_name(fn["parameters"]));
        if (fn.contains("parameters") && fn["parameters"].is_object() && fn["parameters"].contains("properties") &&
            !fn["parameters"]["properties"].is_null() && !fn["parameters"]["properties"].is_object())
            throw std::runtime_error("tools[" + std::to_string(i) + "] (" + name + "): \"parameters.properties\" must be an "
                                     "object, not " + json_type_name(fn["parameters"]["properties"]));
        // the oracle hands the template the function object alone: the wrapper is built fresh
        // (a key of the wire's wrapper never reaches the template)
        if (shape == ToolShape::Wrapped) {
            nlohmann::ordered_json w;
            w["type"] = "function";
            w["function"] = std::move(fn);
            out.push_back(std::move(w));
        } else {
            out.push_back(std::move(fn));
        }
    }
    return out;
}

// Restore a complete, unambiguous run of tool results to its assistant's call
// order (the oracle's _order_chat_tool_results): when the run before was an
// assistant's calls and every call and result carries a distinct non-empty id,
// and the two sets are the same, the results are reordered by call rank.
inline void order_tool_results(nlohmann::ordered_json & msgs) {
    const auto id_of = [](const nlohmann::ordered_json & m, const char* key) -> std::string {
        return m.contains(key) && m[key].is_string() ? m[key].get<std::string>() : std::string();
    };
    const size_t n = msgs.size();
    size_t i = 0;
    while (i < n) {
        if (msgs[i]["role"] != "tool") { ++i; continue; }
        size_t j = i + 1;
        while (j < n && msgs[j]["role"] == "tool") ++j;
        std::vector<std::string> calls, results;
        if (i > 0 && msgs[i - 1]["role"] == "assistant" && msgs[i - 1].contains("tool_calls"))
            for (const auto & c : msgs[i - 1]["tool_calls"]) calls.push_back(id_of(c, "id"));
        for (size_t k = i; k < j; ++k) results.push_back(id_of(msgs[k], "tool_call_id"));
        const auto all_named = [](const std::vector<std::string> & v) {
            for (const auto & s : v) if (s.empty()) return false;
            return true;
        };
        if (calls.size() == results.size() && all_named(calls) && all_named(results) &&
            std::set<std::string>(calls.begin(), calls.end()).size() == calls.size() &&
            std::set<std::string>(results.begin(), results.end()).size() == results.size()) {
            std::map<std::string, size_t> rank;
            for (size_t k = 0; k < calls.size(); ++k) rank[calls[k]] = k;
            std::stable_sort(msgs.begin() + (std::ptrdiff_t) i, msgs.begin() + (std::ptrdiff_t) j,
                             [&](const nlohmann::ordered_json & a, const nlohmann::ordered_json & b) {
                                 return rank[id_of(a, "tool_call_id")] < rank[id_of(b, "tool_call_id")];
                             });
        }
        i = j;
    }
}

// Tie each tool result to its call the way the Gemma-4 and Muse-Glimmer renderers
// do: the n-th result of a run gets the id of the turn's n-th call when it carries
// none (a call with no id gets one made up) and its function's name when it
// carries none. A template that names a result after the call whose id it carries
// then reads every run right, wire ids or none.
inline void tie_results_to_calls(nlohmann::ordered_json & msgs) {
    nlohmann::ordered_json calls = nlohmann::ordered_json::array();
    size_t n = 0;
    for (auto & m : msgs) {
        if (m["role"] == "tool") {
            if (n < calls.size()) {
                if (!nonempty_string(m.contains("tool_call_id") ? m["tool_call_id"] : nlohmann::ordered_json()))
                    m["tool_call_id"] = calls[n]["id"];
                const nlohmann::ordered_json & fn = calls[n]["function"];
                if (!nonempty_string(m.contains("name") ? m["name"] : nlohmann::ordered_json()) && fn.is_object() &&
                    fn.contains("name"))
                    m["name"] = fn["name"];
            }
            ++n;
        } else if (m["role"] == "assistant" && m.contains("tool_calls")) {
            calls = nlohmann::ordered_json::array();
            size_t k = 0;
            for (const auto & c : m["tool_calls"]) {
                nlohmann::ordered_json call = c;
                if (!nonempty_string(c.contains("id") ? c["id"] : nlohmann::ordered_json()))
                    call["id"] = "call_" + std::to_string(k);
                calls.push_back(std::move(call));
                ++k;
            }
            m["tool_calls"] = calls;   // a copy: the run's results below read the same list
            n = 0;
        } else {
            calls = nlohmann::ordered_json::array();
            n = 0;
        }
    }
}

// The template's messages from an OpenAI Chat Completions body (the oracle's
// openai_to_messages, verbatim): every message is an object with a non-empty
// string role ("developer" is "system"), its content is a string (null is ""),
// an assistant's non-empty reasoning_content rides along, its tool calls are
// normalized (function.name, function.arguments as a mapping) keeping the call's
// own id and type, a tool result keeps its tool_call_id and name - then a run
// of results goes back to its call's order, each result is tied to its call, and
// a system message after the first stays a system message only where the
// template takes one anywhere (the dialect's late_system); else it is the user's,
// in place - merging it into the first would change the prompt start.
inline nlohmann::ordered_json openai_to_messages(const nlohmann::ordered_json & messages,
                                                 const bool late_system = false) {
    if (!messages.is_array()) throw std::runtime_error("the MSG body needs a messages array");
    nlohmann::ordered_json out = nlohmann::ordered_json::array();
    for (const auto & m : messages) {
        if (!m.is_object()) throw std::runtime_error("messages must be a list of objects");
        if (!nonempty_string(m.contains("role") ? m["role"] : nlohmann::ordered_json()))
            throw std::runtime_error("each message must have a string role");
        std::string role = m["role"].get<std::string>();
        if (role == "developer") role = "system";
        nlohmann::ordered_json nm;
        nm["role"] = role;
        std::string err;
        const std::string text = flatten_content(m.contains("content") ? m["content"] : nlohmann::ordered_json(), err);
        if (!err.empty()) throw std::runtime_error("message " + role + ": " + err);
        nm["content"] = text;
        if (m.contains("reasoning_content") && !m["reasoning_content"].is_null()) {
            if (!m["reasoning_content"].is_string()) throw std::runtime_error("reasoning_content must be a string");
            if (!m["reasoning_content"].get<std::string>().empty()) nm["reasoning_content"] = m["reasoning_content"];
        }
        // python: if m.get("tool_calls") - an empty list rides as absent
        if (m.contains("tool_calls") && !m["tool_calls"].is_null() && !m["tool_calls"].empty()) {
            if (!m["tool_calls"].is_array())
                throw std::runtime_error("message " + role + ": tool_calls must be a list of objects");
            std::string terr;
            auto calls = normalized_tool_calls(m["tool_calls"], terr);
            if (!terr.empty()) throw std::runtime_error("message " + role + ": " + terr);
            nm["tool_calls"] = std::move(calls);
        }
        if (m.contains("name")) nm["name"] = m["name"];
        if (m.contains("tool_call_id")) nm["tool_call_id"] = m["tool_call_id"];
        out.push_back(std::move(nm));
    }
    order_tool_results(out);
    tie_results_to_calls(out);
    if (!late_system) {
        // python: place_late_system(messages, keep=False)
        for (size_t i = 1; i < out.size(); ++i)
            if (out[i]["role"] == "system") out[i]["role"] = "user";
    }
    return out;
}

// python's repr of a JSON scalar, for the refusal texts ('text' for a string).
inline std::string py_repr(const nlohmann::ordered_json & v) {
    return v.is_string() ? "'" + v.get<std::string>() + "'" : v.dump();
}

// python frontend.EFFORT: a client's spelling of a thinking level -> the level the
// dialect's effort_level takes (nullptr: thinking off).
inline bool effort_spelling(const std::string & key, const char * & level) {
    static const std::map<std::string, const char *> kEffort = {
        {"none", nullptr}, {"off", nullptr}, {"minimal", "minimal"}, {"disabled", nullptr}, {"false", nullptr},
        {"no_think", nullptr}, {"low", "low"}, {"medium", "medium"}, {"high", "high"}, {"xhigh", "max"},
        {"max", "max"}, {"maximum", "max"}};
    const auto it = kEffort.find(key);
    if (it == kEffort.end()) return false;
    level = it->second;
    return true;
}

// python frontend.effort_kwargs: a reasoning effort as template kwargs; an unknown
// value is refused. None or "" is no kwarg; a falsy switch (false) and the off
// spellings are {"enable_thinking": false}; a number 1..100 is a level of the
// dialect's own; the rest spell low / medium / high / max.
inline nlohmann::ordered_json effort_kwargs(const nlohmann::ordered_json & value) {
    nlohmann::ordered_json out = nlohmann::ordered_json::object();
    if (value.is_null() || (value.is_string() && value.get<std::string>().empty())) return out;
    if (value.is_boolean() && !value.get<bool>()) {
        out["enable_thinking"] = false;
        return out;
    }
    std::string key = value.is_string() ? value.get<std::string>() : value.dump();
    const size_t a = key.find_first_not_of(" \t\r\n\f\v");
    key = a == std::string::npos ? std::string() : key.substr(a, key.find_last_not_of(" \t\r\n\f\v") - a + 1);
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    const bool digits = !key.empty() && key.find_first_not_of("0123456789") == std::string::npos;
    if (digits && key.size() <= 3 && std::stoi(key) >= 1) {
        out["reasoning_effort"] = std::stoi(key);
        return out;
    }
    const char * level = nullptr;
    if (!effort_spelling(key, level))
        throw std::runtime_error("unknown reasoning effort " + py_repr(value) + ": use none, low, medium, high or max");
    if (level == nullptr) out["enable_thinking"] = false;
    else out["reasoning_effort"] = level;
    return out;
}

// Whether the reply may open a thinking block (the oracle's Service.thinking_on):
// a request's enable_thinking false bans it; the default is on.
inline bool thinking_on(const nlohmann::ordered_json & kwargs) {
    return !(kwargs.contains("enable_thinking") && kwargs["enable_thinking"] == false);
}

// python Dialect.effort_level: the frontend's level (low, medium, high, max, or a
// number) as this model's template takes it.  Throws the oracle's refusal where the
// dialect takes no number.
inline nlohmann::ordered_json effort_level(const nlohmann::ordered_json & level, const ChatDialect & dialect) {
    using Kind = ChatDialect::Kind;
    const auto refuse_number = [&] {
        throw std::runtime_error("unknown reasoning effort " + level.dump() + ": use none, low, medium, high or max");
    };
    const bool is_number = level.is_number_integer() && !level.is_boolean();
    if (is_number) {
        const long long n = level.get<long long>();
        switch (dialect.kind) {
            case Kind::Inkling2:   // that many hundredths, at most 0.99
                return std::min(n / 100.0, 0.99);
            case Kind::Muse: {     // the nearest level by strength: low 8, medium 32, high 256, xhigh 512
                static const std::pair<const char *, long long> kStrengths[] = {
                    {"low", 8}, {"medium", 32}, {"high", 256}, {"xhigh", 512}};
                const auto * best = kStrengths;
                for (const auto & s : kStrengths)
                    if (std::llabs(s.second - n) < std::llabs(best->second - n)) best = &s;
                return best->first;
            }
            case Kind::Base:
            case Kind::Deepseek41:
                return level;
            default:
                refuse_number();
        }
    }
    if (!level.is_string()) return level;
    const std::string s = level.get<std::string>();
    const auto spelled = [&](std::map<std::string, std::string> table) -> nlohmann::ordered_json {
        const auto it = table.find(s);
        return it == table.end() ? level : nlohmann::ordered_json(it->second);
    };
    switch (dialect.kind) {
        case Kind::Qwen:      // "high" and "max" are the template's xhigh
            return s == "high" || s == "max" ? nlohmann::ordered_json("xhigh") : level;
        case Kind::Qwen4:
            return spelled({{"max", "xhigh"}, {"xhigh", "xhigh"}, {"high", "high"}, {"medium", "high"}, {"low", "low"}});
        case Kind::Hy4flash:  // max is its own, every other level is high
            return s == "max" ? level : nlohmann::ordered_json("high");
        case Kind::Mistral5:
            return spelled({{"minimal", "low"}, {"low", "low"}, {"medium", "high"}, {"high", "high"},
                            {"xhigh", "max"}, {"max", "max"}});
        case Kind::Muse:
            if (s == "max" || s == "xhigh") return "xhigh";
            if (s == "none" || s == "minimal") return "low";
            return level;
        case Kind::Base:
        case Kind::Gemma4:
        case Kind::Inkling2:
        case Kind::Deepseek41:
            return level;
    }
    return level;
}

// python Dialect.template_kwargs: the template's own names for the thinking switch
// and for kept reasoning.
inline void dialect_template_kwargs(nlohmann::ordered_json & out, const ChatDialect & dialect) {
    using Kind = ChatDialect::Kind;
    const auto take = [&](const char * key) -> nlohmann::ordered_json {   // python: dict.pop
        const nlohmann::ordered_json v = out.at(key);
        out.erase(key);
        return v;
    };
    switch (dialect.kind) {
        case Kind::Qwen:
        case Kind::Qwen4:
        case Kind::Mistral5:
        case Kind::Base:
            if (out.contains("preserve_reasoning")) out["preserve_thinking"] = take("preserve_reasoning");
            break;
        case Kind::Gemma4: {
            // every level thinks: the switch is enable_thinking, on unless the request turned it
            // off (the template's own default is off); the template's bos_token opens the prompt
            if (out.contains("preserve_reasoning")) out["preserve_thinking"] = take("preserve_reasoning");
            out.erase("reasoning_effort");
            if (!out.contains("enable_thinking")) out["enable_thinking"] = true;
            if (dialect.bos_token) out["bos_token"] = dialect.bos_token;
            break;
        }
        case Kind::Hy4flash:
            // no_think is the switch's own name
            if (out.contains("enable_thinking") && out["enable_thinking"] == false) out["reasoning_effort"] = "no_think";
            out.erase("enable_thinking");
            if (out.contains("preserve_reasoning")) out["preserved_thinking"] = take("preserve_reasoning");
            break;
        case Kind::Inkling2: {
            const bool off = out.contains("enable_thinking") && out["enable_thinking"] == false;
            out.erase("enable_thinking");
            if (off) out["reasoning_effort"] = "none";
            out.erase("preserve_reasoning");    // the template keeps every message's reasoning_content
            break;
        }
        case Kind::Muse: {
            // the template has no switch that turns the reasoning off: off is its lowest strength
            const bool off = out.contains("enable_thinking") && out["enable_thinking"] == false;
            out.erase("enable_thinking");
            if (off) out["reasoning_effort"] = "low";
            out.erase("preserve_reasoning");
            break;
        }
        case Kind::Deepseek41:
            if (out.contains("preserve_reasoning")) out["drop_thinking"] = !take("preserve_reasoning").get<bool>();
            break;
    }
}

// The MSG body's kwargs as the model's template takes them (the oracle's
// Service.thinking_kwargs + template_args): the daemon rides the model's
// reasoning-effort setting in as a raw "reasoning_effort" string - the server's
// --reasoning-effort, which effort_kwargs names the level of; `minimal` is thinking
// off where the template has no such level; the dialect's effort_level spells the
// level for the template; and the dialect's own names close it.  Throws the
// oracle's refusals.
inline nlohmann::ordered_json template_kwargs(const nlohmann::ordered_json & kwargs, const ChatDialect & dialect) {
    nlohmann::ordered_json out = kwargs.is_object() ? kwargs : nlohmann::ordered_json::object();
    // Service.thinking_kwargs: the server's setting, as effort_kwargs names it (a value of
    // another shape takes the oracle's refusal)
    if (out.contains("reasoning_effort") && (!out["reasoning_effort"].is_number_integer() ||
                                              out["reasoning_effort"].is_boolean())) {
        const nlohmann::ordered_json named = effort_kwargs(out["reasoning_effort"]);
        out.erase("reasoning_effort");
        for (auto it = named.begin(); it != named.end(); ++it) out[it.key()] = it.value();
    }
    // Service.minimal_off
    if (out.contains("reasoning_effort") && out["reasoning_effort"] == "minimal" && !dialect.minimal_effort) {
        out.erase("reasoning_effort");
        out["enable_thinking"] = false;
    }
    // Service.template_args: minimal_off once more, then the dialect's effort_level
    if (out.contains("reasoning_effort") && !(out["reasoning_effort"].is_null() || out["reasoning_effort"] == ""))
        out["reasoning_effort"] = effort_level(out["reasoning_effort"], dialect);
    dialect_template_kwargs(out, dialect);
    return out;
}

// The MSG body's messages, tools and kwargs, prepared (openai_to_messages,
// normalized_tools, template_kwargs) - what the template or the encoder reads.
struct PreparedChat {
    nlohmann::ordered_json messages;
    nlohmann::ordered_json tools;     // the dialect's shape; empty when none offered
    nlohmann::ordered_json kwargs;
};

inline PreparedChat prepare_chat(const nlohmann::ordered_json & body, const ChatDialect & dialect) {
    if (!body.contains("messages") || !body["messages"].is_array())
        throw std::runtime_error("the MSG body needs a messages array");
    PreparedChat p;
    p.messages = openai_to_messages(body["messages"], dialect.late_system);
    p.tools = body.contains("tools") ? normalized_tools(body["tools"], dialect.tool_shape)
                                     : nlohmann::ordered_json::array();
    p.kwargs = template_kwargs(body.contains("kwargs") ? body["kwargs"] : nlohmann::ordered_json(), dialect);
    return p;
}

// The rendered prompt from an MSG payload: {"messages": [...], "tools": [...]?,
// "add_generation_prompt": bool?, "kwargs": {name: value}?}.  Throws on a bad
// shape or an unsupported template construct (fail-closed, the python oracle's
// messages render as given - no polyfills).  Everything dialect-specific is the
// ChatDialect's.
inline std::string render_chat(const std::string & template_src,
                               const nlohmann::ordered_json & body,
                               const ChatDialect & dialect = ChatDialect()) {
    const PreparedChat p = prepare_chat(body, dialect);

    auto tmpl = minja::Parser::parse(template_src, {
        /* .trim_blocks = */ true,
        /* .lstrip_blocks = */ true,
        /* .keep_trailing_newline = */ false,
    });
    minja::Value ctx = minja::Value::object();
    ctx.set("messages", minja::Value(p.messages));
    ctx.set("tools", !p.tools.empty() ? minja::Value(p.tools) : minja::Value(nullptr));
    ctx.set("add_generation_prompt", body.value("add_generation_prompt", true));
    for (auto it = p.kwargs.begin(); it != p.kwargs.end(); ++it) {
        if (it.value().is_string()) ctx.set(it.key(), minja::Value(it.value().get<std::string>()));
        else if (it.value().is_boolean()) ctx.set(it.key(), minja::Value(it.value().get<bool>()));
        else if (it.value().is_number_integer()) ctx.set(it.key(), minja::Value((int64_t) it.value().get<int64_t>()));
        else if (it.value().is_number()) ctx.set(it.key(), minja::Value(it.value().get<double>()));
        else if (it.value().is_null()) ctx.set(it.key(), minja::Value(nullptr));
    }
    return tmpl->render(minja::Context::make(std::move(ctx)));
}

} // namespace basalt::program::serve
