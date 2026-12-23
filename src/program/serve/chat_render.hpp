// src/program/serve/chat_render.hpp - the MSG verb's render path (F2 of the
// daemon-serve plan): the client's messages and tools normalize the way the
// python server passed them to jinja2 (content parts flatten to text; tools
// ride as given; a missing tools entry is null), the pack's chat template
// (tokenizer/chat_template.jinja, else the compiled-in default) renders through
// minja, and the result goes down the plain GENT path (tokenize, GEN @seq).
#pragma once

#include "minja/minja.hpp"

#include <nlohmann/json.hpp>

#include <functional>
#include <map>
#include <stdexcept>
#include <string>

namespace basalt::program::serve {

// The python server's content handling: a string stays, an array of parts
// flattens to the text parts joined, null becomes an empty string.
inline std::string flatten_content(const nlohmann::json & content, std::string & err) {
    if (content.is_string()) return content.get<std::string>();
    if (content.is_null()) return {};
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

// The rendered prompt from an MSG payload: {"messages": [...], "tools": [...]?,
// "add_generation_prompt": bool?, "kwargs": {name: value}?}.  Throws on a bad
// shape or an unsupported template construct (fail-closed, the python oracle's
// messages render as given - no polyfills).
inline std::string render_chat(const std::string & template_src,
                               const nlohmann::json & body) {
    if (!body.contains("messages") || !body["messages"].is_array())
        throw std::runtime_error("the MSG body needs a messages array");

    nlohmann::ordered_json msgs = nlohmann::ordered_json::array();
    for (const auto & m : body["messages"]) {
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string())
            throw std::runtime_error("every message needs a string role");
        nlohmann::ordered_json nm;
        nm["role"] = m["role"];
        if (m.contains("content") && !m["content"].is_null()) {
            std::string err;
            auto text = flatten_content(m["content"], err);
            if (!err.empty()) throw std::runtime_error("message " + m["role"].get<std::string>() + ": " + err);
            nm["content"] = text;
        }
        if (m.contains("tool_calls") && !m["tool_calls"].is_null()) nm["tool_calls"] = m["tool_calls"];
        if (m.contains("name")) nm["name"] = m["name"];
        if (m.contains("tool_call_id")) nm["tool_call_id"] = m["tool_call_id"];
        msgs.push_back(std::move(nm));
    }

    nlohmann::ordered_json tools = nlohmann::ordered_json();
    if (body.contains("tools") && body["tools"].is_array() && !body["tools"].empty())
        tools = body["tools"];

    auto tmpl = minja::Parser::parse(template_src, {
        /* .trim_blocks = */ true,
        /* .lstrip_blocks = */ true,
        /* .keep_trailing_newline = */ false,
    });
    minja::Value ctx = minja::Value::object();
    ctx.set("messages", minja::Value(msgs));
    ctx.set("tools", tools.is_array() && !tools.empty() ? minja::Value(tools)
                                                        : minja::Value(nullptr));
    ctx.set("add_generation_prompt", body.value("add_generation_prompt", true));
    if (body.contains("kwargs") && body["kwargs"].is_object()) {
        for (auto it = body["kwargs"].begin(); it != body["kwargs"].end(); ++it) {
            if (it.value().is_string()) ctx.set(it.key(), minja::Value(it.value().get<std::string>()));
            else if (it.value().is_boolean()) ctx.set(it.key(), minja::Value(it.value().get<bool>()));
            else if (it.value().is_number_integer()) ctx.set(it.key(), minja::Value((int64_t) it.value().get<int64_t>()));
            else if (it.value().is_number()) ctx.set(it.key(), minja::Value(it.value().get<double>()));
            else if (it.value().is_null()) ctx.set(it.key(), minja::Value(nullptr));
        }
    }
    return tmpl->render(minja::Context::make(std::move(ctx)));
}

} // namespace basalt::program::serve
