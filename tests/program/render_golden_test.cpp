// tests/program/render_golden_test.cpp - the F2 golden harness's C++ side
// (CPU only): the default qwen35 template rendered by minja DIRECTLY
// (Parser + Context::make over the builtins) - exactly what the python
// server passes to jinja2 (messages/tools/add_generation_prompt; tools null
// when empty). The python oracle prints the same fixture; the acceptance is
// a byte-for-byte match of the two outputs. The chat_template wrapper is not
// used: its capability probes and polyfills are the python-foreign extras.
#include "minja/minja.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: render_golden_test <template-file> <messages-json-file>\n");
        return 2;
    }
    std::ifstream tf(argv[1]);
    std::stringstream ts;
    ts << tf.rdbuf();
    std::ifstream mf(argv[2]);
    std::stringstream ms;
    ms << mf.rdbuf();

    nlohmann::ordered_json fixture;
    try {
        fixture = nlohmann::ordered_json::parse(ms.str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fixture: %s\n", e.what());
        return 2;
    }

    auto tmpl = minja::Parser::parse(ts.str(), {
        /* .trim_blocks = */ true,        // python: trim_blocks=True
        /* .lstrip_blocks = */ true,      // python: lstrip_blocks=True
        /* .keep_trailing_newline = */ false,
    });
    minja::Value ctx = minja::Value::object();
    ctx.set("messages", minja::Value(fixture.at("messages")));
    const auto& tools = fixture.at("tools");
    // python: tools=fix['tools'] or None
    ctx.set("tools", tools.is_array() && !tools.empty() ? minja::Value(tools)
                                                        : minja::Value(nullptr));
    ctx.set("add_generation_prompt", fixture.value("add_generation_prompt", true));
    std::cout << tmpl->render(minja::Context::make(std::move(ctx)));
    return 0;
}
