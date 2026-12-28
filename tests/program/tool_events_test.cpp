// tests/program/tool_events_test.cpp - the F4 golden harness's C++ side (CPU only): every case of
// tests/program/tool_events_fixture.json feeds the ported parser the same deltas the python oracle saw and
// compares the events bit for bit: order, kind, text, and each call's id, name and arguments (the arguments
// as JSON objects, so only their content must agree). The fixture is regenerated from the oracle by
// tools/tool_events_golden.py.
#include "models/deepseek41/serve/reply_parser.hpp"
#include "program/serve/reply_dispatch.hpp"
#include "program/serve/gemma4_parser.hpp"
#include "models/hy4flash/serve/reply_parser.hpp"
#include "models/inkling2/serve/reply_parser.hpp"
#include "models/mistral5/serve/reply_parser.hpp"
#include "program/serve/museglimmer_parser.hpp"
#include "program/serve/output_parser.hpp"
#include "program/serve/qwen4_parser.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::program::serve;
using namespace basalt::program::serve::tcall;

namespace {

int g_failures = 0;
int g_checks = 0;
int g_skipped = 0;

bool events_equal(const nlohmann::ordered_json& want, const std::vector<tcall::Event>& got, const char* label);

/// The fixture's dialect names of a forced call as the port's reply flavors.
// The forced call's rules per dialect name: the built-ins from the dispatch, the line's dialects from
// their parsers' constants (the test drives the parser classes directly, like the oracle's classes).
tcall::ForcedDialect forced_by_name(const std::string& name) {
    if (name == "deepseek41") {
        tcall::ForcedDialect d;
        d.reasoning_close = "\n" + DeepseekParser::THINK_END;
        d.forced_call_ends_reply = true;
        d.nothink_lead = DeepseekParser::CALLS_GAP;
        d.opening = [](const std::string& n) {
            return DeepseekParser::CALLS_START + "\n" + DeepseekParser::INVOKE_START + " name=\"" +
                   (n.empty() ? std::string() : n + "\">\n");
        };
        return d;
    }
    if (name == "hy4flash") {
        tcall::ForcedDialect d;
        d.reasoning_close = Hy4Tags().think_end;
        d.call_newlines = 0;
        d.opening = [](const std::string& n) { const Hy4Tags t; return t.calls + t.call + n; };
        return d;
    }
    if (name == "inkling2") {
        tcall::ForcedDialect d;
        d.reasoning_close = Inkling2Parser::END;
        d.call_newlines = 0;
        d.thinks_in_blocks = true;
        d.opening = [](const std::string& n) {
            if (n.empty()) return Inkling2Parser::HEADER;
            return Inkling2Parser::HEADER + n + Inkling2Parser::TOOL_JSON + "{\"name\":" + dumps_text(n) +
                   ",\"args\":";
        };
        return d;
    }
    if (name == "mistral5") {
        tcall::ForcedDialect d;
        d.reasoning_close = "[/THINK]";
        d.call_newlines = 0;
        d.opening = [](const std::string& n) {
            return std::string("[TOOL_CALLS]") + (n.empty() ? std::string() : n + "[ARGS]");
        };
        return d;
    }
    if (name == "qwen35") return tcall::forced_dialect_of(tcall::ToolFlavor::Qwen35);
    if (name == "qwen4") return tcall::forced_dialect_of(tcall::ToolFlavor::Qwen4);
    if (name == "gemma4") return tcall::forced_dialect_of(tcall::ToolFlavor::Gemma4);
    if (name == "museglimmer") return tcall::forced_dialect_of(tcall::ToolFlavor::Muse);
    return tcall::forced_dialect_of(tcall::ToolFlavor::None);
}

/// Every flavor's parser behind one interface (the dialects are standalone, like the oracle's classes).
struct AnyParser {
    virtual std::vector<tcall::Event> feed(std::string_view delta, bool final_flag) = 0;
    virtual std::vector<tcall::Event> finish(bool capped) = 0;
    virtual ~AnyParser() = default;
};

template <class P>
struct ParserW : AnyParser {
    P p;
    template <class... A> explicit ParserW(A&&... a) : p(std::forward<A>(a)...) {}
    std::vector<tcall::Event> feed(std::string_view d, bool f) override {
        if constexpr (requires { p.feed(d, f); }) return p.feed(d, f);
        else return p.feed(d);
    }
    std::vector<tcall::Event> finish(bool c) override {
        if constexpr (requires { p.finish(c); }) return p.finish(c);
        else return p.finish();
    }
};

std::unique_ptr<AnyParser> make_parser(const nlohmann::ordered_json& c, bool& skipped) {
    const std::string flavor = c.at("flavor").get<std::string>();
    const bool thinking = c.at("thinking").get<bool>();
    const bool stream = c.at("stream_tools").get<bool>();
    const auto tools = c.find("tools");
    const bool have_tools = tools != c.end() && !tools->is_null();
    const nlohmann::ordered_json* tp = have_tools ? &*tools : nullptr;
    const bool ropt = c.contains("reply_opens_think") && c.at("reply_opens_think").get<bool>();
    skipped = false;
    if (flavor == "text") return std::make_unique<ParserW<tcall::OutputParser>>(thinking, tp, stream);
    if (flavor == "id") return std::make_unique<ParserW<tcall::Qwen4Parser>>(thinking, tp, stream);
    if (flavor == "gemma4") return std::make_unique<ParserW<tcall::Gemma4Parser>>(thinking, tp, stream, ropt);
    if (flavor == "deepseek41") return std::make_unique<ParserW<tcall::DeepseekParser>>(thinking, tp, stream);
    if (flavor == "hy4flash") return std::make_unique<ParserW<tcall::Hy4Parser>>(thinking, tp, stream);
    if (flavor == "inkling2") return std::make_unique<ParserW<tcall::Inkling2Parser>>(thinking, tp, stream);
    if (flavor == "mistral5") return std::make_unique<ParserW<tcall::Mistral5Parser>>(thinking, tp, stream, false);
    if (flavor == "mistral5_marked")
        return std::make_unique<ParserW<tcall::Mistral5Parser>>(thinking, tp, stream, true);
    if (flavor == "museglimmer") return std::make_unique<ParserW<tcall::GlimmerParser>>(thinking, tp, stream);
    skipped = true;
    return nullptr;
}

void run_events(const nlohmann::ordered_json& c) {
    bool skipped = false;
    auto p = make_parser(c, skipped);
    if (skipped) {
        ++g_skipped;
        return;
    }
    const std::string label = c.at("name").get<std::string>();
    std::vector<tcall::Event> got;
    try {
        for (const auto& f : c.at("feeds")) {
            auto evs = p->feed(f.get<std::string>(), false);
            got.insert(got.end(), evs.begin(), evs.end());
        }
        const bool capped = c.contains("capped") && c.at("capped").get<bool>();
        auto fin = p->finish(capped);
        got.insert(got.end(), fin.begin(), fin.end());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: exception %s\n", label.c_str(), e.what());
        ++g_failures;
        return;
    }
    if (!events_equal(c.at("events"), got, label.c_str())) ++g_failures;
}

bool events_equal(const nlohmann::ordered_json& want, const std::vector<tcall::Event>& got, const char* label) {
    if (want.size() != got.size()) {
        std::fprintf(stderr, "%s: %zu events, the oracle holds %zu\n", label, got.size(), want.size());
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        const auto& w = want[i];
        const auto& g = got[i];
        ++g_checks;
        if (w.at("kind").get<std::string>() != g.kind) {
            std::fprintf(stderr, "%s: event %zu kind %s, the oracle holds %s\n", label, i, g.kind.c_str(),
                         w.at("kind").get<std::string>().c_str());
            return false;
        }
        const auto wt = w.find("text");
        const std::string want_text = wt != w.end() && !wt->is_null() ? wt->get<std::string>() : "";
        if (want_text != g.text) {
            std::fprintf(stderr, "%s: event %zu (%s) text `%s`, the oracle holds `%s`\n", label, i, g.kind.c_str(),
                         g.text.c_str(), want_text.c_str());
            return false;
        }
        const auto wc = w.find("call");
        const bool want_call = wc != w.end() && !wc->is_null();
        if (want_call != (bool) g.call) {
            std::fprintf(stderr, "%s: event %zu (%s) call presence differs\n", label, i, g.kind.c_str());
            return false;
        }
        if (want_call) {
            ++g_checks;
            const auto& c = *wc;
            if (c.at("id").get<std::string>() != g.call->id || c.at("name").get<std::string>() != g.call->name ||
                !(c.at("arguments") == g.call->arguments)) {
                std::fprintf(stderr, "%s: event %zu (%s) call id `%s` name `%s` args `%s`, the oracle holds "
                                    "id `%s` name `%s` args `%s`\n",
                             label, i, g.kind.c_str(), g.call->id.c_str(), g.call->name.c_str(),
                             g.call->arguments.dump().c_str(), c.at("id").get<std::string>().c_str(),
                             c.at("name").get<std::string>().c_str(), c.at("arguments").dump().c_str());
                return false;
            }
        }
    }
    return true;
}

void run_probe(const nlohmann::ordered_json& c) {
    tcall::OutputParser p(false, nullptr, false);
    for (const auto& f : c.at("feeds")) p.feed(f.get<std::string>(), false);
    const bool got = tcall::ends_in_a_quote(p);
    ++g_checks;
    if (got != c.at("probe").get<bool>()) {
        std::fprintf(stderr, "probe %s: %d, the oracle holds %d\n", c.at("name").get<std::string>().c_str(),
                     got ? 1 : 0, c.at("probe").get<bool>() ? 1 : 0);
        ++g_failures;
    }
}

// tool_choice_of / forced_call: the pair results compare element-wise; parse_tool_call and properties_of
// compare their object results as JSON.
void run_primitive(const nlohmann::ordered_json& c) {
    const std::string fn = c.at("fn").get<std::string>();
    const auto& args = c.at("args");
    const bool error = c.at("error").get<bool>();
    const std::string label = c.at("name").get<std::string>();
    ++g_checks;
    std::string why;
    try {
        if (fn == "tool_choice_of") {
            const auto [kind, name] = tcall::tool_choice_of(args.at(0));
            const auto& want = c.at("expect");
            const std::string want_name = want.at(1).is_null() ? "" : want.at(1).get<std::string>();
            if (kind != want.at(0).get<std::string>() || name != want_name) why = "value";
        } else if (fn == "forced_call") {
            const auto tools = args.at(1).is_null() ? nullptr : &args.at(1);
            // a third argument names the dialect whose opening the call takes (the oracle dialects' forced_opening)
            const tcall::ForcedDialect fd = args.size() > 2 ? forced_by_name(args.at(2).get<std::string>())
                                                            : tcall::ForcedDialect{};
            const auto [offered, opening] = tcall::forced_call(args.at(0), tools, &fd.opening);
            const auto& want = c.at("expect");
            const bool want_null = want.at(0).is_null();
            if (want_null != (offered == nullptr)) why = "tools";
            else if (!want_null && !(want.at(0) == *offered)) why = "tools";
            else if (opening != (want.at(1).is_null() ? "" : want.at(1).get<std::string>())) why = "opening";
        } else if (fn == "forced_open_point") {   // [dialect, state before, state after, a tag is held, a character waits]
            const tcall::ForcedDialect fd = forced_by_name(args.at(0).get<std::string>());
            if (tcall::forced_open_point(fd, args.at(1).get<std::string>(), args.at(2).get<std::string>(),
                                         !args.at(3).get<bool>(), !args.at(4).get<bool>()) != c.at("expect").get<bool>())
                why = "value";
        } else if (fn == "forced_open_at_end") {   // [dialect, state, a tag is held, a character waits]
            const tcall::ForcedDialect fd = forced_by_name(args.at(0).get<std::string>());
            if (tcall::forced_open_at_end(fd, args.at(1).get<std::string>(), !args.at(2).get<bool>(),
                                          !args.at(3).get<bool>()) != c.at("expect").get<bool>())
                why = "value";
        } else if (fn == "forced_continuation") {   // [dialect, state, buf, header prefix, tail, opening, ended inside the thinking]
            const tcall::ForcedDialect fd = forced_by_name(args.at(0).get<std::string>());
            // what finishes a header the model left open is the Muse-Glimmer parser's own answer (message_prefix)
            tcall::GlimmerParser glimmer;
            glimmer.buf = args.at(2).get<std::string>();
            glimmer.header_prefix = args.at(3).get<std::string>();
            const tcall::ForcedContinuation k = tcall::forced_continuation(
                fd, args.at(6).get<bool>(), args.at(1).get<std::string>(), glimmer.message_prefix(),
                args.at(4).get<std::string>(), args.at(5).get<std::string>());
            nlohmann::ordered_json parts = nlohmann::ordered_json::array();
            for (const std::string& part : k.parts) parts.push_back(part);
            const auto& want = c.at("expect");   // [the pieces, how many close what was open, the opening left, the stop]
            if (!(parts == want.at(0)) || (long long) k.close_parts != want.at(1).get<long long>()) why = "value";
        } else if (fn == "hold_back") {
            std::vector<std::string> tags;
            for (const auto& t : args.at(1)) tags.push_back(t.get<std::string>());
            const size_t got = tcall::hold_back(args.at(0).get<std::string>(), tags);
            if (got != (size_t) c.at("expect").get<long long>()) why = "value";
        } else if (fn == "properties_of") {
            tcall::JsonValue tool;
            tcall::json_to_jv(args.at(0), tool);
            const tcall::Props props = tcall::properties_of(&tool);
            nlohmann::ordered_json got = nlohmann::ordered_json::object();
            for (const auto& [k, v] : props) {
                // JsonValue -> JSON for the comparison (a dump-and-parse through the small values)
                const std::string dumped = [&] {
                    std::string o;
                    if (v.type == tcall::JsonValue::Type::Null) return std::string("null");
                    if (v.type == tcall::JsonValue::Type::Bool) return v.b ? std::string("true") : std::string("false");
                    if (v.type == tcall::JsonValue::Type::Number) return v.s;
                    if (v.type == tcall::JsonValue::Type::String) return tcall::dumps_str_utf8(v.s);
                    o = v.dump();
                    return o;
                }();
                got[k] = nlohmann::ordered_json::parse(dumped);
            }
            if (!(got == c.at("expect"))) why = "value";
        } else if (fn == "parse_tool_call") {
            tcall::JsonValue schema;
            tcall::json_to_jv(args.at(1), schema);
            tcall::ToolCall call = tcall::parse_tool_call(args.at(0).get<std::string>(), &schema, "call_1");
            const auto& want = c.at("expect");
            if (call.name != want.at("name").get<std::string>() || !(call.arguments == want.at("arguments")))
                why = "value";
        } else {
            std::fprintf(stderr, "%s: unknown primitive %s\n", label.c_str(), fn.c_str());
            ++g_failures;
            return;
        }
        if (!why.empty()) {
            std::fprintf(stderr, "%s (%s): the port's answer differs from the oracle's\n", label.c_str(), why.c_str());
            ++g_failures;
        } else if (error) {
            std::fprintf(stderr, "%s: the oracle raises, the port does not\n", label.c_str());
            ++g_failures;
        }
    } catch (const std::exception& e) {
        if (!error) {
            std::fprintf(stderr, "%s: the port raises (%s), the oracle holds a value\n", label.c_str(), e.what());
            ++g_failures;
        } else if (c.contains("error_text")) {   // the refusal word for word (a case the oracle raises no ValueError for carries "")
            const std::string want = c.at("error_text").get<std::string>();
            ++g_checks;
            if (!want.empty() && want != e.what()) {
                std::fprintf(stderr, "%s: the port refuses with `%s`, the oracle with `%s`\n", label.c_str(), e.what(),
                             want.c_str());
                ++g_failures;
            }
        }
    }
}

void run_json_prefix(const nlohmann::ordered_json& c) {
    tcall::JsonPrefix jp;
    const auto& expect = c.at("expect");
    for (size_t i = 0; i < c.at("feeds").size(); ++i) {
        jp.feed(c.at("feeds").at(i).get<std::string>());
        ++g_checks;
        const auto& w = expect.at(i);
        if (jp.safe != (size_t) w.at("safe").get<long long>() || jp.closer != w.at("closer").get<std::string>() ||
            jp.state != w.at("state").get<std::string>()) {
            std::fprintf(stderr, "jp %s: after feed %zu safe %zu closer `%s` state `%s`, the oracle holds "
                                "safe %lld closer `%s` state `%s`\n",
                         c.at("name").get<std::string>().c_str(), i, jp.safe, jp.closer.c_str(), jp.state.c_str(),
                         w.at("safe").get<long long>(), w.at("closer").get<std::string>().c_str(),
                         w.at("state").get<std::string>().c_str());
            ++g_failures;
            return;
        }
    }
}

void run_json_call(const nlohmann::ordered_json& c) {
    tcall::JsonCall jc(c.at("given_name").get<std::string>(), c.at("args_key").get<std::string>(),
                       c.at("stream_tools").get<bool>(), "call_1");
    std::vector<tcall::Event> got;
    for (const auto& f : c.at("feeds")) jc.add(f.get<std::string>(), got);
    if (c.at("end_mode").get<std::string>() == "end") jc.end(got);
    else jc.cut_off(got);
    if (!events_equal(c.at("events"), got, c.at("name").get<std::string>().c_str())) ++g_failures;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: tool_events_test <fixture.json>\n");
        return 2;
    }
    std::ifstream f(argv[1]);
    std::stringstream ss;
    ss << f.rdbuf();
    nlohmann::ordered_json fixture;
    try {
        fixture = nlohmann::ordered_json::parse(ss.str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fixture: %s\n", e.what());
        return 2;
    }
    for (const auto& c : fixture.at("cases")) {
        const std::string kind = c.at("kind").get<std::string>();
        if (kind == "events") run_events(c);
        else if (kind == "probe") run_probe(c);
        else if (kind == "primitive") run_primitive(c);
        else if (kind == "json_prefix") run_json_prefix(c);
        else if (kind == "json_call") run_json_call(c);
    }
    std::printf("tool_events: %d checks, %d failures, %d skipped\n", g_checks, g_failures, g_skipped);
    return g_failures == 0 ? 0 : 1;
}
