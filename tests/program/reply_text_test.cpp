// tests/program/reply_text_test.cpp - the reply text's RT path (CPU only):
// decode_token (raw pieces, SPM's U+2581 back to a space) and the complete
// UTF-8 prefix that splits the deltas at sequence boundaries.
#include "basalt/program/tokenizer.hpp"
#include "basalt/program/utf8_tail.hpp"

#include <cassert>
#include <cstdio>
#include <string>

using basalt::program::Tokenizer;
using basalt::program::complete_utf8_prefix;

int main() {
    // decode_token: raw pieces (byte-BPE), specials carry their literal.
    {
        Tokenizer t;
        std::string err;
        const char* vocab =
            "{\"\\u043f\\u0440\\u0438\":0,\"\\u0432\\u0435\\u0442\":1,"
            "\"\\u043f\\u0440\\u0438\\u0432\\u0435\\u0442\":2,\"<think>\":3}";
        assert(t.load(vocab, "", "[]", err) || (std::fprintf(stderr, "load: %s\n", err.c_str()), false));
        std::string out;
        assert(t.decode_token(2, out) && out == "\xd0\xbf\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82");
        out.clear();
        assert(t.decode_token(0, out) && out == "\xd0\xbf\xd1\x80\xd0\xb8");
        out.clear();
        assert(t.decode_token(3, out) && out == "<think>");   // special: its literal
        assert(!t.decode_token(99, out));                     // outside the vocabulary
    }

    // decode_token, SPM: U+2581 spells back as a space.
    {
        Tokenizer t;
        std::string err;
        const char* vocab =
            "{\"\\u2581\\u043f\\u0440\\u0438\\u0432\\u0435\\u0442\":0,"
            "\"\\u2581\":1,\"\\u043c\\u0438\\u0440\":2}";
        assert(t.load(vocab, "", "[]", err) || (std::fprintf(stderr, "load: %s\n", err.c_str()), false));
        t.set_sentencepiece(true);
        std::string out;
        assert(t.decode_token(0, out) && out == " \xd0\xbf\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82");
        out.clear();
        assert(t.decode_token(1, out) && out == " ");
    }

    // complete_utf8_prefix: ASCII целиком; многобайтовые — только полные
    // последовательности; битый байт проходит как есть.
    assert(complete_utf8_prefix("abc") == 3);
    assert(complete_utf8_prefix("\xd0\xbf") == 2);              // п целиком
    assert(complete_utf8_prefix("\xd0") == 0);                  // хвост второй байт ждёт
    assert(complete_utf8_prefix("\xd0\xbf\xd1") == 2);          // р неполна
    assert(complete_utf8_prefix("\xd0\xbf\xd1\x80\xd0\xb2") == 4);  // в неполна
    assert(complete_utf8_prefix("\xf0\x9f\x98") == 0);          // эмодзи без хвоста
    assert(complete_utf8_prefix("\xf0\x9f\x98\x80x") == 5);     // эмодзи + ascii
    assert(complete_utf8_prefix("\x80ab") == 3);                // битый байт — не блокирует

    std::fprintf(stderr, "reply_text: все проверки прошли\n");
    return 0;
}
