// basalt/program/utf8_tail.hpp - the complete UTF-8 prefix of a byte string.
#pragma once

#include <string>

namespace basalt::program {

/// How many bytes of `s` form complete UTF-8 sequences from the start: the reply
/// text's emitter sends only those and keeps the tail for the rest (a token's
/// piece may split a sequence across windows).
inline size_t complete_utf8_prefix(const std::string& s) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = (unsigned char) s[i];
        const size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (len > 1 && i + len > n) break;   // a sequence's tail has not arrived yet
        i += len;
    }
    return i;
}

} // namespace basalt::program
