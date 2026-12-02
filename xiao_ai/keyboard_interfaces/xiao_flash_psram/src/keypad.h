#pragma once

namespace round_chat {

constexpr char key_at(int x, int y, bool numeric) {
    if (y >= 126 && y < 149 && x >= 30 && x < 210)
        return (numeric ? "1234567890" : "qwertyuiop")[(x - 30) / 18];
    if (y >= 149 && y < 171 && x >= 39 && x < 201)
        return (numeric ? "+-*/=()?!" : "asdfghjkl")[(x - 39) / 18];
    if (y >= 171 && y < 194) {
        if (x >= 175 && x < 207) return '\b';
        if (x >= 49 && x < 175) return (numeric ? ":;,.%&@" : "zxcvbnm")[(x - 49) / 18];
    }
    if (y >= 194 && y < 229 && x >= 30 && x < 202) {
        if (x < 71) return '\t';
        if (x < 94) return '?';
        if (x < 157) return ' ';
        return '\n';
    }
    return 0;
}

} // namespace round_chat
