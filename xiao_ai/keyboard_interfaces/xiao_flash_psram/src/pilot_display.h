#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pilot {
constexpr int kCols = 25;
constexpr int kRows = 5;
struct Frame { char row[kRows][kCols+1]; };

// The original GLCD font contains printable ASCII. Map typographical punctuation, give
// other complete code points one cell, and never send partial or invalid UTF-8 to TFT.
inline std::size_t screenText(const char* data, std::size_t bytes, char* out, std::size_t cap) {
    if (!cap) return 0;
    std::size_t written = 0;
    for (std::size_t i = 0; i < bytes && written + 1 < cap;) {
        const unsigned lead = std::uint8_t(data[i++]);
        unsigned cp = lead, extra = 0;
        if (lead >= 128) {
            if (lead >= 194 && lead <= 223) { extra = 1; cp = lead & 31; }
            else if (lead >= 224 && lead <= 239) { extra = 2; cp = lead & 15; }
            else if (lead >= 240 && lead <= 244) { extra = 3; cp = lead & 7; }
            else continue;
            const unsigned needed = extra;
            while (extra && i < bytes && (std::uint8_t(data[i]) & 192) == 128) {
                cp = (cp << 6) | (std::uint8_t(data[i++]) & 63);
                --extra;
            }
            if (extra || (needed == 2 && cp < 0x800) || (needed == 3 && cp < 0x10000)
                || (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff) continue;
        }
        char cell;
        if (cp == 9 || cp == 10 || cp == 13 || cp == 160) cell = ' ';
        else if (cp >= 32 && cp < 127) cell = char(cp);
        else if (cp < 160 || cp == 0x200b || cp == 0x200c || cp == 0x200d ||
                 cp == 0xfe0e || cp == 0xfe0f || cp == 0xfeff) continue;
        else if (cp == 0x2018 || cp == 0x2019) cell = '\'';
        else if (cp == 0x201c || cp == 0x201d) cell = '"';
        else if (cp == 0x2013 || cp == 0x2014) cell = '-';
        else if (cp == 0x2026) cell = '.';
        else cell = '?';
        if (cell == ' ' && (!written || out[written-1] == ' ')) continue;
        out[written++] = cell;
    }
    out[written] = 0;
    return written;
}

inline bool wordChar(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

struct WordClock {
    std::uint32_t firstGlyphUs{}, firstWordUs{}, confirmedUs{}, lastLetterUs{};
    std::size_t letters{};
    // A later token may complete or extend the first word. Retain the instant that
    // its last letter physically appeared, then confirm with a delimiter or stop.
    void painted(const char* text, bool final, std::uint32_t elapsed) {
        if (*text && !firstGlyphUs) firstGlyphUs = elapsed;
        if (firstWordUs) return;
        const char* p = text;
        while (*p && !wordChar(*p)) ++p;
        const char* start = p;
        while (wordChar(*p)) {
            ++p;
            if ((*p == '\'' || *p == '-') && wordChar(p[1])) ++p;
        }
        const std::size_t length = std::size_t(p - start);
        if (!length) return;
        if (length != letters) { letters = length; lastLetterUs = elapsed; }
        const bool pendingJoin = (*p == '\'' || *p == '-') && !p[1];
        if (final || (*p && !pendingJoin)) {
            firstWordUs = lastLetterUs;
            confirmedUs = elapsed;
        }
    }
};

// Keep the first row and the four newest wrapped rows when a reply outgrows the pane.
inline void layoutReply(const char* text, Frame& frame) {
    frame = {};
    char line[kCols+1] = "AI: ";
    int used = 4, rows = 0;
    auto flush = [&](int count) {
        if (rows == kRows) {
            std::memmove(frame.row[1], frame.row[2], (kRows-2)*sizeof(frame.row[0]));
            --rows;
        }
        std::memcpy(frame.row[rows], line, count);
        frame.row[rows++][count] = 0;
    };
    while (*text) {
        if (used == kCols) {
            int split = used;
            if (*text != ' ') {
                while (split > 0 && line[split-1] != ' ') --split;
                if (!split || (rows == 0 && split == 4)) split = used;
            }
            int end = split;
            while (end && line[end-1] == ' ') --end;
            flush(end);
            used -= split;
            std::memmove(line, line+split, used);
        }
        const char c = *text++;
        if (c != ' ' || used) line[used++] = c;
    }
    while (used && line[used-1] == ' ') --used;
    if (used) flush(used);
}
}
