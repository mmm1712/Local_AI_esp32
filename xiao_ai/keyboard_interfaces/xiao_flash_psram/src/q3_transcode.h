#pragma once
#include <cstdint>

namespace q3_transcode {

inline void init(uint16_t* lookup) {
    for (unsigned key = 0; key < 4096; ++key) {
        uint16_t packed = 0;
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned digit = (key >> (3 * j)) & 7;
            const unsigned nibble = digit | ((digit & 4) << 1);
            packed |= static_cast<uint16_t>(nibble << (j * 4));
        }
        lookup[key] = packed;
    }
}

inline uint32_t packed_eight(const uint8_t* in, const uint16_t* lookup) {
    const uint32_t low = uint32_t(in[0]) | (uint32_t(in[1]) << 8);
    const uint32_t high = (uint32_t(in[2]) << 4) | (uint32_t(in[1]) >> 4);
    return uint32_t(lookup[low & 4095]) | (uint32_t(lookup[high]) << 16);
}

inline void words(const uint8_t* in, uint32_t* out, unsigned count, const uint16_t* lookup) {
    for (unsigned i = 0; i < count; ++i) {
        out[i] = packed_eight(in + 3 * i, lookup);
    }
}

}  // namespace q3_transcode
