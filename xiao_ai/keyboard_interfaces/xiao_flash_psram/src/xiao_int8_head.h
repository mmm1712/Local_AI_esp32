#pragma once
#include "int8_head.h"
#include <array>
#include <cstring>

namespace xiao_int8_head {

constexpr std::size_t kWidth = 448;
constexpr std::size_t kGroup = 64;
constexpr std::size_t kGroups = kWidth / kGroup;
constexpr std::size_t kReadAhead = 16;

struct alignas(16) Activations {
    std::int8_t values[kWidth + kReadAhead];
    float scales[kGroups];

    bool quantize(const float* input) {
        return pocketgpt_int8_head::quantize(input, kWidth, kGroup, values,
                                             sizeof(values), scales, kGroups);
    }
};

struct alignas(16) GroupScratch {
    std::int8_t values[kGroup + kReadAhead];
};

constexpr std::int8_t signed_nibble(unsigned nibble) {
    return static_cast<std::int8_t>((nibble & 8u) ? int(nibble) - 16 : int(nibble));
}

constexpr auto expanded_bytes = [] {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    std::array<std::uint16_t, 256> table{};
    for (unsigned v = 0; v < table.size(); ++v) {
        const auto low = static_cast<std::uint8_t>(signed_nibble(v & 15u));
        const auto high = static_cast<std::uint8_t>(signed_nibble(v >> 4));
        table[v] = static_cast<std::uint16_t>(low | (unsigned(high) << 8));
    }
    return table;
}();

__attribute__((always_inline)) inline void expand_byte(std::uint8_t packed, std::int8_t* output) {
    const std::uint16_t pair = expanded_bytes[packed];
    __builtin_memcpy(output, &pair, sizeof(pair));
}

inline void expand_group(const std::uint8_t* packed, GroupScratch& scratch) {
    // Emit four naturally aligned halfwords per iteration with the size-tuned XIAO compiler.
    for (std::size_t i = 0; i < kGroup / 2; i += 4) {
        std::int8_t* dst = scratch.values + 2 * i;
        expand_byte(packed[i], dst);
        expand_byte(packed[i + 1], dst + 2);
        expand_byte(packed[i + 2], dst + 4);
        expand_byte(packed[i + 3], dst + 6);
    }
}

template<pocketgpt_int8_head::Dot dot, float (*decode_half)(std::uint16_t)>
bool score_packed_row(const std::uint8_t* packed, const std::uint16_t* scales,
                      const Activations& input, GroupScratch& scratch, float& score) {
    float sum = 0;
    for (std::size_t g = 0; g < kGroups; ++g) {
        expand_group(packed + g * (kGroup / 2), scratch);
        std::int32_t value;
        if (dot(scratch.values, input.values + g * kGroup, &value, kGroup) != 0)
            return false;
        sum += (static_cast<float>(value) * input.scales[g]) * decode_half(scales[g]);
    }
    score = sum;
    return std::isfinite(score);
}

template<pocketgpt_int8_head::Dot dot>
bool score_repair_row(const std::int8_t* flash_weights, float scale,
                      const Activations& input, float& score) {
    // The archived repair blob starts four bytes into a 16-byte boundary.
    // Copying also provides the published S3 loop's final 16-byte read ahead.
    alignas(16) std::int8_t aligned[kWidth + kReadAhead]{};
    std::memcpy(aligned, flash_weights, kWidth);
    return pocketgpt_int8_head::score_row(aligned, input.values, input.scales,
                                         scale, kWidth, kGroup, &score, dot);
}

} // namespace xiao_int8_head
