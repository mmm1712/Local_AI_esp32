#pragma once

#include <cstddef>
#include <cstdint>

#ifdef SD_PROVISION_DIAGNOSTIC
#include <tinycrypt/sha256.h>

// TinyCrypt's software compressor is part of the pinned ESP-IDF libbt archive.
// These functions use scalar word operations and dedicate no device peripheral.
struct Digest {
    tc_sha256_state_struct state{};
    bool start() { return tc_sha256_init(&state) == 1; }
    bool update(const uint8_t *bytes, size_t size) { return tc_sha256_update(&state, bytes, size) == 1; }
    bool finish(uint8_t *hash) { return tc_sha256_final(hash, &state) == 1; }
};
#else
#include <mbedtls/sha256.h>

struct Digest {
    mbedtls_sha256_context state;
    Digest() { mbedtls_sha256_init(&state); }
    ~Digest() { mbedtls_sha256_free(&state); }
    bool start() { return mbedtls_sha256_starts(&state, 0) == 0; }
    bool update(const uint8_t *bytes, size_t size) { return mbedtls_sha256_update(&state, bytes, size) == 0; }
    bool finish(uint8_t *hash) { return mbedtls_sha256_finish(&state, hash) == 0; }
};
#endif
