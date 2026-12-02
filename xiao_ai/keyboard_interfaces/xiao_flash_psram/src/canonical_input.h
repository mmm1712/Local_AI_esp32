#pragma once
#include <cstddef>
#include <cstring>
namespace {

bool final_is_hspace(char c) {
  return c == ' ' || c == '\t';
}

bool final_is_digit(char c) {
  return c >= '0' && c <= '9';
}

bool final_is_math_op(char c) {
  return c == '+' || c == '-' || c == '*' || c == '/';
}

bool final_is_math_span_char(char c) {
  return final_is_digit(c)
      || final_is_hspace(c)
      || c == '.'
      || final_is_math_op(c)
      || c == '('
      || c == ')';
}

bool final_append_char(
    char c,
    char* out,
    std::size_t cap,
    std::size_t* n) {
  if (!out || !n || cap == 0 || *n + 1 >= cap) return false;
  out[(*n)++] = c;
  out[*n] = '\0';
  return true;
}

bool final_replace_math_glyphs(
    const char* input,
    char* out,
    std::size_t cap) {
  if (!input || !out || cap == 0) return false;
  std::size_t n = 0;
  out[0] = '\0';

  const unsigned char* p =
      reinterpret_cast<const unsigned char*>(input);

  while (*p != 0) {

    if (p[0] == 0xC3 && p[1] == 0x97) {
      if (!final_append_char('*', out, cap, &n)) return false;
      p += 2;
      continue;
    }

    if (p[0] == 0xC3 && p[1] == 0xB7) {
      if (!final_append_char('/', out, cap, &n)) return false;
      p += 2;
      continue;
    }

    if (p[0] == 0xC2 && p[1] == 0xB7) {
      if (!final_append_char('*', out, cap, &n)) return false;
      p += 2;
      continue;
    }

    if (p[0] == 0xE2 && p[1] == 0x8B && p[2] == 0x85) {
      if (!final_append_char('*', out, cap, &n)) return false;
      p += 3;
      continue;
    }

    if (p[0] == 0xE2 && p[1] == 0x88 && p[2] == 0x92) {
      if (!final_append_char('-', out, cap, &n)) return false;
      p += 3;
      continue;
    }

    if (!final_append_char(
            static_cast<char>(*p),
            out,
            cap,
            &n)) {
      return false;
    }
    ++p;
  }

  return true;
}

bool final_canonicalize_input(
    const char* input,
    char* out,
    std::size_t cap) {
  if (!input || !out || cap == 0) return false;

  char glyphs[256] = {};
  char collapsed[256] = {};

  if (!final_replace_math_glyphs(
          input,
          glyphs,
          sizeof(glyphs))) {
    return false;
  }

  std::size_t cn = 0;
  bool pending_space = false;

  for (std::size_t i = 0; glyphs[i] != '\0'; ++i) {
    const char c = glyphs[i];

    if (final_is_hspace(c)) {
      if (cn > 0) pending_space = true;
      continue;
    }

    if (pending_space) {
      if (!final_append_char(
              ' ',
              collapsed,
              sizeof(collapsed),
              &cn)) {
        return false;
      }
      pending_space = false;
    }

    if (!final_append_char(
            c,
            collapsed,
            sizeof(collapsed),
            &cn)) {
      return false;
    }
  }

  std::size_t on = 0;
  out[0] = '\0';
  const std::size_t len = std::strlen(collapsed);

  std::size_t i = 0;
  while (i < len) {
    if (final_is_digit(collapsed[i])) {
      std::size_t j = i;
      std::size_t last_digit_plus_one = i + 1;
      bool has_operator = false;

      while (
          j < len
          && final_is_math_span_char(collapsed[j])) {
        if (final_is_digit(collapsed[j])) {
          last_digit_plus_one = j + 1;
        }
        if (final_is_math_op(collapsed[j])) {
          has_operator = true;
        }
        ++j;
      }

      if (
          has_operator
          && last_digit_plus_one > i + 1) {
        for (
            std::size_t k = i;
            k < last_digit_plus_one;
            ++k) {
          if (final_is_hspace(collapsed[k])) continue;

          if (!final_append_char(
                  collapsed[k],
                  out,
                  cap,
                  &on)) {
            return false;
          }
        }

        i = last_digit_plus_one;
        continue;
      }
    }

    if (!final_append_char(
            collapsed[i],
            out,
            cap,
            &on)) {
      return false;
    }

    ++i;
  }

  return true;
}

} // namespace
