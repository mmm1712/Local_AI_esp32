#pragma once
#include <cstdint>
struct MatrixSpec { unsigned location, q, s, rows, cols; };
struct Asset { const char* filename; unsigned size; const char* sha; };
struct Config { const char *name, *folder, *flashSha; unsigned vocab, depth, head, norms; Asset files[3]; const MatrixSpec* matrices; };
