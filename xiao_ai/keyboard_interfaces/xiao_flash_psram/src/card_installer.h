#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include "layouts.h"

namespace card_installer {

// The caller supplies one of the four compiled-in paths. A retry replaces only
// its staging file. An existing final file with different contents is preserved.
template<class Matches, class Receive>
const char* store(const char* path, const Asset& asset, std::uint8_t* buffer,
                  unsigned capacity, Matches matches, Receive receive) {
    struct stat entry{};
    if (stat(path, &entry) == 0)
        return matches(path, asset) ? nullptr : "existing-file";
    if (errno != ENOENT) return "card-read";

    char temporary[160];
    const int length = std::snprintf(temporary, sizeof(temporary), "%s.pgpart", path);
    if (length < 0 || static_cast<unsigned>(length) >= sizeof(temporary)) return "path";
    const int fd = open(temporary, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return "card-open";
    const char* error = nullptr;
    for (unsigned offset = 0; offset < asset.size && !error;) {
        const unsigned count = std::min(capacity, asset.size - offset);
        if (!receive(offset, buffer, count)) { error = "transfer"; break; }
        for (unsigned done = 0; done < count;) {
            const auto written = write(fd, buffer + done, count - done);
            if (written <= 0) { error = "card-write"; break; }
            done += static_cast<unsigned>(written);
        }
        offset += count;
    }
    if (close(fd) && !error) error = "card-close";
    if (!error && !matches(temporary, asset)) error = "checksum";
    if (!error && rename(temporary, path)) error = "card-rename";
    if (error) unlink(temporary);
    return error;
}
}
