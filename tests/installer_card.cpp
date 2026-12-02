#include "../xiao_ai/keyboard_interfaces/xiao_flash_psram/src/card_installer.h"
#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

int main() {
    std::string work = (std::filesystem::temp_directory_path() / "pocketgpt-card-XXXXXX").string();
    assert(mkdtemp(work.data()));
    const auto dir = std::filesystem::path(work);
    const auto target = (dir / "model.bin").string();
    const std::string payload = "abcdefghijk";
    const Asset asset{"model.bin", static_cast<unsigned>(payload.size()), "fixture"};
    uint8_t buffer[4]{};
    auto read = [](const std::string& name) {
        std::ifstream file(name);
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    };
    auto matches = [&](const char* path, const Asset&) {return read(path) == payload;};
    int chunks = 0;
    bool interrupt = true;
    auto receive = [&](unsigned offset, uint8_t* out, unsigned count) {
        ++chunks;
        if (interrupt && offset > 0) return false;
        payload.copy(reinterpret_cast<char*>(out), count, offset);
        return true;
    };
    auto install = [&] { return card_installer::store(target.c_str(), asset, buffer, sizeof(buffer), matches, receive); };
    assert(std::string(install()) == "transfer");
    assert(!std::filesystem::exists(target) && !std::filesystem::exists(target + ".pgpart"));
    std::ofstream(target + ".pgpart") << "interrupted older transfer";
    interrupt = false;
    assert(install() == nullptr && read(target) == payload);
    const auto previous = chunks;
    assert(install() == nullptr && chunks == previous);
    std::ofstream(target, std::ios::trunc) << "existing different file";
    assert(std::string(install()) == "existing-file" && read(target) == "existing different file");
    std::filesystem::remove(target);
    auto bad = [](const char*, const Asset&) { return false; };
    assert(std::string(card_installer::store(target.c_str(), asset, buffer, sizeof(buffer), bad, receive)) == "checksum");
    assert(!std::filesystem::exists(target) && !std::filesystem::exists(target + ".pgpart"));
    std::filesystem::remove_all(dir);
}
