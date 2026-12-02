#pragma once
#include <cstddef>

namespace lcdchat {

constexpr std::size_t inputCapacity = 160;
void init();
bool controllerDetected();
void setStatus(const char* status, bool available);
void startReply(const char* question);
void paintReply(const char* reply, std::size_t bytes);
void finishReply(const char* error);
void updateTouch();
void tap(int x, int y, const char* source);

} // namespace lcdchat

void submit_question(const char* text, const char* source);
