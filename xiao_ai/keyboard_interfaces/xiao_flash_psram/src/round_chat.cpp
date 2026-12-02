#include <cstdio>
#include "round_chat.h"
#include "keypad.h"
#include "pilot_display.h"
#include <Arduino.h>
#include <TFT_eSPI.h>

namespace lcdchat {
static TFT_eSPI tft;
static bool numericKeyboard = false;
static bool ready = false;
static bool touchReady = false;

constexpr int SDA_PIN = D4;
constexpr int SCL_PIN = D5;
constexpr int TOUCH_INT_PIN = D7;
constexpr int BACKLIGHT_PIN = D6;
constexpr std::uint8_t TOUCH_ADDR = 0x2E;

constexpr std::uint16_t BG = TFT_BLACK;
constexpr std::uint16_t FG = TFT_WHITE;
constexpr std::uint16_t DIM = 0x8410;
constexpr std::uint16_t USER = 0xFD9F;
constexpr std::uint16_t ReplyColor = 0x7DFF;
constexpr std::uint16_t THINK = 0xB7FF;
constexpr std::uint16_t ACCENT = 0xA81F;
constexpr std::uint16_t ERR = TFT_RED;

char input[inputCapacity] = {};
std::size_t input_len = 0;
char last_user[inputCapacity] = {};
char last_reply[512] = {};
bool thinking = false;
bool last_ok = true;
bool touch_down = false;
std::uint32_t last_touch_ms = 0;

inline void i2cDelay() { delayMicroseconds(2); }
inline void sdaLow() { pinMode(SDA_PIN, OUTPUT); digitalWrite(SDA_PIN, LOW); }
inline void sclLow() { pinMode(SCL_PIN, OUTPUT); digitalWrite(SCL_PIN, LOW); }
inline void sdaRelease() { pinMode(SDA_PIN, INPUT_PULLUP); }
inline void sclRelease() { pinMode(SCL_PIN, INPUT_PULLUP); }

void i2cStart() {
    sdaRelease(); sclRelease(); i2cDelay();
    sdaLow(); i2cDelay();
    sclLow();
}

void i2cStop() {
    sdaLow(); i2cDelay();
    sclRelease(); i2cDelay();
    sdaRelease(); i2cDelay();
}

bool i2cWriteByte(std::uint8_t v) {
    for (int i = 7; i >= 0; --i) {
        if (v & (1u << i)) sdaRelease(); else sdaLow();
        i2cDelay();
        sclRelease(); i2cDelay();
        sclLow();
    }
    sdaRelease(); i2cDelay();
    sclRelease(); i2cDelay();
    const bool ack = digitalRead(SDA_PIN) == LOW;
    sclLow();
    return ack;
}

std::uint8_t i2cReadByte(bool ack) {
    std::uint8_t v = 0;
    sdaRelease();
    for (int i = 7; i >= 0; --i) {
        sclRelease(); i2cDelay();
        if (digitalRead(SDA_PIN)) v |= (1u << i);
        sclLow(); i2cDelay();
    }
    if (ack) sdaLow(); else sdaRelease();
    sclRelease(); i2cDelay();
    sclLow(); i2cDelay();
    sdaRelease();
    return v;
}

static bool touchPacket(std::uint8_t (&d)[5]) {
    i2cStart();
    if (!i2cWriteByte((TOUCH_ADDR << 1) | 1u)) {
        i2cStop();
        return false;
    }
    for (int i = 0; i < 5; ++i) d[i] = i2cReadByte(i != 4);
    i2cStop();

    return true;
}

static bool readTouch(std::uint8_t* x, std::uint8_t* y) {
    std::uint8_t d[5] = {};
    if (digitalRead(TOUCH_INT_PIN) != LOW || !touchPacket(d) || d[0] != 0x01) return false;
    *x = d[2];
    *y = d[4];
    return true;
}

void textAt(int x, int y, const char* s, std::uint16_t c = FG) {
    tft.setTextColor(c, BG);
    tft.setCursor(x, y);
    tft.print(s);
}

int wrapped(const char* prefix, const char* s, int y, int max_lines, std::uint16_t c) {
    constexpr int N = 25;
    char line[N + 1];
    int n = 0, lines = 0;

    if (prefix) {
        while (*prefix && n < N) line[n++] = *prefix++;
    }

    while (s && *s && lines < max_lines) {
        char ch = *s++;
        if (ch == '\r') continue;

        if (ch == '\n') {
            if (n) {
                line[n] = 0;
                tft.fillRect(44, y, 152, 9, BG);
                textAt(44, y, line, c);
                y += 9; ++lines; n = 0;
            }
            continue;
        }

        if (n == N) {

            int cut = -1;
            for (int i = N - 1; i > 0; --i) {
                if (line[i] == ' ') { cut = i; break; }
            }

            if (cut > 0) {
                line[cut] = 0;
                tft.fillRect(44, y, 152, 9, BG);
                textAt(44, y, line, c);
                y += 9; ++lines;

                int j = 0;
                for (int i = cut + 1; i < n; ++i) line[j++] = line[i];
                n = j;
            } else {
                line[n] = 0;
                tft.fillRect(44, y, 152, 9, BG);
                textAt(44, y, line, c);
                y += 9; ++lines; n = 0;
            }

            if (lines >= max_lines) break;
        }

        if (n == 0 && ch == ' ') continue;
        line[n++] = ch;
    }

    if (n && lines < max_lines) {
        line[n] = 0;
        tft.fillRect(44, y, 152, 9, BG);
        textAt(44, y, line, c);
        y += 9;
    }
    return y;
}

int reply_y = 0;
void drawConversation() {

    tft.fillRect(42, 18, 156, 78, BG);
    int y = 30;

    if (last_user[0]) {
        y = wrapped("You: ", last_user, y, 2, USER);
        y += 3;
    }

    reply_y = y;
    if (thinking) wrapped(pilot::kReplyPrefix, "thinking...", y, 4, THINK);
    else if (!last_ok) wrapped("", last_reply, y, 4, ERR);
    else if (last_reply[0]) wrapped(pilot::kReplyPrefix, last_reply, y, 5, ReplyColor);
    else textAt(84, 55, "say hi :)", DIM);
}

void drawInput() {

    tft.fillRect(38, 96, 164, 25, 0x2104);
    tft.fillRect(44, 121, 152, 1, ACCENT);
    const char* shown = input;
    constexpr std::size_t V = 24;
    if (input_len > V) shown += input_len - V;
    textAt(47, 105, input_len ? shown : "type a message...", input_len ? FG : DIM);
}

void drawKeyboard() {

    tft.fillRect(18, 127, 204, 99, BG);
    textAt(36, 132, numericKeyboard ? "1  2  3  4  5  6  7  8  9  0" : "q  w  e  r  t  y  u  i  o  p", FG);
    textAt(45, 154, numericKeyboard ? "+  -  *  /  =  (  )  ?  !" : "a  s  d  f  g  h  j  k  l", FG);
    textAt(55, 176, numericKeyboard ? ":  ;  ,  .  %  &  @   <" : "z  x  c  v  b  n  m   <", FG);

    tft.fillRect(34, 197, 172, 1, ACCENT);
    textAt(43, 204, numericKeyboard ? "ABC  ?     SPACE     GO" : "123  ?     SPACE     GO", THINK);
}

void drawAll() {
    tft.fillRect(0, 0, 240, 240, BG);
    tft.setTextSize(1);

    drawConversation();
    drawInput();
    drawKeyboard();
}

void clearInput() {
    input_len = 0;
    input[0] = 0;
    drawInput();
}

static void appendChar(char c) {
    if (input_len + 1 >= sizeof(input)) return;
    input[input_len++] = c;
    input[input_len] = 0;
    drawInput();
}

static void backspace() {
    if (!input_len) return;
    input[--input_len] = 0;
    drawInput();
}

void init() {
    pinMode(BACKLIGHT_PIN, OUTPUT);
    digitalWrite(BACKLIGHT_PIN, HIGH);
    pinMode(TOUCH_INT_PIN, INPUT_PULLUP);
    sdaRelease();
    sclRelease();
    tft.init();
    tft.setRotation(0);
    tft.setTextWrap(false);
    std::uint8_t packet[5]{};
    touchReady = touchPacket(packet);
    drawAll();
}

bool controllerDetected() { return touchReady; }

void setStatus(const char* status, bool available) {
    ready = available;
    last_ok = available;
    std::snprintf(last_reply, sizeof(last_reply), "%s", status);
    drawConversation();
}

void startReply(const char* question) {
    std::snprintf(last_user, sizeof(last_user), "%s", question);
    thinking = last_ok = true;
    last_reply[0] = 0;
    drawConversation();
    clearInput();
}

void paintReply(const char* reply, std::size_t bytes) {
    char visible[sizeof(last_reply)]{};
    pilot::screenText(reply, bytes, visible, sizeof(visible));
    if (!*visible || std::strcmp(visible, last_reply) == 0) return;
    std::strcpy(last_reply, visible);
    pilot::Frame frame{};
    pilot::layoutReply(visible, frame);
    tft.startWrite();
    tft.fillRect(42, reply_y, 156, 45, BG);
    for (int i = 0; i < pilot::kRows; ++i)
        if (*frame.row[i]) textAt(44, reply_y + 9*i, frame.row[i], ReplyColor);
    tft.endWrite();
}

void finishReply(const char* error) {
    thinking = false;
    last_ok = !error;
    if (error) {
        std::snprintf(last_reply, sizeof(last_reply), "%s", error);
        drawConversation();
    } else if (!last_reply[0]) {
        tft.fillRect(42, reply_y, 156, 45, BG);
    }
}

void tap(int x, int y, const char* source) {
    if (!ready || thinking) return;
    const char key = round_chat::key_at(x, y, numericKeyboard);
    if (key == '\n') {
        if (!input_len) return;
        char question[inputCapacity];
        std::memcpy(question, input, input_len + 1);
        submit_question(question, source);
    } else if (key == '\t') {
        numericKeyboard = !numericKeyboard;
        drawKeyboard();
    } else if (key == '\b') {
        backspace();
    } else if (key) {
        appendChar(key);
    }
}

void updateTouch() {
    std::uint8_t x = 0, y = 0;
    const bool down = readTouch(&x, &y);
    if (down && !touch_down && millis() - last_touch_ms >= 120) {
        touchReady = true;
        last_touch_ms = millis();
        tap(x, y, "touch");
    }
    touch_down = down;
}

}
