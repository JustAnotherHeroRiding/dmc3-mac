// A DualShock 2 in port 1: the state the pad driver mirrors into EE memory every field, and where its buttons come from.
#pragma once
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "ee_runtime.hpp"

namespace ee {
struct PadInput { u16 buttons = 0; u8 rx = 128, ry = 128, lx = 128, ly = 128; };  // a set bit is a pressed button
constexpr const char* kButtons[16] = {"select", "l3", "r3", "start", "up", "right", "down", "left", "l2", "r2", "l1", "r1", "triangle", "circle", "cross", "square"};

// Timed input. Entries are separated by commas: FIELD:ACTION, FIELD*HOLD:ACTION or FROM-TO/EVERY*HOLD:ACTION, with fields counted
// from power-on and ACTION being buttons and stick values joined with '+', such as `300:cross` or `900*120:ly=0+square`.
struct PadScript {
  struct Step { u64 from, to, every, hold; PadInput in; u32 axes; };
  std::vector<Step> steps;
  void parse(const std::string& s) {
    size_t p = 0;
    auto bad = [&] { throw std::runtime_error("bad input script near \"" + s.substr(std::min(p, s.size()), 24) + "\""); };
    auto num = [&] { u64 v = 0; if (p >= s.size() || !std::isdigit(u8(s[p]))) bad(); while (p < s.size() && std::isdigit(u8(s[p]))) v = v * 10 + u64(s[p++] - '0'); return v; };
    auto eat = [&](char c) { if (p < s.size() && s[p] == c) { p++; return true; } return false; };
    while (p < s.size()) {
      if (eat(',') || eat(' ') || eat('\n')) continue;
      Step t{}; t.from = t.to = num(); t.every = 1; t.hold = 4;
      if (eat('-')) { t.to = num(); if (!eat('/')) bad(); t.every = num(); if (!t.every) bad(); }
      if (eat('*')) t.hold = num();
      if (!eat(':')) bad();
      do {
        std::string name; while (p < s.size() && std::isalnum(u8(s[p]))) name += s[p++];
        if (eat('=')) {
          u64 v = num(); if (v > 255) bad();
          if (name == "lx") t.in.lx = u8(v), t.axes |= 1; else if (name == "ly") t.in.ly = u8(v), t.axes |= 2;
          else if (name == "rx") t.in.rx = u8(v), t.axes |= 4; else if (name == "ry") t.in.ry = u8(v), t.axes |= 8; else bad();
          continue;
        }
        u32 b = 0; while (b < 16 && name != kButtons[b]) b++;
        if (b == 16) bad();
        t.in.buttons |= u16(1u << b);
      } while (eat('+'));
      steps.push_back(t);
    }
  }
  PadInput at(u64 field) const {
    PadInput o;
    for (auto& t : steps) {
      if (field < t.from || field >= t.to + t.hold) continue;
      u64 n = std::min((field - t.from) / t.every, (t.to - t.from) / t.every);
      if (field - t.from - n * t.every >= t.hold) continue;
      o.buttons |= t.in.buttons;
      if (t.axes & 1) o.lx = t.in.lx;
      if (t.axes & 2) o.ly = t.in.ly;
      if (t.axes & 4) o.rx = t.in.rx;
      if (t.axes & 8) o.ry = t.in.ry;
    }
    return o;
  }
};
inline std::function<PadInput(u64 field)> gPadInput;  // port 1; empty means that nothing is plugged in

// One open port as the driver sees it. Layout of the 128-byte status block follows the public descriptions of the pad library.
struct Pad {
  u32 area = 0, age = 0;  // fields since the port was opened
  u8 mode = 4, buttons = 0;  // 4 digital, 7 analogue; whether pressure values were asked for
  u8 align[6] = {255, 255, 255, 255, 255, 255}, motor[2]{};
  u32 busy = 0;           // fields until a request completes

  void fill(u8* p, const PadInput& in, u32 frame) const {
    auto word = [&](u32 at, u32 v) { std::memcpy(p + at, &v, 4); };
    std::memset(p, 0, 128);
    word(88, frame);
    if (age < 8) { p[0] = 255; p[112] = age < 4 ? 1 : 2; p[115] = 1; return; }  // looking for a controller, then identifying it
    const u16 b = u16(~in.buttons);
    const u8 id = mode == 4 ? 0x41 : buttons ? 0x79 : 0x73;
    const u32 length = 2 + (id & 15) * 2u;
    p[0] = 0; p[1] = id; p[2] = u8(b); p[3] = u8(b >> 8);
    if (mode == 7) { p[4] = in.rx; p[5] = in.ry; p[6] = in.lx; p[7] = in.ly; }
    if (id == 0x79) {
      static constexpr u8 order[12] = {5, 7, 4, 6, 12, 13, 14, 15, 10, 11, 8, 9};  // right left up down, triangle circle cross square, L1 R1 L2 R2
      for (u32 i = 0; i < 12; i++) p[8 + i] = in.buttons >> order[i] & 1 ? 255 : 0;
    }
    // Two motors: a small on/off one and a large one with a strength.
    static constexpr u8 act[8] = {1, 2, 0, 10, 1, 1, 1, 20};
    std::memcpy(p + 32, act, 8);
    static constexpr u16 modes[2] = {4, 7};
    std::memcpy(p + 80, modes, 4);
    word(96, length);
    p[100] = 0xF3; p[101] = id; p[102] = 3; p[103] = 1;  // configuration id, current id, model (DualShock 2), data ready
    p[104] = 2; p[105] = mode == 7; p[106] = 2; p[107] = 1; p[109] = 1;  // modes, current one, actuators, combinations
    p[112] = busy ? 5 : 6; p[113] = busy ? 2 : 0; p[114] = 1; p[115] = 1;  // executing or stable; request busy or complete; task
  }
};
}  // namespace ee
