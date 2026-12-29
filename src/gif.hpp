// Streaming GIF decoder: turns packets into GS register writes and image data, and keeps the last fields for a renderer.
#pragma once
#include <array>
#include <fstream>
#include <functional>
#include <map>

#include "ee_runtime.hpp"
#include "gs_memory.hpp"

namespace ee {
struct Gif {
  // Recent GS commands with the memory and registers they started from, enough for a renderer to redraw the last fields.
  struct Window { std::vector<u8> vram; std::array<u64, 128> regs; std::vector<u64> records; u32 fields = 0; };
  Window past, now;
  std::vector<u8> vram;  // uploads and memory copies only: pixels drawn by primitives exist in the renderer alone
  std::array<u64, 128> state{};
  gs::Transfer transfer;
  u32 loops = 0, nreg = 0, at = 0, flg = 0;
  u64 regs = 0, q = 0x3F800000, tags = 0, qwords = 0, imageQw = 0, prims = 0, kicks = 0;
  std::array<u64, 256> hist{};  // writes per register
  std::function<void(std::vector<u64>&&)> live;  // takes the records of every field as it ends, instead of the windows below
  bool capture = false, recording = false, finish = false, signal = false, label = false;
  u64 signalV = 0;

  void reg(u8 n, u64 v) {
    hist[n]++;
    if (n == 0x00) prims++;
    if (n == 0x04 || n == 0x05) kicks++;
    if (n == 0x60) { signal = true; signalV = v; }
    if (n == 0x61) finish = true;
    if (n == 0x62) label = true;
    if (!capture || n >= 128) return;
    if (recording) record(n, v);
    if (live) return;
    state[n] = v; transfer.reg(vram.data(), n, v);
  }
  void begin() { capture = recording = true; vram.resize(gs::kVram); now = {vram, state, {}, 0}; }
  // Resumes recording between two packets; asked again next field when one is still open.
  void start() { if (!loops && transfer.dir == 3) { past = {}; now = {vram, state, {}, 0}; recording = true; } }
  void record(u64 kind, u64 v) { now.records.push_back(kind); now.records.push_back(v); }
  // Ends a display field. Windows are at least 16 fields long; the last full one and the current one are kept.
  void field(const std::vector<std::pair<u32, u64>>& display, u64 parity = 0) {
    if (!capture || !recording) return;
    for (auto [n, v] : display) record(gs::kDisplay + n, v);
    record(gs::kField, 2 | parity);  // 0 in streams from before the parity was kept
    if (live) { const size_t n = now.records.size(); live(std::move(now.records)); now.records = {}; now.records.reserve(n + n / 4); return; }
    if (++now.fields >= 16 && !loops && transfer.dir == 3) { past = std::move(now); now = {vram, state, {}, 0}; }
  }
  void save(const char* path) const {
    const Window& first = past.vram.empty() ? now : past;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    auto put = [&](const void* p, size_t n) { f.write(static_cast<const char*>(p), std::streamsize(n)); };
    put(&gs::kMagic, 8); put(first.vram.data(), first.vram.size()); put(first.regs.data(), sizeof first.regs);
    put(first.records.data(), first.records.size() * 8);
    if (&first != &now) put(now.records.data(), now.records.size() * 8);
    if (!f) throw std::runtime_error("cannot write the GS command stream");
  }
  void packed(u32 d, u64 lo, u64 hi) {
    switch (d) {
      case 0: reg(0, lo & 0x7FF); break;
      case 1: reg(1, (lo & 255) | (lo >> 32 & 255) << 8 | (hi & 255) << 16 | (hi >> 32 & 255) << 24 | q << 32); break;
      case 2: q = hi & 0xFFFFFFFF; reg(2, lo); break;
      case 3: reg(3, (lo & 0x3FFF) | (lo >> 32 & 0x3FFF) << 16); break;
      case 4: reg(hi >> 47 & 1 ? 0x0C : 0x04, (lo & 0xFFFF) | (lo >> 32 & 0xFFFF) << 16 | (hi >> 4 & 0xFFFFFF) << 32 | (hi >> 36 & 255) << 56); break;
      case 5: reg(hi >> 47 & 1 ? 0x0D : 0x05, (lo & 0xFFFF) | (lo >> 32 & 0xFFFF) << 16 | hi << 32); break;
      case 10: reg(10, (hi >> 36 & 255) << 56); break;
      case 14: reg(u8(hi), lo); break;
      case 15: break;
      default: reg(u8(d), lo);
    }
  }
  void qword(u64 lo, u64 hi) {
    qwords++;
    if (!loops) {
      tags++;
      loops = lo & 0x7FFF; flg = lo >> 58 & 3; nreg = lo >> 60 ? u32(lo >> 60) : 16; regs = hi; at = 0; q = 0x3F800000;
      if (loops && flg == 0 && (lo >> 46 & 1)) reg(0, lo >> 47 & 0x7FF);
      return;
    }
    if (flg >= 2) {
      imageQw++; loops--;
      if (capture) { u64 v[2] = {lo, hi}; if (recording) { record(gs::kImage, 1); now.records.push_back(lo); now.records.push_back(hi); } if (!live) transfer.data(vram.data(), reinterpret_cast<u8*>(v), 16); }
      return;
    }
    for (int k = 0; k < (flg == 1 ? 2 : 1) && loops; k++) {
      u32 d = regs >> (4 * at) & 15;
      if (flg == 0) packed(d, lo, hi);
      else if (d < 14) reg(u8(d), k ? hi : lo);
      if (++at == nreg) { at = 0; loops--; }
    }
  }
};
}  // namespace ee
