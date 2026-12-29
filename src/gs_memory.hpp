// GS local memory: pixel addressing for every storage format, host-to-local and local-to-local transfers, and the command
// stream file handed from the game run to the Metal renderer.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace gs {
constexpr uint32_t kVram = 4u << 20;  // the Metal shader repeats the address function below; the renderer's self-check compares them
enum Psm : uint32_t { C32 = 0, C24 = 1, C16 = 2, C16S = 10, T8 = 19, T4 = 20, T8H = 27, T4HL = 36, T4HH = 44, Z32 = 48, Z24 = 49, Z16 = 50, Z16S = 58 };

inline bool known(uint32_t psm) {
  switch (psm) {
    case C32: case C24: case C16: case C16S: case T8: case T4: case T8H: case T4HL: case T4HH: case Z32: case Z24: case Z16: case Z16S: return true;
    default: return false;
  }
}
inline uint32_t bits(uint32_t psm) {
  switch (psm) {
    case C32: case Z32: return 32;
    case C24: case Z24: return 24;
    case C16: case C16S: case Z16: case Z16S: return 16;
    case T8: case T8H: return 8;
    case T4: case T4HL: case T4HH: return 4;
  }
  throw std::runtime_error("unknown GS pixel format " + std::to_string(psm));
}

// Block order inside a page. The 32-bit layout interleaves x and y bits; the depth formats swap page halves (xor 24).
inline uint32_t block32(uint32_t x, uint32_t y) { return (x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2 | (x & 4) << 2; }
inline uint32_t block16(uint32_t x, uint32_t y) { return (y & 1) | (x & 1) << 1 | (y & 2) << 1 | (x & 2) << 2 | (y & 4) << 2; }
inline uint32_t block16s(uint32_t x, uint32_t y) { return (y & 1) | (x & 1) << 1 | (y & 4) | (y & 2) << 2 | (x & 2) << 3; }

// Address of a pixel in units of its own size: words, halfwords, bytes or nibbles. `bp` counts 256-byte blocks, `bw` 64 pixels.
inline uint32_t address(uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y) {
  switch (psm) {
    case C32: case C24: case T8H: case T4HL: case T4HH: case Z32: case Z24: {
      uint32_t b = block32(x >> 3 & 7, y >> 3 & 3) ^ (psm >= Z32 ? 24 : 0);
      uint32_t base = bp + ((y >> 5) * bw + (x >> 6)) * 32 + b;
      return (base * 64 + ((y & 7) >> 1) * 16 + (y & 1) * 2 + (x & 1) + (x >> 1 & 3) * 4) & (kVram / 4 - 1);
    }
    case C16: case C16S: case Z16: case Z16S: {
      uint32_t b = (psm == C16 || psm == Z16 ? block16(x >> 4 & 3, y >> 3 & 7) : block16s(x >> 4 & 3, y >> 3 & 7)) ^ (psm >= Z32 ? 24 : 0);
      uint32_t base = bp + ((y >> 6) * bw + (x >> 6)) * 32 + b;
      return (base * 128 + ((y & 7) >> 1) * 32 + (y & 1) * 4 + (x & 1) * 2 + (x >> 1 & 3) * 8 + (x >> 3 & 1)) & (kVram / 2 - 1);
    }
    case T8: {
      uint32_t base = bp + ((y >> 6) * (bw >> 1) + (x >> 7)) * 32 + block32(x >> 4 & 7, y >> 4 & 3);
      uint32_t c = y >> 2 & 3, r = y & 3, s = x ^ ((r >> 1 ^ (c & 1)) << 2);
      return (base * 256 + c * 64 + (r & 1) * 8 + (r >> 1) + (x & 1) * 4 + (s >> 1 & 3) * 16 + (x >> 3 & 1) * 2) & (kVram - 1);
    }
    case T4: {
      uint32_t base = bp + ((y >> 7) * (bw >> 1) + (x >> 7)) * 32 + block16(x >> 5 & 3, y >> 4 & 7);
      uint32_t c = y >> 2 & 3, r = y & 3, s = x ^ ((r >> 1 ^ (c & 1)) << 2);
      return (base * 512 + c * 128 + (r & 1) * 16 + (r >> 1) + (x & 1) * 8 + (s >> 1 & 3) * 32 + (x >> 3 & 1) * 2 + (x >> 4 & 1) * 4) & (kVram * 2 - 1);
    }
  }
  throw std::runtime_error("unknown GS pixel format " + std::to_string(psm));
}
inline uint32_t read(const uint8_t* m, uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y) {
  uint32_t a = address(psm, bp, bw, x, y), v = 0;
  switch (bits(psm)) {
    case 32: std::memcpy(&v, m + a * 4, 4); return v;
    case 24: std::memcpy(&v, m + a * 4, 3); return v;
    case 16: std::memcpy(&v, m + a * 2, 2); return v;
    case 8: return psm == T8 ? m[a] : m[a * 4 + 3];
  }
  return psm == T4 ? m[a >> 1] >> ((a & 1) * 4) & 15 : m[a * 4 + 3] >> (psm == T4HH ? 4 : 0) & 15;
}
inline void write(uint8_t* m, uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y, uint32_t v) {
  uint32_t a = address(psm, bp, bw, x, y);
  switch (bits(psm)) {
    case 32: std::memcpy(m + a * 4, &v, 4); return;
    case 24: std::memcpy(m + a * 4, &v, 3); return;
    case 16: std::memcpy(m + a * 2, &v, 2); return;
    case 8: m[psm == T8 ? a : a * 4 + 3] = uint8_t(v); return;
  }
  uint8_t& b = psm == T4 ? m[a >> 1] : m[a * 4 + 3];
  uint32_t s = psm == T4 ? (a & 1) * 4 : psm == T4HH ? 4 : 0;
  b = uint8_t((b & ~(15u << s)) | (v & 15) << s);
}

// The transfer engine. Registers 0x50 to 0x53 describe a transfer; image data then arrives as a bit stream.
struct Transfer {
  uint64_t buf = 0, pos = 0, size = 0, acc = 0;
  uint32_t dir = 3, x = 0, y = 0, have = 0;
  uint64_t pixels = 0, copies = 0, unsupported = 0;

  // True when register `n` belongs to the engine.
  bool reg(uint8_t* m, uint32_t n, uint64_t v) {
    if (n == 0x50) buf = v; else if (n == 0x51) pos = v; else if (n == 0x52) size = v;
    else if (n == 0x53) {
      dir = v & 3; x = y = have = 0; acc = 0;
      if (dir == 2) copy(m);
      if (dir == 1) unsupported++;  // local to host: nothing reads it back here
    } else return false;
    return true;
  }
  void data(uint8_t* m, const uint8_t* p, size_t n) {
    const uint32_t psm = buf >> 56 & 63, bp = buf >> 32 & 0x3FFF, bw = buf >> 48 & 63, w = size & 0xFFF, h = size >> 32 & 0xFFF;
    if (dir != 0 || !w || !h) return;
    const uint32_t b = bits(psm), dx = pos >> 32 & 0x7FF, dy = pos >> 48 & 0x7FF;
    // A whole, aligned transfer word stays in the same swizzled block. Compute
    // the row address once. T8 exchanges the two groups of four on alternate row pairs.
    if (n == 16 && !have && y < h) {
      const uint32_t px = (dx + x) & 2047, py = (dy + y) & 2047;
      uint32_t count;
      if (psm == T8 && !(px & 15) && x + 16 <= w) {
        const uint32_t a = address(T8, bp, bw, px, py);
        for (uint32_t i = 0; i < 8; i++) {
          const uint32_t dst = a ^ ((i & 1) * 4 + (i >> 1) * 16);
          m[dst] = p[i];
          m[dst + 2] = p[i + 8];
        }
        count = 16;
      } else if (psm == C32 && !(px & 3) && x + 4 <= w) {
        const uint32_t a = address(C32, bp, bw, px, py);
        std::memcpy(m + a * 4, p, 8);
        std::memcpy(m + (a + 4) * 4, p + 8, 8);
        count = 4;
      } else count = 0;
      if (count) {
        pixels += count;
        x += count;
        if (x == w) { x = 0; if (++y == h) dir = 3; }
        return;
      }
    }
    for (size_t i = 0; i < n && y < h; i++) {
      acc |= uint64_t(p[i]) << have; have += 8;
      while (have >= b && y < h) {
        write(m, psm, bp, bw, (dx + x) & 2047, (dy + y) & 2047, uint32_t(acc & ((1ull << b) - 1)));
        acc >>= b; have -= b; pixels++;
        if (++x == w) { x = 0; y++; }
      }
    }
    if (y >= h) dir = 3;
  }
  void copy(uint8_t* m) {
    const uint32_t sp = buf >> 24 & 63, dp = buf >> 56 & 63, sb = buf & 0x3FFF, db = buf >> 32 & 0x3FFF, sw = buf >> 16 & 63, dw = buf >> 48 & 63;
    const uint32_t w = size & 0xFFF, h = size >> 32 & 0xFFF, order = pos >> 59 & 3;
    for (uint32_t j = 0; j < h; j++) for (uint32_t i = 0; i < w; i++) {
      uint32_t a = order & 2 ? w - 1 - i : i, b = order & 1 ? h - 1 - j : j;
      uint32_t v = read(m, sp, sb, sw, ((pos & 0x7FF) + a) & 2047, ((pos >> 16 & 0x7FF) + b) & 2047);
      write(m, dp, db, dw, ((pos >> 32 & 0x7FF) + a) & 2047, ((pos >> 48 & 0x7FF) + b) & 2047, v);
    }
    copies++; dir = 3;
  }
};

// Command stream file: magic, 4 MB of local memory, 128 register values, then 16-byte records {kind, value}. A kind below 0x80
// is a register write; image data and field boundaries follow the numbers below.
constexpr uint64_t kMagic = 0x3153474D41523343ull, kImage = 0x100, kField = 0x200, kDisplay = 0x300;  // kDisplay + n: privileged register n
}  // namespace gs
