// Image processing unit: MPEG-2 macroblock decoding, colour conversion and its bit stream input, from public descriptions of the
// unit and the ISO/IEC 13818-2 tables. Commands finish at once when their input is available and wait for more input otherwise.
#pragma once
#include <algorithm>
#include <cmath>
#include <deque>
#include <set>
#include <string>
#include <vector>

#include "ee_runtime.hpp"

namespace ee {
struct Ipu {
  // One code table: longest match by length. `value` is run << 8 | level for coefficients.
  struct Vlc {
    struct Code { u32 bits, len; s32 value; };
    std::vector<Code> list;
    std::vector<s32> look = std::vector<s32>(65536, -1);  // by the next 16 bits
    void add(u32 bits, u32 len, s32 value) {
      list.push_back({bits, len, value});
      for (u32 i = 0; i < 1u << (16 - len); i++) { s32& e = look[(bits << (16 - len)) + i]; if (e >= 0) clash = true; e = s32(list.size() - 1); }
    }
    void add(const char* s, s32 value) { u32 v = 0, n = 0; for (; s[n]; n++) v = v * 2 + u32(s[n] - '0'); add(v, n, value); }
    bool clash = false;
  };
  struct Tables { Vlc mbai, mbt[5], motion, cbp, dcY, dcC, ac[2]; };
  static constexpr s32 kEscape = 0xFFFF, kEnd = 0xFFFE;
  static const Tables& tables() {
    static const Tables t = [] {
      Tables o;
      const char* inc[] = {"1", "011", "010", "0011", "0010", "00011", "00010", "0000111", "0000110", "00001011", "00001010", "00001001", "00001000", "00000111", "00000110", "0000010111", "0000010110",
                           "0000010101", "0000010100", "0000010011", "0000010010", "00000100011", "00000100010", "00000100001", "00000100000", "00000011111", "00000011110", "00000011101", "00000011100",
                           "00000011011", "00000011010", "00000011001", "00000011000", "00000001111", "00000001000"};  // 34 is stuffing, 35 the escape
      for (int i = 0; i < 35; i++) o.mbai.add(inc[i], i + 1);
      auto type = [&](int p, std::initializer_list<std::pair<const char*, int>> l) { for (auto [s, v] : l) o.mbt[p].add(s, v); };
      // quant 16, forward 8, backward 4, pattern 2, intra 1
      type(1, {{"1", 1}, {"01", 17}});
      type(2, {{"1", 10}, {"01", 2}, {"001", 8}, {"00011", 1}, {"00010", 26}, {"00001", 18}, {"000001", 17}});
      type(3, {{"10", 12}, {"11", 14}, {"010", 4}, {"011", 6}, {"0010", 8}, {"0011", 10}, {"00011", 1}, {"00010", 30}, {"000011", 26}, {"000010", 22}, {"000001", 17}});
      type(4, {{"1", 1}});
      const char* mv[] = {"1", "01", "001", "0001", "000011", "0000101", "0000100", "0000011", "000001011", "000001010", "000001001", "0000010001", "0000010000", "0000001111", "0000001110", "0000001101", "0000001100"};
      for (int i = 0; i < 17; i++) o.motion.add(mv[i], i);
      static constexpr u8 pat[] = {60, 4, 8, 16, 32, 12, 48, 20, 40, 28, 44, 52, 56, 1, 61, 2, 62, 24, 36, 3, 63, 5, 9, 17, 33, 6, 10, 18, 34, 7, 11, 19, 35, 13, 49, 21, 41, 14, 50, 22, 42, 15, 51, 23, 43, 25, 37, 26, 38, 29, 45, 53, 57,
                                   30, 46, 54, 58, 31, 47, 55, 59, 27, 39, 0};
      static constexpr struct { u32 first, len, n; } group[] = {{7, 3, 1}, {13, 4, 4}, {19, 5, 12}, {15, 6, 4}, {23, 7, 8}, {31, 8, 28}, {7, 9, 7}};  // codes count down within a length
      u32 at = 0; for (auto& g : group) for (u32 i = 0; i < g.n; i++) o.cbp.add(g.first - i, g.len, pat[at++]);
      const char* y[] = {"100", "00", "01", "101", "110", "1110", "11110", "111110", "1111110", "11111110", "111111110", "111111111"};
      const char* c[] = {"00", "01", "10", "110", "1110", "11110", "111110", "1111110", "11111110", "111111110", "1111111110", "1111111111"};
      for (int i = 0; i < 12; i++) { o.dcY.add(y[i], i); o.dcC.add(c[i], i); }
      static constexpr u8 levels[32] = {40, 18, 5, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
      static constexpr u8 zero[111][2] = {
          {0x3, 2}, {0x4, 4}, {0x5, 5}, {0x6, 7}, {0x26, 8}, {0x21, 8}, {0xa, 10}, {0x1d, 12}, {0x18, 12}, {0x13, 12}, {0x10, 12}, {0x1a, 13}, {0x19, 13}, {0x18, 13}, {0x17, 13}, {0x1f, 14}, {0x1e, 14}, {0x1d, 14}, {0x1c, 14},
          {0x1b, 14}, {0x1a, 14}, {0x19, 14}, {0x18, 14}, {0x17, 14}, {0x16, 14}, {0x15, 14}, {0x14, 14}, {0x13, 14}, {0x12, 14}, {0x11, 14}, {0x10, 14}, {0x18, 15}, {0x17, 15}, {0x16, 15}, {0x15, 15}, {0x14, 15}, {0x13, 15},
          {0x12, 15}, {0x11, 15}, {0x10, 15}, {0x3, 3}, {0x6, 6}, {0x25, 8}, {0xc, 10}, {0x1b, 12}, {0x16, 13}, {0x15, 13}, {0x1f, 15}, {0x1e, 15}, {0x1d, 15}, {0x1c, 15}, {0x1b, 15}, {0x1a, 15}, {0x19, 15}, {0x13, 16}, {0x12, 16},
          {0x11, 16}, {0x10, 16}, {0x5, 4}, {0x4, 7}, {0xb, 10}, {0x14, 12}, {0x14, 13}, {0x7, 5}, {0x24, 8}, {0x1c, 12}, {0x13, 13}, {0x6, 5}, {0xf, 10}, {0x12, 12}, {0x7, 6}, {0x9, 10}, {0x12, 13}, {0x5, 6}, {0x1e, 12}, {0x14, 16},
          {0x4, 6}, {0x15, 12}, {0x7, 7}, {0x11, 12}, {0x5, 7}, {0x11, 13}, {0x27, 8}, {0x10, 13}, {0x23, 8}, {0x1a, 16}, {0x22, 8}, {0x19, 16}, {0x20, 8}, {0x18, 16}, {0xe, 10}, {0x17, 16}, {0xd, 10}, {0x16, 16}, {0x8, 10}, {0x15, 16},
          {0x1f, 12}, {0x1a, 12}, {0x19, 12}, {0x17, 12}, {0x16, 12}, {0x1f, 13}, {0x1e, 13}, {0x1d, 13}, {0x1c, 13}, {0x1b, 13}, {0x1f, 16}, {0x1e, 16}, {0x1d, 16}, {0x1c, 16}, {0x1b, 16}};
      static constexpr u8 one[111][2] = {
          {0x02, 2}, {0x06, 3}, {0x07, 4}, {0x1c, 5}, {0x1d, 5}, {0x05, 6}, {0x04, 6}, {0x7b, 7}, {0x7c, 7}, {0x23, 8}, {0x22, 8}, {0xfa, 8}, {0xfb, 8}, {0xfe, 8}, {0xff, 8}, {0x1f, 14}, {0x1e, 14}, {0x1d, 14}, {0x1c, 14},
          {0x1b, 14}, {0x1a, 14}, {0x19, 14}, {0x18, 14}, {0x17, 14}, {0x16, 14}, {0x15, 14}, {0x14, 14}, {0x13, 14}, {0x12, 14}, {0x11, 14}, {0x10, 14}, {0x18, 15}, {0x17, 15}, {0x16, 15}, {0x15, 15}, {0x14, 15}, {0x13, 15},
          {0x12, 15}, {0x11, 15}, {0x10, 15}, {0x02, 3}, {0x06, 5}, {0x79, 7}, {0x27, 8}, {0x20, 8}, {0x16, 13}, {0x15, 13}, {0x1f, 15}, {0x1e, 15}, {0x1d, 15}, {0x1c, 15}, {0x1b, 15}, {0x1a, 15}, {0x19, 15}, {0x13, 16}, {0x12, 16},
          {0x11, 16}, {0x10, 16}, {0x05, 5}, {0x07, 7}, {0xfc, 8}, {0x0c, 10}, {0x14, 13}, {0x07, 5}, {0x26, 8}, {0x1c, 12}, {0x13, 13}, {0x06, 6}, {0xfd, 8}, {0x12, 12}, {0x07, 6}, {0x04, 9}, {0x12, 13}, {0x06, 7}, {0x1e, 12}, {0x14, 16},
          {0x04, 7}, {0x15, 12}, {0x05, 7}, {0x11, 12}, {0x78, 7}, {0x11, 13}, {0x7a, 7}, {0x10, 13}, {0x21, 8}, {0x1a, 16}, {0x25, 8}, {0x19, 16}, {0x24, 8}, {0x18, 16}, {0x05, 9}, {0x17, 16}, {0x07, 9}, {0x16, 16}, {0x0d, 10}, {0x15, 16},
          {0x1f, 12}, {0x1a, 12}, {0x19, 12}, {0x17, 12}, {0x16, 12}, {0x1f, 13}, {0x1e, 13}, {0x1d, 13}, {0x1c, 13}, {0x1b, 13}, {0x1f, 16}, {0x1e, 16}, {0x1d, 16}, {0x1c, 16}, {0x1b, 16}};
      u32 n = 0;
      for (int run = 0; run < 32; run++) for (int l = 1; l <= levels[run]; l++, n++) { o.ac[0].add(zero[n][0], zero[n][1], run << 8 | l); o.ac[1].add(one[n][0], one[n][1], run << 8 | l); }
      for (auto& a : o.ac) a.add(1, 6, kEscape);
      o.ac[0].add(2, 2, kEnd); o.ac[1].add(6, 4, kEnd);
      return o;
    }();
    return t;
  }

  struct Fifo {  // contiguous, so that codes can be read across quadwords
    std::vector<Q> v; size_t head = 0;
    size_t size() const { return v.size() - head; }
    bool empty() const { return head == v.size(); }
    const Q* data() const { return v.data() + head; }
    void push_back(const Q& q) { if (head > 4096) { v.erase(v.begin(), v.begin() + long(head)); head = 0; } v.push_back(q); }
    void pop_front() { if (++head == v.size()) clear(); }
    void clear() { v.clear(); head = 0; }
  } in;
  std::deque<Q> out;
  u32 bp = 0, fp = 0, ctrl = 0, data = 0, top = 0;  // bit position in the first quadword; quadwords already taken from the FIFO
  u32 code = 0, left = 0;  // current command and, for the repeating ones, macroblocks to go
  bool busy = false, started = false;
  u8 iq[2][64]{};          // intra and non-intra matrices, in scan order
  u16 vq[16]{};
  u32 th0 = 0, th1 = 0;
  s32 pred[3]{};
  u32 scale = 0;
  u64 commands[16]{}, blocks = 0, errors = 0;
  bool finished = false;   // a command completed since last asked

  // Reads that need more than there is return zero, move nothing and set `under`. A code that does not exist sets `bad`. The caller
  // looks at both before it uses what it read.
  struct Bits {
    const Fifo& d; u64 pos; const u8* p = d.empty() ? nullptr : d.data()->b; u64 end = d.size() * 128; bool under = false, bad = false;
    u32 peek(u32 n) {
      if (!n) return 0;
      if (pos + n > end) { under = true; return 0; }
      if (pos / 8 + 8 <= end / 8) { u64 v; std::memcpy(&v, p + pos / 8, 8); return u32(__builtin_bswap64(v) << (pos % 8) >> (64 - n)); }
      u64 v = 0; const u64 first = pos / 8; const u32 bytes = u32((pos % 8 + n + 7) / 8);
      for (u32 i = 0; i < bytes; i++) v = v << 8 | p[first + i];
      return u32(v >> (bytes * 8 - pos % 8 - n) & (n == 32 ? 0xFFFFFFFFull : (1ull << n) - 1));
    }
    u32 get(u32 n) { const u32 v = peek(n); if (!under) pos += n; return v; }
    // Near the end of the input the missing bits read as zero for the lookup; using them sets `under`.
    u32 look() { const u64 have = end - std::min<u64>(pos, end); if (have >= 16) return peek(16); if (!have) { under = true; return 0; } return peek(u32(have)) << (16 - have); }
    bool stopped() const { return under || bad; }
  };
  static const Vlc::Code& symbol(Bits& b, const Vlc& t) {
    static constexpr Vlc::Code none{};
    const s32 e = t.look[b.look()];
    if (b.under) return none;
    if (e < 0) { b.peek(16); b.bad = !b.under; return none; }
    b.get(t.list[size_t(e)].len);
    return t.list[size_t(e)];
  }

  static constexpr u8 kZig[64] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
  static constexpr u8 kAlt[64] = {0, 8, 16, 24, 1, 9, 2, 10, 17, 25, 32, 40, 48, 56, 57, 49, 41, 33, 26, 18, 3, 11, 4, 12, 19, 27, 34, 42, 50, 58, 35, 43, 51, 59, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 52, 60, 37, 45, 53, 61, 22, 30, 7, 15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63};
  static u32 quant(u32 c, bool nonlinear) {
    static constexpr u8 t[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 104, 112};
    return nonlinear ? t[c & 31] : (c & 31) * 2;
  }
  static void idct(const s32* f, s16* o, u32 stride, s32 lo, s32 hi) {
    static const auto k = [] { std::array<double, 64> t; for (u32 x = 0; x < 8; x++) for (u32 u = 0; u < 8; u++) t[x * 8 + u] = std::cos((2 * x + 1) * u * M_PI / 16) * (u ? 0.5 : std::sqrt(0.125)); return t; }();
    double t[64]{}; u32 used = 0;  // rows with any coefficient
    for (u32 v = 0; v < 8; v++)
      for (u32 u = 0; u < 8; u++)
        if (const double c = f[v * 8 + u]; c != 0) { used |= 1u << v; for (u32 x = 0; x < 8; x++) t[v * 8 + x] += k[x * 8 + u] * c; }
    for (u32 y = 0; y < 8; y++) {
      double s[8]{};
      for (u32 v = 0; v < 8; v++) if (used >> v & 1) for (u32 x = 0; x < 8; x++) s[x] += k[y * 8 + v] * t[v * 8 + x];
      for (u32 x = 0; x < 8; x++) o[y * stride + x] = s16(std::clamp(s32(std::floor(s[x] + 0.5)), lo, hi));
    }
  }
  struct Macroblock { s16 y[256], c[2][64]; };
  // Where the decoding of a macroblock stands. The registers get their part of it only when the macroblock is complete.
  struct Work { u64 pos; u32 ctrl, scale, cbp, n; s32 pred[3]; bool field; };  // `n` blocks are done, the next one starts at `pos`
  Work held{}; Macroblock heldBlocks{}; u32 heldFor = 0; bool holding = false;  // one that ran out of input, and the control register it was decoded with

  // False when the input ends or is invalid inside the block.
  bool block(Bits& b, Work& k, bool intra, u32 comp, s16* o, u32 stride) {
    const Tables& t = tables();
    const bool mpeg1 = ctrl >> 23 & 1;
    const u8* scan = ctrl >> 20 & 1 ? kAlt : kZig; const u8* w = iq[!intra];
    s32 f[64]{}; u32 i = 0; s32 sum = 0;
    const Vlc& ac = t.ac[intra && (ctrl >> 21 & 1)];
    if (intra) {
      const u32 n = u32(symbol(b, comp ? t.dcC : t.dcY).value); s32 d = n ? s32(b.get(n)) : 0;
      if (b.stopped()) return false;
      if (n) { if (!(d >> (n - 1))) d -= (1 << n) - 1; k.pred[comp] += d; }
      f[0] = k.pred[comp] * (8 >> (ctrl >> 16 & 3)); sum = f[0]; i = 1;
    }
    for (bool first = !intra;; first = false) {
      s32 run, level;
      if (first && b.peek(1)) { b.get(1); run = 0; level = b.get(1) ? -1 : 1; }
      else {
        const s32 v = symbol(b, ac).value;
        if (b.stopped()) return false;
        if (v == kEnd) break;
        if (v == kEscape) {
          run = s32(b.get(6));
          if (mpeg1) { level = s8(b.get(8)); if (level == 0) level = s32(b.get(8)); else if (level == -128) level = s32(b.get(8)) - 256; }
          else level = s32(b.get(12) << 20) >> 20;
        } else { run = v >> 8; level = v & 255; if (b.get(1)) level = -level; }
      }
      if (b.under) return false;
      i += u32(run);
      if (i > 63) { b.bad = true; return false; }
      s32 c = intra ? level * 2 : level * 2 + (level > 0 ? 1 : -1);
      c = c * w[i] * s32(k.scale) / 32;
      if (mpeg1 && c && !(c & 1)) c -= c > 0 ? 1 : -1;
      f[scan[i]] = c = std::clamp(c, -2048, 2047); sum += c; i++;
    }
    if (!mpeg1 && !(sum & 1)) f[63] ^= 1;
    idct(f, o, stride, intra ? 0 : -256, 255);
    blocks++;
    return true;
  }
  void resetDc(Work& k) const { for (s32& p : k.pred) p = 128 << (ctrl >> 16 & 3); }
  template <class T> void push(const T* p, size_t bytes) { for (size_t i = 0; i < bytes; i += 16) { Q q; std::memcpy(&q, reinterpret_cast<const u8*>(p) + i, 16); out.push_back(q); } }

  void colour(const u8* y, const u8* cb, const u8* cr, u32* o) const {
    for (u32 v = 0; v < 16; v++) for (u32 h = 0; h < 16; h++) {
      const s32 l = 149 * std::max(0, y[v * 16 + h] - 16) >> 6, b = cb[(v >> 1) * 8 + (h >> 1)] - 128, r = cr[(v >> 1) * 8 + (h >> 1)] - 128;
      auto fix = [](s32 x) { return u32(std::clamp((x + 1) >> 1, 0, 255)); };
      const u32 R = fix(l + (204 * r >> 6)), G = fix(l + (-104 * r >> 6) + (-50 * b >> 6)), B = fix(l + (258 * b >> 6));
      const u32 a = R < th0 && G < th0 && B < th0 ? 0 : R < th1 && G < th1 && B < th1 ? 0x40 : 0x80;
      o[v * 16 + h] = R | G << 8 | B << 16 | a << 24;
    }
  }
  static void shrink(const u32* p, u16* o, bool dither) {
    static constexpr s8 d[4][4] = {{-4, 0, -3, 1}, {2, -2, 3, -1}, {-3, 1, -4, 0}, {3, -1, 2, -2}};
    for (u32 i = 0; i < 256; i++) {
      auto c = [&](u32 s) { return u32(std::clamp(s32(p[i] >> s & 255) + (dither ? d[i >> 4 & 3][i & 3] : 0), 0, 255)) >> 3; };
      o[i] = u16(c(0) | c(8) << 5 | c(16) << 10 | u32(p[i] >> 24 == 0x40) << 15);
    }
  }
  void emit(const u32* rgb, bool small, bool dither) { if (small) { u16 s[256]; shrink(rgb, s, dither); push(s, 512); } else push(rgb, 1024); }

  void commit(u64 pos) { while (pos >= 128 && !in.empty()) { in.pop_front(); pos -= 128; } bp = u32(pos); fp = std::min<u32>(2, u32(in.size())); }
  bool tail(Bits& b) { const u32 v = b.peek(32); if (!b.under) top = v; return !b.under; }  // reports the next 32 bits
  void reset() { in.clear(); out.clear(); bp = fp = ctrl = data = top = 0; busy = holding = false; th0 = th1 = 0; }
  void command(u32 v) {
    code = v; busy = true; started = holding = false; commands[v >> 28]++;
    if (v >> 28 == 0) { in.clear(); bp = v & 127; fp = 0; busy = false; finished = true; }
    else if (v >> 28 == 9) { th0 = v & 511; th1 = v >> 16 & 511; busy = false; finished = true; }
    else if (v >> 28 > 9) { errors++; busy = false; finished = true; }
  }
  void finish(u64 pos) { commit(pos); busy = false; finished = true; }

  // Commands 1 and 2. When the input ends, the blocks done so far are held for the next attempt, and nothing the game can see changes.
  bool macroblock(Bits& b) {
    const bool rgb = code >> 28 == 1, intra = rgb || code >> 27 & 1;
    Work k; Macroblock m;
    holding = holding && heldFor == ctrl;  // written while the command waited: decode again under the new settings
    auto wait = [&] { if (k.n && !(holding && held.n == k.n)) { held = k; heldBlocks = m; heldFor = ctrl; holding = true; } return false; };
    if (holding) { k = held; m = heldBlocks; b.pos = k.pos; }
    else {
      k = {b.pos, ctrl, scale, 63, 0, {pred[0], pred[1], pred[2]}, false};
      if (rgb) {
        if (!started) { b.get(code & 63); resetDc(k); k.scale = quant(code >> 16 & 31, ctrl >> 22 & 1); k.ctrl &= ~0xC000u; }
        const s32 type = symbol(b, tables().mbt[1]).value;
        if (!b.stopped()) { k.field = code >> 24 & 1 ? b.get(1) : false; if (type & 16) k.scale = quant(b.get(5), ctrl >> 22 & 1); }
      } else {
        b.get(code & 63); k.ctrl &= ~0xFF00u;
        if (code >> 26 & 1) resetDc(k);
        k.scale = quant(code >> 16 & 31, ctrl >> 22 & 1); k.field = code >> 25 & 1; m = {};
        if (!intra) k.cbp = u32(symbol(b, tables().cbp).value);
      }
      if (b.under) return false;
    }
    for (; k.n < 6 && !b.bad; k.n++) {
      k.pos = b.pos;
      if (!(k.cbp >> (5 - k.n) & 1)) continue;
      const u32 n = k.n, comp = n < 4 ? 0 : n - 3; const s32 before = k.pred[comp];
      const bool ok = n < 4 ? block(b, k, intra, 0, m.y + (n & 1) * 8 + (n >> 1) * (k.field ? 16 : 128), k.field ? 32 : 16) : block(b, k, intra, comp, m.c[n - 4], 8);
      if (ok) continue;
      if (b.bad) b.peek(32);  // reported below, so it must be there as well
      if (b.under) { k.pred[comp] = before; return wait(); }
      break;
    }
    // What follows decides how the command goes on, and is needed before anything of the macroblock may show.
    const bool whole = !b.bad; bool more = false;
    if (whole) {
      k.pos = b.pos;
      if (!intra) k.ctrl |= k.cbp << 8;
      if (b.peek(8) == 0) { if (!b.under) b.pos = (b.pos + 7) & ~7ull, k.ctrl |= 1u << 15; }
      else if (rgb) { more = symbol(b, tables().mbai).value == 1; b.bad = !more; }  // intra slices have no gaps
    }
    const u32 next = more ? top : b.peek(32);
    if (b.under) return wait();
    if (whole && rgb) {
      u8 y[256], c[2][64]; for (u32 i = 0; i < 256; i++) y[i] = u8(m.y[i]);
      for (u32 n = 0; n < 2; n++) for (u32 i = 0; i < 64; i++) c[n][i] = u8(m.c[n][i]);
      u32 p[256]; colour(y, c[0], c[1], p);
      if (code >> 25 & 1) for (u32& v : p) v ^= 0x808080;
      emit(p, code >> 27 & 1, code >> 26 & 1);
    } else if (whole) push(&m, sizeof m);
    if (b.bad) { errors++; k.ctrl |= 1u << 14; }  // not a valid code: the error flag is set and decoding stops there
    std::copy(k.pred, k.pred + 3, pred); ctrl = k.ctrl; scale = k.scale; top = next; holding = false;
    if (more) { commit(b.pos); started = true; } else finish(b.pos);
    return true;
  }
  // Advances the current command. False when it needs more input than `in` holds; nothing is consumed then.
  bool step() {
    Bits b{in, bp};
    const u32 fb = code & 63, op = code >> 28, keepCtrl = ctrl;
    const bool dither = code >> 26 & 1, small = code >> 27 & 1;
    auto done = [&] { finish(b.pos); return true; };
    auto wait = [&] { ctrl = keepCtrl; return false; };
    switch (op) {
      case 1: case 2: return macroblock(b);
      case 3: {
        b.get(fb); ctrl &= ~0xC000u;
        const u32 table = code >> 26 & 3, type = ctrl >> 24 & 7; s32 v = 0; u32 n = 1;
        if (table == 3) { if (b.get(1)) { v = b.get(1) ? 0xFFFF : 1; n = 2; } }
        else {
          const auto& s = symbol(b, table == 0 ? tables().mbai : table == 1 ? tables().mbt[type < 5 ? type : 0] : tables().motion);
          v = s.value; n = s.len;
          if (table == 2 && v) { n++; if (b.get(1)) v = -v; }
        }
        if (b.under) return wait();
        data = (u32(v) & 0xFFFF) | n << 16;  // zero for an invalid code
        if (!tail(b)) return wait();
        if (b.bad) { errors++; ctrl |= 1u << 14; }
        return done();
      }
      case 4: b.get(fb); if (!tail(b)) return false; data = top; return done();
      case 5: { b.get(fb); u8 m[64]; for (u8& x : m) x = u8(b.get(8)); if (b.under) return false; std::memcpy(iq[code >> 27 & 1], m, 64); return done(); }
      case 6: { u8 m[32]; for (u8& x : m) x = u8(b.get(8)); if (b.under) return false; std::memcpy(vq, m, 32); return done(); }
      case 7: case 8: {
        if (!started) { left = code & 0x7FF; started = true; }
        if (!left) return done();
        const u32 n = op == 7 ? 384 : 1024; u8 raw[1024];
        if (b.pos + n * 8 > b.end) return false;
        for (u32 i = 0; i < n; i += 4) { u32 v = __builtin_bswap32(b.get(32)); std::memcpy(raw + i, &v, 4); }
        u32 rgb[256];
        if (op == 7) { colour(raw, raw + 256, raw + 320, rgb); emit(rgb, small, dither); }
        else {
          std::memcpy(rgb, raw, 1024);
          if (small) emit(rgb, true, dither);
          else {  // nearest of the 16 palette colours, two pixels per byte
            u16 s[256]; shrink(rgb, s, dither); u8 o[128]{};
            for (u32 i = 0; i < 256; i++) {
              u32 best = 0, d = ~0u;
              for (u32 k = 0; k < 16; k++) { u32 e = 0; for (u32 q = 0; q < 15; q += 5) { s32 x = s32(s[i] >> q & 31) - s32(vq[k] >> q & 31); e += u32(x * x); } if (e < d) { d = e; best = k; } }
              o[i / 2] |= u8(best << (i & 1) * 4);
            }
            push(o, 128);
          }
        }
        commit(b.pos);
        if (!--left) { busy = false; finished = true; }
        return true;
      }
    }
    return done();
  }
};

// The code tables are complete and unambiguous where the standard says so, and a self-made macroblock decodes to known pixels.
inline bool ipuCheck() {
  const auto& t = Ipu::tables();
  bool ok = true;
  auto kraft = [&](const Ipu::Vlc& v) { u32 n = 0; ok &= !v.clash; for (auto& c : v.list) n += 65536u >> c.len; return n; };
  ok &= kraft(t.dcY) == 65536 && kraft(t.dcC) == 65536 && kraft(t.mbt[3]) == 65536 - 1024 && kraft(t.mbt[2]) == 65536 - 1024;
  // Table B-15 has shorter codes for ten levels and leaves their six 12-bit and four 13-bit codes of B-14 unused.
  ok &= kraft(t.cbp) == 65536 - 128 && kraft(t.ac[0]) == 65536 - 16 && kraft(t.ac[1]) == 65536 - 16 - 128 && kraft(t.mbai) < 65536 && kraft(t.motion) < 65536;
  if (!ok) std::printf("code space used: dc %u %u types %u %u pattern %u coefficients %u %u increment %u motion %u\n", kraft(t.dcY), kraft(t.dcC), kraft(t.mbt[3]), kraft(t.mbt[2]), kraft(t.cbp), kraft(t.ac[0]), kraft(t.ac[1]), kraft(t.mbai), kraft(t.motion));
  std::set<s32> patterns; for (auto& c : t.cbp.list) patterns.insert(c.value);
  ok &= patterns.size() == 64;

  std::string s;
  auto bits = [&](u32 v, u32 n) { while (n--) s += char('0' + (v >> n & 1)); };
  // Six blocks: luminance DC differences +8, 0, 0, 0 of an 8-bit prediction, one with a coefficient; chrominance unchanged.
  s += "110"; bits(8, 4); s += "10"; s += "10011010"; s += "10010"; s += "10010"; s += "0010"; s += "0010";
  s.resize((s.size() + 7) / 8 * 8, '0'); s += "00000000000000000000000100000001"; s.resize((s.size() + 255) / 128 * 128, '0');
  Ipu u;
  for (size_t i = 0; i < s.size(); i += 128) { Q q{}; for (u32 k = 0; k < 128; k++) q.b[k / 8] |= u8((s[i + k] - '0') << (7 - k % 8)); u.in.push_back(q); }
  std::fill(&u.iq[0][0], &u.iq[0][0] + 128, u8(16));
  u.command(2u << 28 | 1u << 27 | 1u << 26 | 8u << 16);
  const auto held = u.in; u.in.clear(); ok &= !u.step() && u.busy && u.out.empty(); u.in = held;  // waits without input
  ok &= u.step() && !u.busy && u.out.size() == 48 && u.top == 0x00000101 && (u.ctrl >> 15 & 1) && !u.errors;
  if (!ok) { std::printf("macroblock: output %zu next bits 0x%x flags 0x%x errors %llu\n", u.out.size(), u.top, u.ctrl, u.errors); return false; }
  auto pixel = [&](u32 at) { return s32(s16(u.out[at / 8].h[at % 8])); };
  // The coefficient is 1 * 16 * 16 * 2 / 32 = 16 at horizontal frequency 1: 16 * cos(pi / 16) / 8 * sqrt(1 / 2) * 2 = 2.8 at the left edge.
  ok &= pixel(0) == 136 && pixel(8) == 139 && pixel(15) == 133 && pixel(128) == 136 && pixel(256) == 128 && pixel(320) == 128;
  u32 rgb[256]; u8 y[256], c[64]; std::fill(y, y + 256, u8(235)); std::fill(c, c + 64, u8(128)); u.th1 = 10; u.colour(y, c, c, rgb);
  return ok && (rgb[0] & 0xFF) >= 254 && (rgb[0] >> 16 & 255) >= 254 && rgb[0] >> 24 == 0x80;
}
}  // namespace ee
