// Builds a small self-authored disc image so the pipeline can be exercised without any game data.
#pragma once
#include "container.hpp"

struct Synthetic {
  static constexpr uint32_t kBase = 0x00100000, kTable = kBase + 0x1000, kData = kBase + 0x1100, kBss = kBase + 0x2000;
  std::vector<uint32_t> w;
  uint32_t pc() const { return kBase + uint32_t(w.size()) * 4; }
  void R(uint32_t fn, uint32_t rd, uint32_t rs, uint32_t rt, uint32_t sa = 0) { w.push_back(rs << 21 | rt << 16 | rd << 11 | sa << 6 | fn); }
  void I(uint32_t op, uint32_t rt, uint32_t rs, uint32_t im) { w.push_back(op << 26 | rs << 21 | rt << 16 | (im & 0xFFFF)); }
  void M(uint32_t fn, uint32_t sa, uint32_t rd, uint32_t rs, uint32_t rt) { w.push_back(28u << 26 | rs << 21 | rt << 16 | rd << 11 | sa << 6 | fn); }
  void F(uint32_t fn, uint32_t fd, uint32_t fs, uint32_t ft) { w.push_back(17u << 26 | 16u << 21 | ft << 16 | fs << 11 | fd << 6 | fn); }
  void C(uint32_t cop, uint32_t sub, uint32_t rt, uint32_t rd) { w.push_back(cop << 26 | sub << 21 | rt << 16 | rd << 11); }
  void nop() { w.push_back(0); }
  void li(uint32_t r, uint32_t v) { I(15, r, 0, v >> 16); I(13, r, r, v); }
  void br(uint32_t op, uint32_t rs, uint32_t rt, uint32_t target) { I(op, rt, rs, (target - pc() - 4) >> 2); }
  size_t fwd() { w.push_back(0); return w.size() - 1; }
  void fixBr(size_t at, uint32_t op, uint32_t rs, uint32_t rt) { w[at] = op << 26 | rs << 21 | rt << 16 | uint32_t(w.size() - at - 1); }
  void fixJal(size_t at, uint32_t t) { w[at] = 3u << 26 | t >> 2; }

  std::vector<uint8_t> elf() {
    // Start-up: clear bss a quadword at a time, set up the stack, call main.
    li(2, kBss); li(3, kBss + 0x400);
    uint32_t loop = pc();
    I(31, 0, 2, 0); R(43, 1, 2, 3); br(5, 1, 0, loop); I(9, 2, 2, 16);
    li(4, kBss); li(5, 0x01F00000); li(6, 0x10000); I(9, 3, 0, 0x3C); w.push_back(12);
    R(45, 29, 2, 0);
    I(9, 3, 0, 0x64); w.push_back(12);
    w.push_back(0x42000038);  // ei
    size_t jMain = fwd(); I(9, 4, 0, 0);
    li(2, 0x600DF00D); w.push_back(13);

    uint32_t fact = pc();  // recursive factorial
    I(9, 29, 29, -32); I(31, 31, 29, 0); I(63, 16, 29, 16); R(45, 16, 4, 0);
    size_t rec = fwd(); I(9, 2, 0, 1);
    size_t self = fwd(); I(9, 4, 16, -1);
    R(24, 2, 2, 16);
    fixBr(rec, 6, 16, 0);
    fixJal(self, fact);
    I(30, 31, 29, 0); I(55, 16, 29, 16); R(8, 0, 31, 0); I(9, 29, 29, 32);

    uint32_t sw = pc();  // switch through a jump table
    I(11, 1, 4, 4); size_t def = fwd(); R(0, 2, 0, 4, 2);
    I(15, 1, 0, kTable >> 16); I(9, 1, 1, kTable & 0xFFFF); R(33, 1, 1, 2); I(35, 1, 1, 0); R(8, 0, 1, 0); nop();
    uint32_t cases[4];
    for (uint32_t k = 0; k < 4; k++) { cases[k] = pc(); R(8, 0, 31, 0); I(9, 2, 0, 100 + 11 * k); }
    fixBr(def, 4, 1, 0);
    R(8, 0, 31, 0); I(9, 2, 0, -1);

    uint32_t leaf = pc();  // reached only through a function pointer
    M(8, 0, 2, 4, 5); M(8, 18, 3, 4, 5); M(9, 14, 6, 2, 3); M(41, 19, 7, 6, 4); M(41, 27, 8, 0, 6);
    M(40, 18, 9, 7, 6); M(8, 5, 10, 7, 9); M(60, 5, 11, 0, 10); M(55, 3, 12, 0, 11); M(8, 26, 13, 12, 11);
    R(41, 0, 4, 0); M(40, 27, 14, 13, 12); M(8, 3, 15, 14, 13); M(8, 2, 24, 15, 14); M(4, 0, 25, 4, 0);
    R(8, 0, 31, 0); M(9, 19, 2, 14, 24);

    uint32_t mainFn = pc();
    I(9, 29, 29, -48); I(31, 31, 29, 0); I(31, 16, 29, 16); I(31, 17, 29, 32);
    size_t cf = fwd(); I(9, 4, 0, 10);
    R(45, 16, 2, 0); R(45, 17, 0, 0);
    uint32_t l2 = pc();
    size_t cs = fwd(); R(45, 4, 17, 0);
    R(33, 16, 16, 2); I(9, 17, 17, 1); I(10, 1, 17, 6);
    br(21, 1, 0, l2); I(14, 16, 16, 0x55);  // branch-likely, delay slot nullified on exit
    li(8, kData);
    I(34, 9, 8, 6); I(38, 9, 8, 3); I(26, 10, 8, 12); I(27, 10, 8, 5); I(42, 9, 8, 38); I(46, 9, 8, 35); I(44, 10, 8, 52); I(45, 10, 8, 45);
    I(32, 11, 8, 1); I(37, 12, 8, 2); I(33, 13, 8, 4); I(39, 14, 8, 8); I(40, 11, 8, 64); I(41, 12, 8, 66);
    R(26, 0, 9, 11); R(18, 14, 0, 0); R(16, 15, 0, 0); R(27, 0, 9, 12); R(18, 24, 0, 0);
    M(24, 0, 25, 9, 10); M(32, 0, 25, 9, 11); M(16, 0, 5, 0, 0); M(18, 0, 6, 0, 0); M(1, 0, 7, 9, 10);
    R(60, 5, 0, 5, 3); R(63, 6, 0, 6, 1); R(56, 7, 0, 7, 9); R(23, 7, 11, 7); R(4, 6, 11, 6); R(7, 5, 12, 5);
    R(10, 5, 6, 0); R(11, 6, 7, 9); R(39, 7, 5, 6); R(42, 5, 6, 7); R(47, 6, 7, 5);
    li(1, 0x3FC00000); C(17, 4, 1, 1); li(1, 0xC1200000); C(17, 4, 1, 2);
    F(0, 3, 1, 2); F(3, 4, 1, 2); F(26, 0, 3, 4); F(28, 5, 1, 2); F(29, 6, 4, 4); F(4, 7, 0, 5); F(22, 8, 1, 2); F(36, 9, 5, 0);
    w.push_back(17u << 26 | 20u << 21 | 9u << 11 | 10u << 6 | 32); F(40, 11, 1, 2); F(41, 12, 1, 2); F(5, 13, 2, 0); F(7, 14, 13, 0);
    F(52, 0, 2, 1);
    w.push_back(17u << 26 | 8u << 21 | 3u << 16 | 2); I(57, 5, 8, 72); I(57, 6, 8, 76);  // bc1tl
    I(57, 7, 8, 80);
    I(15, 25, 0, leaf >> 16); I(9, 25, 25, leaf & 0xFFFF); R(45, 4, 9, 0); R(9, 31, 25, 0); R(45, 5, 10, 0);
    li(8, kData);  // the leaf overwrites $8
    I(31, 2, 8, 96); C(18, 5, 2, 4); I(62, 4, 8, 112);
    R(45, 2, 16, 0);
    I(30, 31, 29, 0); I(30, 16, 29, 16); I(30, 17, 29, 32); R(8, 0, 31, 0); I(9, 29, 29, 48);
    fixJal(jMain, mainFn); fixJal(cf, fact); fixJal(cs, sw);

    std::vector<uint8_t> img(0x1200);
    if (w.size() * 4 > kTable - kBase) fail("synthetic program too large");
    std::memcpy(img.data(), w.data(), w.size() * 4);
    std::memcpy(&img[kTable - kBase], cases, sizeof cases);
    for (uint32_t k = 0; k < 0x80; k++) img[kData - kBase + k] = uint8_t(k * 73 + 41);

    std::vector<uint8_t> e(0x1000 + img.size());
    auto p32 = [&](size_t o, uint32_t v) { std::memcpy(&e[o], &v, 4); };
    auto p16 = [&](size_t o, uint16_t v) { std::memcpy(&e[o], &v, 2); };
    std::memcpy(e.data(), "\x7f" "ELF\1\1\1", 7);
    p16(16, 2); p16(18, 8); p32(20, 1); p32(24, kBase); p32(28, 52); p32(36, 0x20924001); p16(40, 52); p16(42, 32); p16(44, 1);
    uint32_t ph[] = {1, 0x1000, kBase, kBase, uint32_t(img.size()), kBss + 0x400 - kBase, 7, 0x1000};
    std::memcpy(&e[52], ph, sizeof ph);
    std::memcpy(&e[0x1000], img.data(), img.size());
    return e;
  }

  static std::vector<uint8_t> iso(const std::vector<uint8_t>& elf) {
    std::string cnf = "BOOT2 = cdrom0:\\TEST_000.01;1\r\nVER = 1.00\r\nVMODE = PAL\r\n";
    uint32_t exeSec = uint32_t(elf.size() + 2047) / 2048, total = 24 + exeSec;
    std::vector<uint8_t> d(size_t(total) * 2048);
    auto both = [&](size_t o, uint32_t v) { for (int k = 0; k < 4; k++) d[o + k] = d[o + 7 - k] = uint8_t(v >> 8 * k); };
    size_t p = 16 * 2048;
    d[p] = 1; std::memcpy(&d[p + 1], "CD001\1", 6);
    std::memset(&d[p + 8], ' ', 64); std::memcpy(&d[p + 8], "PLAYSTATION", 11); std::memcpy(&d[p + 40], "SYNTHETIC", 9);
    both(p + 80, total); d[p + 128] = 0; d[p + 129] = 8;
    auto rec = [&](size_t o, std::string n, uint32_t lba, uint32_t size, bool dir) {
      size_t len = (33 + n.size() + 1) & ~size_t(1);
      d[o] = uint8_t(len); both(o + 2, lba); both(o + 10, size); d[o + 25] = dir ? 2 : 0; d[o + 32] = uint8_t(n.size());
      std::memcpy(&d[o + 33], n.data(), n.size());
      return o + len;
    };
    rec(p + 156, std::string(1, '\0'), 20, 2048, true);
    d[17 * 2048] = 255; std::memcpy(&d[17 * 2048 + 1], "CD001\1", 6);
    size_t o = rec(20 * 2048, std::string(1, '\0'), 20, 2048, true);
    o = rec(o, "\1", 20, 2048, true);
    o = rec(o, "SYSTEM.CNF;1", 21, uint32_t(cnf.size()), false);
    rec(o, "TEST_000.01;1", 24, uint32_t(elf.size()), false);
    std::memcpy(&d[21 * 2048], cnf.data(), cnf.size());
    std::memcpy(&d[24 * 2048], elf.data(), elf.size());
    return d;
  }

  static std::vector<uint8_t> zip(const std::vector<uint8_t>& body) {
    uLongf n = compressBound(uLong(body.size()));
    std::vector<uint8_t> z(n);
    if (compress2(z.data(), &n, body.data(), uLong(body.size()), 6) != Z_OK) fail("compression failed");
    std::vector<uint8_t> raw(z.begin() + 2, z.begin() + long(n) - 4), out;
    uint32_t crc = uint32_t(crc32(0, body.data(), uInt(body.size())));
    auto p = [&](uint32_t v, int b) { for (int k = 0; k < b; k++) out.push_back(uint8_t(v >> 8 * k)); };
    std::string nm = "synthetic.iso";
    auto meta = [&] { p(20, 2); p(0, 2); p(8, 2); p(0, 4); p(crc, 4); p(uint32_t(raw.size()), 4); p(uint32_t(body.size()), 4); p(uint32_t(nm.size()), 2); p(0, 2); };
    p(0x04034b50, 4); meta(); out.insert(out.end(), nm.begin(), nm.end()); out.insert(out.end(), raw.begin(), raw.end());
    uint32_t dir = uint32_t(out.size());
    p(0x02014b50, 4); p(20, 2); meta(); p(0, 2); p(0, 2); p(0, 2); p(0, 4); p(0, 4); out.insert(out.end(), nm.begin(), nm.end());
    uint32_t len = uint32_t(out.size()) - dir;
    p(0x06054b50, 4); p(0, 4); p(1, 2); p(1, 2); p(len, 4); p(dir, 4); p(0, 2);
    return out;
  }
};
