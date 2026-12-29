// The sound chip: two cores of 24 ADPCM voices with envelopes, volume sweeps, noise, pitch modulation, reverb and a streamed input,
// at 48000 frames a second. Written from public hardware descriptions. Addresses count 16-bit words.
// Not modelled: the areas in which the chip records its own output, and the digital output's settings.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <vector>

#include "ee_runtime.hpp"

namespace ee {
struct Spu2 {
  static constexpr u32 kWords = 1u << 20;
  // Envelope arithmetic shared by voices and volume sweeps: a level moves by a step every so many frames.
  struct Ramp {
    s32 level = 0; u32 wait = 0;
    void move(bool exponential, bool down, u32 rate) {  // rate: shift << 2 | step
      if (rate >= 0x7F) return;
      const u32 shift = rate >> 2; s32 step = down ? -8 + s32(rate & 3) : 7 - s32(rate & 3);
      u32 frames = shift > 11 ? 1u << (shift - 11) : 1;
      if (shift < 11) step *= 1 << (11 - shift);
      if (exponential && !down && level > 0x6000) frames *= 4;
      if (++wait < frames) return;
      wait = 0;
      if (exponential && down) step = s32((s64(step) * level) >> 15);
      level = std::clamp(level + step, 0, 0x7FFF);
    }
  };
  struct Volume {
    u16 reg = 0; Ramp ramp; s32 now = 0;
    void write(u16 v) { reg = v; if (!(v >> 15)) { now = s16(v << 1); ramp.level = std::min(std::abs(now), 0x7FFF); } else ramp.wait = 0; }
    void tick() {
      if (!(reg >> 15)) return;
      ramp.move(reg >> 14 & 1, reg >> 13 & 1, reg & 0x7F);
      now = reg >> 12 & 1 ? -ramp.level : ramp.level;
    }
  };
  enum Phase : u8 { Off, Attack, Decay, Sustain, Release };
  struct Voice {
    Volume vol[2]; u16 pitch = 0, adsr1 = 0, adsr2 = 0;
    u32 start = 0, loop = 0, next = 0, at = 0;  // `at` is the read position in 1/4096 sample
    bool loopSet = false; u8 flags = 0; Phase phase = Off; Ramp env;
    s32 h1 = 0, h2 = 0, out = 0; s16 pcm[31]{};
  };
  struct Reverb {
    u32 from = 0, to = 0, pos = 0, a[22]{};  // offsets in register order
    s16 v[10]{};                              // IIR, comb 1-4, wall, all-pass 1-2, input left and right
    s32 in[2][64]{}, up[2][64]{}; u32 n = 0;
  };
  struct Input { bool on = false; u32 pos = 0, need = 3; };  // streamed blocks: two halves of 256 frames, and which are empty
  struct Core {
    Voice voice[24]; Volume master[2]; Reverb rev;
    u32 pmon = 0, non = 0, mix[4]{}, endx = 0, irqAt = 0, tsa = 0; u16 mmix = 0, attr = 0;  // mix: dry left, wet left, dry right, wet right
    s16 evol[2]{}, avol[2]{}, bvol[2]{};
    Input input; u32 noise = 1, noiseWait = 0;
  };
  std::vector<s16> mem = std::vector<s16>(kWords);
  Core core[2];
  u16 raw[0x400]{};
  u16 irqInfo = 0; bool irq = false;
  u64 frames = 0, keyed = 0, blocks = 0, streamed = 0, clipped = 0, limited = 0, starved = 0;  // samples cut off at the output, and at sums before it
  u64 voiced[2]{}, played[2]{};  // frames in which a core's voices or its input stream were not silent
  std::vector<s16> out;  // interleaved stereo, taken by the owner
  std::function<bool(u32 core, u32 half)> feed;  // refills one half of a streamed input

  static const std::array<std::array<s16, 4>, 256>& kernel() {  // four-point interpolation with a Gaussian-like window
    static const auto t = [] {
      double g[512]; std::array<std::array<s16, 4>, 256> o{};
      for (int n = 0; n < 512; n++) {
        const double k = 0.5 + n, s = std::sin(M_PI * k * 2.048 / 1024), a = (std::cos(M_PI * k * 2 / 1023) - 1) * 0.5, b = (std::cos(M_PI * k * 4 / 1023) - 1) * 0.08;
        g[511 - n] = s * (a + b + 1) / k;
      }
      for (int i = 0; i < 256; i++) {
        const double v[4] = {g[255 - i], g[511 - i], g[256 + i], g[i]}, sum = v[0] + v[1] + v[2] + v[3];
        for (int j = 0; j < 4; j++) o[size_t(i)][size_t(j)] = s16(std::lround(v[j] / sum * 32640));
      }
      return o;
    }();
    return t;
  }
  static s32 clip(s32 v) { return std::clamp(v, -32768, 32767); }
  void touch(u32 at, u32 n) { for (u32 c = 0; c < 2; c++) if ((core[c].attr & 0x40) && core[c].irqAt - at < n) { irqInfo |= u16(4 << c); irq = true; } }

  void decode(Voice& v) {
    static constexpr s32 f0[] = {0, 60, 115, 98, 122}, f1[] = {0, 0, -52, -55, -60};
    v.next &= kWords - 8; touch(v.next, 8); blocks++;
    const u16 head = u16(mem[v.next]); u32 shift = head & 15; const u32 f = std::min(head >> 4 & 7, 4);
    if (shift > 12) shift = 9;
    v.flags = u8(head >> 8);
    if ((v.flags & 4) && !v.loopSet) v.loop = v.next;
    std::memcpy(v.pcm, v.pcm + 28, 6);
    for (u32 i = 0; i < 28; i++) {
      const s32 d = s16(u16(u16(mem[v.next + 1 + i / 4]) >> (i % 4 * 4)) << 12) >> shift;
      const s32 s = clip(d + ((v.h1 * f0[f] + v.h2 * f1[f] + 32) >> 6));
      v.h2 = v.h1; v.h1 = s; v.pcm[3 + i] = s16(s);
    }
  }
  void key(u32 c, u32 bits, bool on) {
    for (u32 i = 0; i < 24; i++) {
      if (!(bits >> i & 1)) continue;
      auto& v = core[c].voice[i];
      if (!on) { if (v.phase != Off) v.phase = Release, v.env.wait = 0; continue; }
      core[c].endx &= ~(1u << i); keyed++;
      v.next = v.start; v.at = 0; v.h1 = v.h2 = 0; v.loopSet = false; v.loop = v.start; v.env = {}; v.phase = Attack;
      std::memset(v.pcm, 0, sizeof v.pcm); decode(v);
    }
  }
  s32 voice(Core& c, u32 i) {
    auto& v = c.voice[i];
    if (v.phase == Off) return v.out = 0;
    s32 s;
    if (c.non >> i & 1) s = s16(c.noise);
    else {
      const s16* p = v.pcm + (v.at >> 12); const auto& k = kernel()[v.at >> 4 & 255];
      s = (p[0] * k[0] + p[1] * k[1] + p[2] * k[2] + p[3] * k[3]) >> 15;
    }
    s = s * v.env.level >> 15; v.out = s;
    switch (v.phase) {
      case Attack: v.env.move(v.adsr1 >> 15, false, v.adsr1 >> 8 & 0x7F); if (v.env.level >= 0x7FFF) v.phase = Decay, v.env.wait = 0; break;
      case Decay: v.env.move(true, true, (v.adsr1 >> 4 & 15) << 2); if (v.env.level <= s32((v.adsr1 & 15) + 1) * 0x800) v.phase = Sustain, v.env.wait = 0; break;
      case Sustain: v.env.move(v.adsr2 >> 15, v.adsr2 >> 14 & 1, v.adsr2 >> 6 & 0x7F); break;
      case Release: v.env.move(v.adsr2 >> 5 & 1, true, (v.adsr2 & 31) << 2); if (!v.env.level) v.phase = Off; break;
      default: break;
    }
    s32 step = v.pitch;
    if (i && c.pmon >> i & 1) step = (s16(v.pitch) * (c.voice[i - 1].out + 0x8000)) >> 15;
    v.at += u32(std::clamp(step, 0, 0x3FFF));
    if (v.at >> 12 >= 28) {
      v.at -= 28 << 12; v.next += 8;
      if (v.flags & 1) { c.endx |= 1u << i; v.next = v.loop; if (!(v.flags & 2)) { v.phase = Off; v.env.level = 0; return s; } }
      decode(v);
    }
    return s;
  }
  void noise(Core& c) {
    const u32 clock = c.attr >> 8 & 63, shift = clock >> 2, step = (clock & 3) + 4;
    for (c.noiseWait += step; c.noiseWait >= (0x20000u >> shift); c.noiseWait -= 0x20000u >> shift)
      c.noise = (c.noise << 1 | (~(c.noise >> 15 ^ c.noise >> 12 ^ c.noise >> 11 ^ c.noise >> 10) & 1)) & 0xFFFF;
  }
  // The effect runs at half the frame rate between two half-band filters.
  void reverb(Core& c, s32 l, s32 r, s32 (&o)[2]) {
    static constexpr s32 f[] = {-1, 2, -10, 35, -103, 266, -616, 1332, -2960, 10246};
    auto& e = c.rev;
    auto filter = [&](const s32* h) { s64 s = s64(h[(e.n - 19) & 63]) << 14; for (u32 i = 0; i < 10; i++) s += s64(f[i]) * (h[(e.n - i * 2) & 63] + h[(e.n - 38 + i * 2) & 63]); return s32(s >> 15); };
    e.n++; e.in[0][e.n & 63] = clip(l); e.in[1][e.n & 63] = clip(r); e.up[0][e.n & 63] = e.up[1][e.n & 63] = 0;
    if ((e.n & 1) && e.to > e.from) {
      const u32 size = e.to - e.from; const bool write = c.attr >> 7 & 1; const auto* v = e.v; const auto* a = e.a;
      auto spot = [&](u32 off) { return (e.from + (e.pos + off) % size) & (kWords - 1); };
      auto get = [&](u32 off) { return s32(mem[spot(off)]); };
      auto put = [&](u32 off, s32 x) { if (write) mem[spot(off)] = s16(clip(x)); };
      auto mul = [](s32 x, s32 y) { return s32(s64(x) * y >> 15); };
      const s32 in[2] = {mul(filter(e.in[0]), v[8]), mul(filter(e.in[1]), v[9])};
      auto wall = [&](u32 dst, u32 src, s32 x) { const s32 was = get(dst + size - 1); put(dst, was + mul(clip(x + mul(get(src), v[5]) - was), v[0])); };
      wall(a[2], a[8], in[0]); wall(a[3], a[9], in[1]); wall(a[10], a[17], in[0]); wall(a[11], a[16], in[1]);
      for (u32 s = 0; s < 2; s++) {
        s32 x = clip(mul(get(a[4 + s]), v[1]) + mul(get(a[6 + s]), v[2]) + mul(get(a[12 + s]), v[3]) + mul(get(a[14 + s]), v[4]));
        for (u32 i = 0; i < 2; i++) {
          const u32 at = a[18 + i * 2 + s]; const s32 old = get(at + size - a[i] % size);
          x = clip(x - mul(old, v[6 + i])); put(at, x); x = clip(mul(x, v[6 + i]) + old);
        }
        e.up[s][e.n & 63] = x * 2;
      }
      if (++e.pos >= size) e.pos = 0;
    }
    o[0] = clip(filter(e.up[0])); o[1] = clip(filter(e.up[1]));
  }
  void tick() {
    s32 link[2] = {0, 0};
    for (u32 n = 0; n < 2; n++) {
      auto& c = core[n]; s32 dry[2] = {0, 0}, wet[2] = {0, 0};
      noise(c);
      for (u32 i = 0; i < 24; i++) {
        auto& v = c.voice[i];
        const s32 s = voice(c, i); v.vol[0].tick(); v.vol[1].tick();
        if (!s) continue;
        for (u32 k = 0; k < 2; k++) { const s32 x = s * v.vol[k].now >> 15; if (c.mix[k * 2] >> i & 1) dry[k] += x; if (c.mix[k * 2 + 1] >> i & 1) wet[k] += x; }
      }
      s32 in[2] = {0, 0};
      if (auto& s = c.input; s.on) {
        // Empty halves are asked for in the order they will play. An empty one never plays: the stream pauses until its data comes.
        if (s.need == 3) s.pos = 0;
        for (u32 i = 0; i < 2 && s.need; i++) if (const u32 h = (s.pos >> 8) ^ i; s.need >> h & 1) { if (!feed || !feed(n, h)) break; s.need &= ~(1u << h); }
        if (s.need >> (s.pos >> 8) & 1) starved++;
        else {
          const u32 at = 0x2000 + n * 0x400 + s.pos; touch(at, 1);
          for (u32 k = 0; k < 2; k++) in[k] = mem[at + k * 0x200] * c.bvol[k] >> 15;
          streamed++;
          if (!(++s.pos & 255)) { s.need |= 1u << ((s.pos >> 8) - 1); s.pos &= 511; }
        }
      }
      voiced[n] += dry[0] || dry[1]; played[n] += in[0] || in[1];
      s32 o[2], fx[2], send[2];
      for (u32 k = 0; k < 2; k++) {
        const s32 ext = n ? link[k] * c.avol[k] >> 15 : 0;
        o[k] = (c.mmix >> (11 - k) & 1 ? clip(dry[k]) : 0) + (c.mmix >> (7 - k) & 1 ? in[k] : 0) + (c.mmix >> (3 - k) & 1 ? ext : 0);
        send[k] = (c.mmix >> (9 - k) & 1 ? clip(wet[k]) : 0) + (c.mmix >> (5 - k) & 1 ? in[k] : 0) + (c.mmix >> (1 - k) & 1 ? ext : 0);
      }
      reverb(c, send[0], send[1], fx);
      for (u32 k = 0; k < 2; k++) {
        c.master[k].tick();
        const s32 sum = o[k] + (fx[k] * c.evol[k] >> 15); clipped += n && sum != clip(sum);
        limited += (!n && sum != clip(sum)) || dry[k] != clip(dry[k]) || wet[k] != clip(wet[k]) || send[k] != clip(send[k]);
        link[k] = clip(sum) * c.master[k].now >> 15;
      }
    }
    out.push_back(s16(link[0])); out.push_back(s16(link[1])); frames++;
  }

  static void high(u32& a, u16 v) { a = (a & 0xFFFF) | u32(v & 0xF) << 16; }
  static void low(u32& a, u16 v) { a = (a & 0xF0000) | v; }
  u16 read(u32 at) {
    at &= 0x7FE; const u32 n = at < 0x760 ? at >> 10 & 1 : 0, r = at & 0x3FF; auto& c = core[n];
    if (at >= 0x760) {
      if (at < 0x7B0) { const u32 m = (at - 0x760) / 0x28, o = (at - 0x760) % 0x28; if (o == 0x10 || o == 0x12) return u16(core[m].master[o >> 1 & 1].now); }
      if (at == 0x7C2) { const u16 v = irqInfo; irqInfo = 0; return v; }
      return raw[at >> 1];
    }
    if (r < 0x180) {
      auto& v = c.voice[r >> 4];
      switch (r & 14) { case 10: return u16(v.env.level); case 12: return u16(v.vol[0].now); case 14: return u16(v.vol[1].now); }
    } else if (r >= 0x1C0 && r < 0x2E0) {
      auto& v = c.voice[(r - 0x1C0) / 12];
      switch ((r - 0x1C0) % 12) { case 4: return u16(v.loop >> 16); case 6: return u16(v.loop); case 8: return u16(v.next >> 16); case 10: return u16(v.next); }
    } else if (r == 0x340) return u16(c.endx);
    else if (r == 0x342) return u16(c.endx >> 16);
    else if (r == 0x344) return c.attr & 0x30 ? 0x80 : 0;  // transfers finish before anyone can look
    else if (r == 0x1AC) { const u16 v = u16(mem[c.tsa]); c.tsa = (c.tsa + 1) & (kWords - 1); return v; }
    return raw[at >> 1];
  }
  void write(u32 at, u16 v) {
    at &= 0x7FE; raw[at >> 1] = v;
    if (at >= 0x760) {
      if (at >= 0x7B0) return;
      auto& c = core[(at - 0x760) / 0x28]; const u32 o = (at - 0x760) % 0x28, k = o >> 1 & 1;
      if (o < 4) c.master[k].write(v); else if (o < 8) c.evol[k] = s16(v); else if (o < 12) c.avol[k] = s16(v); else if (o < 16) c.bvol[k] = s16(v);
      else if (o >= 0x14) c.rev.v[(o - 0x14) / 2] = s16(v);
      return;
    }
    auto& c = core[at >> 10]; const u32 r = at & 0x3FF;
    auto half = [&](u32& x, u32 base) { x = r == base ? (x & 0xFF0000) | v : (x & 0xFFFF) | u32(v & 0xFF) << 16; };
    if (r < 0x180) {
      auto& w = c.voice[r >> 4];
      switch (r & 14) { case 0: w.vol[0].write(v); break; case 2: w.vol[1].write(v); break; case 4: w.pitch = v & 0x3FFF; break; case 6: w.adsr1 = v; break; case 8: w.adsr2 = v; break; case 10: w.env.level = v & 0x7FFF; break; }
    } else if (r < 0x184) half(c.pmon, 0x180);
    else if (r < 0x188) half(c.non, 0x184);
    else if (r < 0x198) half(c.mix[(r - 0x188) / 4], r & ~3u);
    else if (r == 0x198) c.mmix = v;
    else if (r == 0x19A) c.attr = v;
    else if (r == 0x19C) high(c.irqAt, v);
    else if (r == 0x19E) low(c.irqAt, v);
    else if (r >= 0x1A0 && r < 0x1A8) key(at >> 10, r & 2 ? u32(v & 0xFF) << 16 : v, r < 0x1A4);
    else if (r == 0x1A8) high(c.tsa, v);
    else if (r == 0x1AA) low(c.tsa, v);
    else if (r == 0x1AC) { touch(c.tsa, 1); mem[c.tsa] = s16(v); c.tsa = (c.tsa + 1) & (kWords - 1); }
    else if (r == 0x1B0) { const bool on = v & 3; if (on != c.input.on) c.input = {on, 0, 3}; }
    else if (r >= 0x1C0 && r < 0x2E0) {
      auto& w = c.voice[(r - 0x1C0) / 12];
      switch ((r - 0x1C0) % 12) { case 0: high(w.start, v); break; case 2: low(w.start, v); break; case 4: high(w.loop, v); w.loopSet = true; break; case 6: low(w.loop, v); w.loopSet = true; break; }
    } else if (r == 0x2E0) { high(c.rev.from, v); c.rev.pos = 0; }
    else if (r == 0x2E2) { low(c.rev.from, v); c.rev.pos = 0; }
    else if (r >= 0x2E4 && r < 0x33C) { u32& a = c.rev.a[(r - 0x2E4) / 4]; if (r & 2) low(a, v); else high(a, v); }
    else if (r == 0x33C) c.rev.to = (u32(v & 15) << 16 | 0xFFFF) + 1;
    else if (r == 0x340 || r == 0x342) c.endx = 0;
  }
};

// Self-authored checks: a square wave in ADPCM, its pitch, envelope end and the streamed input.
inline bool spu2Check() {
  Spu2 s; bool ok = true;
  auto at = [&](u32 v, u32 r) { return v * 16 + r; };
  for (u32 b = 0; b < 2; b++) {  // shift 0, filter 0: half of each block at +0x3000, half at -0x3000
    s.mem[0x5000 + b * 8] = s16(b ? 0x0300 : 0x0400);
    for (u32 i = 0; i < 7; i++) s.mem[0x5001 + b * 8 + i] = s16(i < 3 ? 0x3333 : i == 3 ? 0xDD33 : 0xDDDD);
  }
  s.write(0x760, 0x3FFF); s.write(0x762, 0x3FFF); s.write(0x788, 0x3FFF); s.write(0x78A, 0x3FFF);
  s.write(0x790, 0x7FFF); s.write(0x792, 0x7FFF); s.write(0x198, 0xFF0); s.write(0x598, 0xFFC);
  s.write(0x188, 1); s.write(0x190, 0);  // left only
  s.write(at(0, 0), 0x3FFF); s.write(at(0, 2), 0x3FFF); s.write(at(0, 4), 0x0800); s.write(at(0, 6), 0x000F); s.write(at(0, 8), 0x0000);
  s.write(0x1C0, 0); s.write(0x1C2, 0x5000); s.write(0x1A0, 1);
  for (u32 i = 0; i < 2000; i++) s.tick();
  u32 turns = 0; s32 top = 0, right = 0;
  for (u32 i = 1000; i < 2000; i++) { turns += (s.out[i * 2] < 0) != (s.out[i * 2 - 2] < 0); top = std::max<s32>(top, s.out[i * 2]); right |= s.out[i * 2 + 1]; }
  ok &= turns >= 35 && turns <= 37 && top > 0x2C00 && top < 0x3100 && !right && (s.core[0].endx & 1);  // 28 samples a cycle at half speed: 56 frames
  s.write(0x1A4, 1);
  for (u32 i = 0; i < 100; i++) s.tick();
  ok &= s.core[0].voice[0].phase == Spu2::Off && s.out.back() == 0;
  u32 fed = 0; s.feed = [&](u32 c, u32 h) { if (c != 1 || fed == 4) return false; for (u32 i = 0; i < 256; i++) s.mem[0x2400 + h * 256 + i] = 1000, s.mem[0x2600 + h * 256 + i] = -1000; fed++; return true; };
  s.write(0x794, 0x7FFF); s.write(0x796, 0x7FFF); s.write(0x5B0, 2); s.out.clear();
  for (u32 i = 0; i < 1100; i++) s.tick();
  u32 loud = 0; for (u32 i = 0; i < 1100; i++) loud += s.out[i * 2] > 990 && s.out[i * 2 + 1] < -990;
  return ok && fed == 4 && loud == 1024 && s.starved == 76;
}
}  // namespace ee
