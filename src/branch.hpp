// Input experiments: at one field the run splits into copies that differ only in their controller input from there on, and their
// memory is compared afterwards. Reported are addresses and movements, not contents.
//   BRANCH=<field>+<length>:<script>/<script>/...   script fields count from the split; an empty script leaves the pad alone
// Branch 0 should be idle; branches 1 and 2 should push a stick in opposite directions. A '/' cannot be used for repetition here.
#pragma once
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>

#include "kernel.hpp"

namespace ee {
struct Branches {
  static constexpr u32 kSamples = 6;  // memory copies per branch, evenly spaced, the first at the split
  struct Counts { u64 ran, prims, kicks, vu, blocks; };
  u64 at = ~0ull, length = 0, every = 0;
  std::vector<std::string> scripts;
  std::vector<pid_t> children;
  u8* memory = nullptr;
  Counts* counts = nullptr;
  int me = -1;

  void parse(const std::string& s) {
    const size_t plus = s.find('+'), colon = s.find(':');
    if (plus == s.npos || colon == s.npos || plus > colon) throw std::runtime_error("BRANCH wants field+length:script/script");
    at = std::stoull(s); every = std::stoull(s.substr(plus + 1)) / (kSamples - 1); length = every * (kSamples - 1);
    for (size_t p = colon + 1; p <= s.size();) { size_t e = std::min(s.find('/', p), s.size()); scripts.push_back(s.substr(p, e - p)); p = e + 1; }
    if (!every || scripts.size() > 10) throw std::runtime_error("BRANCH: too short, or more than ten scripts");
    for (auto& t : scripts) PadScript().parse(t);
    const size_t n = scripts.size() * kSamples * size_t(kRam);
    void* m = mmap(nullptr, n + scripts.size() * sizeof(Counts), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    if (m == MAP_FAILED) throw std::runtime_error("no memory for the branches");
    memory = static_cast<u8*>(m); counts = reinterpret_cast<Counts*>(memory + n);
  }
  u8* sample(size_t b, u64 s) const { return memory + (b * kSamples + s) * size_t(kRam); }
  float value(size_t b, u64 s, u32 a) const { float v; std::memcpy(&v, sample(b, s) + a, 4); return v; }

  // Called every field. True in a copy when its last sample is taken, and in the original once it has split.
  bool field(Ctx& c, PadScript& script) {
    auto& k = K(c);
    if (me < 0) {
      if (k.vblanks != at) return false;
      std::fflush(stdout);
      for (size_t b = 0; b < scripts.size() && me < 0; b++) {
        const pid_t p = fork();
        if (p < 0) throw std::runtime_error("cannot split the run");
        if (p) { children.push_back(p); continue; }
        me = int(b);
        k.card.persist = false;  // experiments never reach the saved card
        PadScript mine; mine.parse(scripts[b]);
        for (auto t : mine.steps) { t.from += at; t.to += at; script.steps.push_back(t); }
      }
      if (me < 0) return true;
    }
    if ((k.vblanks - at) % every) return false;
    const u64 s = (k.vblanks - at) / every;
    std::memcpy(sample(size_t(me), s), c.ram.get(), kRam);
    auto& n = counts[me];
    if (s == 0) n = {0, k.gif.prims, k.gif.kicks, k.vuStarts, c.blocks};
    if (s < kSamples - 1) return false;
    n = {1, k.gif.prims - n.prims, k.gif.kicks - n.kicks, k.vuStarts - n.vu, c.blocks - n.blocks};
    return true;
  }

  void report() {
    for (pid_t p : children) { int st = 0; waitpid(p, &st, 0); if (st) std::printf("a branch ended with status 0x%x\n", unsigned(st)); }
    std::printf("branches from field %llu, %llu fields each; differing bytes against branch 0 at %u moments:\n", at, length, kSamples);
    for (size_t b = 0; b < scripts.size(); b++) {
      auto& n = counts[b];
      std::printf("  %zu \"%s\"%s: prims=%llu vertices=%llu vu1=%llu blocks=%llu; differing", b, scripts[b].c_str(), n.ran ? "" : " DID NOT FINISH", n.prims, n.kicks, n.vu, n.blocks);
      for (u32 s = 0; s < kSamples; s++) { u64 m = 0; const u8 *x = sample(0, s), *y = sample(b, s); for (u32 i = 0; i < kRam; i++) m += x[i] != y[i]; std::printf(" %llu", m); }
      std::printf("\n");
    }
    positions();
  }

  // Coordinates: three floats in a row that hold still in branch 0 and are carried horizontally in opposite directions by 1 and 2.
  void positions() const {
    if (scripts.size() < 3) return;
    const u32 e = kSamples - 1; u32 found = 0, lifted = 0;
    for (u32 a = 0x100000; a + 12 <= kRam; a += 4) {
      bool ok = true;
      for (u32 j = 0; j < 12 && ok; j += 4) for (size_t b = 0; b < 3 && ok; b++) for (u32 s : {0u, e}) { float v = value(b, s, a + j); ok &= std::isfinite(v) && std::fabs(v) < 1e5f && (v == 0 || std::fabs(v) > 1e-6f); }
      if (!ok) continue;
      auto d = [&](size_t b, u32 j) { return value(b, e, a + j) - value(b, 0, a + j); };
      if (std::hypot(d(0, 0), d(0, 8)) > 1) continue;
      const float x1 = d(1, 0), z1 = d(1, 8), x2 = d(2, 0), z2 = d(2, 8), l1 = std::hypot(x1, z1), l2 = std::hypot(x2, z2);
      if (l1 < 20 || l2 < 20 || x1 * x2 + z1 * z2 > -0.8f * l1 * l2) continue;
      found++;
      // A jump lifts a character and brings it back.
      float top = 0; size_t who = 0;
      for (size_t b = 3; b < scripts.size(); b++) if (scripts[b].find("cross") != std::string::npos)
        for (u32 s = 0; s <= e; s++) if (float h = value(b, s, a + 4) - value(b, 0, a + 4); std::fabs(h) > std::fabs(top)) { top = h; who = b; }
      if (std::fabs(top) < 20 || ++lifted > 12) continue;
      std::printf("  0x%07x moved by", a);
      for (size_t b = 0; b < scripts.size(); b++) std::printf("  %zu:(%.0f %.0f %.0f)", b, d(b, 0), d(b, 4), d(b, 8));
      std::printf("  height over time in %zu:", who);
      for (u32 s = 0; s <= e; s++) std::printf(" %.0f", value(who, s, a + 4) - value(who, 0, a + 4));
      std::printf("\n");
    }
    std::printf("  coordinates still in branch 0 and carried in opposite directions by 1 and 2: %u, of which a jump also lifts %u\n", found, lifted);
  }
};
}  // namespace ee
