// ELF32 loading and recursive-descent code discovery.
#pragma once
#include <array>
#include <deque>
#include <optional>
#include <unordered_map>
#include <unordered_set>

#include "container.hpp"
#include "r5900.hpp"

struct Elf {
  struct Seg { uint32_t va, flags, mem; Bytes data; };
  struct Sec { std::string name; uint32_t va, size, flags, type; };
  uint16_t type = 0; uint32_t entry = 0, flags = 0;
  std::vector<Seg> segs; std::vector<Sec> secs;

  static bool plausible(Bytes b) {
    return b.size() >= 52 && !std::memcmp(b.data(), "\x7f" "ELF", 4) && b[4] == 1 && b[5] == 1 && rd<uint16_t>(b, 18) == 8;
  }
  bool isEE() const { return type == 2 && (flags & 0x00FF0000) == 0x00920000; }

  explicit Elf(Bytes b) {
    if (!plausible(b)) fail("not a 32-bit little-endian MIPS ELF");
    type = rd<uint16_t>(b, 16); entry = rd<uint32_t>(b, 24); flags = rd<uint32_t>(b, 36);
    uint32_t ph = rd<uint32_t>(b, 28), sh = rd<uint32_t>(b, 32);
    uint16_t pe = rd<uint16_t>(b, 42), pn = rd<uint16_t>(b, 44), se = rd<uint16_t>(b, 46), sn = rd<uint16_t>(b, 48), sx = rd<uint16_t>(b, 50);
    for (uint64_t i = 0; i < pn; i++) {
      uint64_t o = ph + i * pe;
      if (rd<uint32_t>(b, o) != 1) continue;
      Seg s{rd<uint32_t>(b, o + 8), rd<uint32_t>(b, o + 24), rd<uint32_t>(b, o + 20),
            slice(b, rd<uint32_t>(b, o + 4), rd<uint32_t>(b, o + 16))};
      if (s.data.size() > s.mem) fail("segment file size exceeds memory size");
      segs.push_back(s);
    }
    if (sh && sn && se >= 40 && sx < sn) try {
      Bytes str = slice(b, rd<uint32_t>(b, sh + uint64_t(sx) * se + 16), rd<uint32_t>(b, sh + uint64_t(sx) * se + 20));
      for (uint64_t i = 0; i < sn; i++) {
        uint64_t o = sh + i * se;
        std::string n;
        for (uint64_t k = rd<uint32_t>(b, o); k < str.size() && str[k]; k++) n += char(str[k]);
        secs.push_back({n, rd<uint32_t>(b, o + 12), rd<uint32_t>(b, o + 20), rd<uint32_t>(b, o + 8), rd<uint32_t>(b, o + 4)});
      }
    } catch (const std::exception&) { secs.clear(); }  // section headers are optional and often damaged in retail files
  }
  // Code the program copies elsewhere before running it: "source:destination:length" in hex. Translated at its run address too.
  std::vector<std::pair<uint32_t, uint32_t>> moved;
  std::vector<uint32_t> observed;  // "@address": indirect target seen at run time that static discovery had rejected
  void relocate(const std::string& spec) {
    unsigned src, dst, len;
    if (std::sscanf(spec.c_str(), "@%x", &src) == 1) { observed.push_back(src); return; }
    if (std::sscanf(spec.c_str(), "%x:%x:%x", &src, &dst, &len) != 3 || ((src | dst | len) & 3) || !len) fail("bad relocation " + spec);
    for (size_t i = 0; i < segs.size(); i++) {
      const Seg s = segs[i];
      if (src < s.va || uint64_t(src) + len > uint64_t(s.va) + s.data.size()) continue;
      segs.push_back({dst, s.flags, len, slice(s.data, src - s.va, len)});
      moved.push_back({dst, dst + len});
      return;
    }
    fail("relocation source is not in the file: " + spec);
  }
  std::optional<uint32_t> word(uint32_t va) const {
    for (auto& s : segs)
      if (va >= s.va && uint64_t(va) + 4 <= uint64_t(s.va) + s.data.size()) return rd<uint32_t>(s.data, va - s.va);
    return {};
  }
  // Code ranges: executable sections when present, otherwise executable segments.
  std::vector<std::pair<uint32_t, uint32_t>> codeRanges() const {
    std::vector<std::pair<uint32_t, uint32_t>> v;
    for (auto& s : secs) if (s.type == 1 && (s.flags & 4) && s.size) v.push_back({s.va, s.va + s.size});
    if (v.empty()) for (auto& s : segs) if (s.flags & 1) v.push_back({s.va, uint32_t(s.va + s.data.size())});
    v.insert(v.end(), moved.begin(), moved.end());
    return v;
  }
};

struct Function { uint32_t entry; std::set<uint32_t> code; };

struct Analysis {
  const Elf& elf;
  std::unordered_map<uint32_t, Insn> code;  // everything reached, including delay slots
  std::unordered_set<uint32_t> leaders, entries;
  std::unordered_map<uint32_t, std::vector<uint32_t>> tables;  // jr address -> resolved targets
  std::vector<uint32_t> openJumps, badTargets;
  std::map<uint32_t, Function> functions;
  uint32_t indirectCalls = 0, pointerRoots = 0, tableRoots = 0, tableLeaders = 0;
  std::vector<std::pair<uint32_t, uint32_t>> ranges;
  std::unordered_set<uint32_t> scanned;
  std::vector<std::string> rootNotes;
  mutable uint32_t rejected = 0, rejectedAt = 0;  // the word that made looksLikeCode say no
  std::map<std::string, std::set<uint32_t>> refused;  // candidates given up because of one encoding, by its opcode fields
  static std::string encoding(uint32_t w) {
    char b[64];
    std::snprintf(b, sizeof b, "opcode %u, rs %u, sa %u, function %u", w >> 26, w >> 21 & 31, w >> 6 & 31, w & 63);
    return b;
  }

  std::string refusal() const {
    std::string s = " (" + encoding(rejected);
    char b[32]; std::snprintf(b, sizeof b, " at 0x%08x)", rejectedAt);
    return s + b;
  }

  bool inCode(uint32_t a) const {
    if (a & 3) return false;
    for (auto [lo, hi] : ranges) if (a >= lo && a < hi) return true;
    return false;
  }
  std::optional<Insn> at(uint32_t pc) const {
    if (!inCode(pc)) return {};
    auto w = elf.word(pc);
    return w ? std::optional(decode(*w)) : std::nullopt;
  }

  Analysis(const Elf& e, bool pointers) : elf(e), ranges(e.codeRanges()) {
    flood({e.entry}, true);
    for (auto [lo, hi] : e.moved) {
      if (looksLikeCode(lo)) flood({lo}, true);
      for (uint32_t a = lo + 4; a < hi; a += 4)
        if (!scanned.count(a) && at(a)->op != Op::NOP && followsReturn(a) && looksLikeCode(a)) flood({a}, true);
    }
    if (pointers) { addPointerRoots(); addTableTargets(); addPointerRoots(); }
    for (uint32_t r : e.observed) {
      bool known = scanned.count(r), code = !known && looksLikeCode(r);
      char b[128];
      std::snprintf(b, sizeof b, "observed target 0x%08x: %s, follows a return: %s", r, known ? "already reached" : code ? "decodes as code, added" : "REJECTED, does not decode",
                    followsReturn(r) ? "yes" : "no");
      rootNotes.push_back(known || code ? b : b + refusal());
      if (!known && !code) {  // where it sits, for finding out why
        std::string s;
        uint32_t lo = r, hi = r;
        while (r - lo < 4096 && !this->code.count(lo)) lo -= 4;
        while (hi - r < 4096 && !this->code.count(hi)) hi += 4;
        std::snprintf(b, sizeof b, "  reached code before ends 0x%08x, next begins 0x%08x; pointers at", lo, hi); s += b;
        for (auto& g : elf.segs) for (uint32_t o = 0; uint64_t(o) + 4 <= g.data.size(); o += 4) if (rd<uint32_t>(g.data, o) == r) { std::snprintf(b, sizeof b, " 0x%08x", g.va + o); s += b; }
        s += "; unresolved jumps nearby";
        for (uint32_t j : openJumps) if (j + 1024 > r && j < r + 1024) { std::snprintf(b, sizeof b, " 0x%08x", j); s += b; }
        rootNotes.push_back(s);
      }
      if (known || code) { leaders.insert(r); entries.insert(r); flood({r}, true); }
    }
    if (!e.observed.empty() && pointers) addPointerRoots();
    for (uint32_t f : entries) partition(f);
  }

  // Successors within a function. Calls are reported separately.
  template <class Next, class Call> void flow(uint32_t pc, Insn i, Next next, Call call) const {
    if (i.hasDelay()) {
      if (i.op == Op::J) next(i.jump(pc));
      else if (i.op == Op::JAL) { call(i.jump(pc)); next(pc + 8); }
      else if (i.op == Op::JALR) next(pc + 8);
      else if (i.op == Op::JR) { if (auto t = tables.find(pc); t != tables.end()) for (uint32_t x : t->second) next(x); }
      else { if (i.isLinkBranch()) call(i.branch(pc)); else next(i.branch(pc)); next(pc + 8); }
    } else if (i.op != Op::INVALID && i.op != Op::BREAK) {
      next(pc + 4);
      // `eret` usually continues at a nearby label loaded into EPC, possibly behind padding.
      if (i.op == Op::ERET) for (uint32_t a = pc + 4; a < pc + 32; a += 4) { auto n = at(a); if (!n || n->op != Op::NOP) break; next(a + 4); }
    }
  }

  void flood(std::vector<uint32_t> work, bool roots) {
    if (roots) for (uint32_t w : work) { entries.insert(w); leaders.insert(w); }
    while (!work.empty()) {
      uint32_t pc = work.back(); work.pop_back();
      if (!scanned.insert(pc).second) continue;
      auto i = at(pc);
      if (!i) { badTargets.push_back(pc); continue; }
      code[pc] = *i;
      if (i->hasDelay()) if (auto d = at(pc + 4)) code.try_emplace(pc + 4, *d);
      if (i->op == Op::JR && i->rs() != 31) {
        if (auto t = jumpTable(pc, *i); !t.empty()) tables[pc] = t; else openJumps.push_back(pc);
      }
      if (i->op == Op::JALR) indirectCalls++;
      bool ends = i->hasDelay() || i->op == Op::SYSCALL || i->op == Op::ERET;
      flow(pc, *i,
           [&](uint32_t t) { if (ends) leaders.insert(t); work.push_back(t); },
           [&](uint32_t t) { leaders.insert(t); entries.insert(t); work.push_back(t); });
    }
  }

  // Recognises the bounded `lw target, table(index)` switch idiom by tracking constants over the preceding window.
  std::vector<uint32_t> jumpTable(uint32_t pc, Insn jr) const {
    struct V { bool known = false, based = false, target = false; uint32_t v = 0; };
    std::array<V, 32> r{};
    r[0].known = true;
    uint32_t bound = 0;
    for (uint32_t a = pc - 24 * 4; a != pc; a += 4) {
      auto i = at(a);
      if (!i) continue;
      V o{}; uint32_t dst = 0;
      switch (i->op) {
        case Op::LUI: dst = i->rt(); o.known = true; o.v = i->imm() << 16; break;
        case Op::ADDIU: dst = i->rt(); o = r[i->rs()]; o.v += uint32_t(i->simm()); o.target = false; break;
        case Op::ORI: dst = i->rt(); if (r[i->rs()].known) { o = r[i->rs()]; o.v |= i->imm(); } break;
        case Op::ADDU: case Op::DADDU: case Op::OR: {
          V x = r[i->rs()], y = r[i->rt()]; dst = i->rd();
          if (!i->rt()) o = x;
          else if (!i->rs()) o = y;
          else if (i->op != Op::OR && x.known != y.known) { o.based = true; o.v = x.known ? x.v : y.v; }
          break;
        }
        case Op::LW: dst = i->rt(); if (r[i->rs()].based) { o.target = true; o.v = r[i->rs()].v + uint32_t(i->simm()); } break;
        case Op::SLTIU: dst = i->rt(); bound = i->imm(); break;
        case Op::NOP: case Op::SW: case Op::SD: case Op::SQ: case Op::SB: case Op::SH: case Op::SWC1: continue;
        case Op::SLL: case Op::AND: case Op::SUBU: case Op::SLT: case Op::SLTU: dst = i->rd(); break;
        default:
          if (i->hasDelay()) continue;
          dst = i->rt();
          if (i->rd()) r[i->rd()] = {};
          break;
      }
      if (dst) r[dst] = o;
    }
    std::vector<uint32_t> out;
    if (!r[jr.rs()].target || !bound || bound > 4096) return out;
    for (uint32_t k = 0; k < bound; k++) {
      auto t = elf.word(r[jr.rs()].v + k * 4);
      if (!t || !inCode(*t)) return {};
      out.push_back(*t);
    }
    return out;
  }

  // A pointer candidate is only accepted if all straight-line code reachable from it decodes.
  // It has to end in a jump or join code that is already known.
  bool looksLikeCode(uint32_t start) const {
    rejected = rejectedAt = 0;
    std::vector<uint32_t> w{start}; std::unordered_set<uint32_t> s;
    bool returns = false;
    while (!w.empty() && s.size() < 4000) {
      uint32_t pc = w.back(); w.pop_back();
      if (scanned.count(pc)) { returns = true; continue; }
      if (!s.insert(pc).second) continue;
      auto i = at(pc);
      if (!i || i->op == Op::INVALID) { rejected = i ? i->raw : 0; rejectedAt = pc; return false; }
      if (i->hasDelay()) { auto d = at(pc + 4); if (!d || d->op == Op::INVALID || d->hasDelay()) { rejected = d ? d->raw : 0; rejectedAt = pc + 4; return false; } }
      returns |= i->isJump();
      flow(pc, *i, [&](uint32_t t) { w.push_back(t); }, [](uint32_t) {});
    }
    return returns;
  }
  // True when `a` directly follows an unconditional jump and its delay slot, allowing nop padding.
  bool followsReturn(uint32_t a) const {
    for (uint32_t k = 2; k < 6; k++) {
      auto i = at(a - 4 * k);
      if (!i) return false;
      if (i->op == Op::JR || i->op == Op::J) return true;
      auto pad = at(a - 4 * (k - 1));
      if (!pad || pad->op != Op::NOP) return false;
    }
    return false;
  }
  void addPointerRoots() {
    for (int round = 0; round < 8; round++) {
      std::set<uint32_t> cand;
      for (auto& s : elf.segs)
        for (uint32_t o = 0; uint64_t(o) + 4 <= s.data.size(); o += 4) {
          uint32_t v = rd<uint32_t>(s.data, o);
          if (inCode(v) && !scanned.count(v) && !code.count(s.va + o)) cand.insert(v);
        }
      for (auto& [pc, i] : code) {
        if (i.op != Op::LUI) continue;
        for (uint32_t k = 1; k < 8; k++) {
          auto j = code.find(pc + 4 * k);
          if (j == code.end()) break;
          if (j->second.op == Op::ADDIU && j->second.rs() == i.rt()) {
            uint32_t v = (i.imm() << 16) + uint32_t(j->second.simm());
            if (inCode(v) && !scanned.count(v)) cand.insert(v);
            break;
          }
        }
      }
      uint32_t added = 0;
      for (uint32_t v : cand) if (!scanned.count(v) && followsReturn(v)) { if (looksLikeCode(v)) { flood({v}, true); added++; } else refused[encoding(rejected)].insert(v); }
      pointerRoots += added;
      if (!added) break;
    }
  }

  // Three or more code addresses in a row are taken for a switch table, whichever way the code reaches it. Its targets may follow
  // code that falls through, so the test for a preceding return does not apply; targets already reached only become block leaders.
  void addTableTargets() {
    std::set<uint32_t> cand;
    for (auto& s : elf.segs)
      for (uint32_t o = 0; uint64_t(o) + 4 <= s.data.size();) {
        uint32_t e = o;
        while (uint64_t(e) + 4 <= s.data.size() && inCode(rd<uint32_t>(s.data, e)) && !code.count(s.va + e)) e += 4;
        if (e - o >= 12) for (uint32_t k = o; k < e; k += 4) cand.insert(rd<uint32_t>(s.data, k));
        o = e + 4;
      }
    for (uint32_t v : cand) {
      if (scanned.count(v)) { tableLeaders += leaders.insert(v).second; continue; }
      if (code.count(v) || !looksLikeCode(v)) continue;
      flood({v}, true); tableRoots++;
    }
  }

  void partition(uint32_t f) {
    Function fn{f, {}};
    std::vector<uint32_t> w{f};
    while (!w.empty()) {
      uint32_t pc = w.back(); w.pop_back();
      if ((pc != f && entries.count(pc)) || fn.code.count(pc)) continue;
      auto i = code.find(pc);
      if (i == code.end() || !scanned.count(pc)) continue;
      fn.code.insert(pc);
      flow(pc, i->second, [&](uint32_t t) { w.push_back(t); }, [](uint32_t) {});
    }
    if (!fn.code.empty()) functions.emplace(f, std::move(fn));
  }
};
