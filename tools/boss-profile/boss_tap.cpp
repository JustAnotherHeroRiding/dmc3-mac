// The unchanged game object plus access to its machine state. kernel.hpp may exist in one translation unit only, hence the include.
#include "src/game.cpp"

#include "boss_tap.hpp"

namespace tap {
static ee::Ctx* gCtx = nullptr;
struct Write { u32 at, size, old, value; };
static std::vector<Write> gWrites;

// Counting copies of the compiled blocks: same words, but `run` goes through `counted`.
static std::vector<ee::Vu1::Block> gList;
static ee::Vu1::Blocks gCounted;
static u64 gPairs = 0, gCalls = 0;
static ee::Vu1::Flow counted(ee::Vu1& v, ee::Vu1::Loop& s, ee::Vu1::Kicker k) {
  const size_t n = size_t(v.slots[s.pc >> 3].hit - gList.data());  // Vu1::find has just stored it there
  const u32 before = s.steps;
  const auto r = vuBlocks()->list[n].run(v, s, k);
  gPairs += s.steps - before; gCalls++;
  return r;
}

void install(std::function<void(u64)> atField) {
  ee::gOnField = [inner = std::move(ee::gOnField), atField = std::move(atField)](ee::Ctx& c) {
    gCtx = &c;
    atField(ee::K(c).vblanks);
    inner(c);  // after the pause, so that a stop asked for meanwhile takes effect
  };
}

Counters counters() {
  auto& k = ee::K(*gCtx);
  Counters o;
  o.programs = k.vuStarts; o.pairs = k.vu.pairs; o.kicks = k.vu.kicks; o.compiledPairs = gPairs; o.compiledCalls = gCalls; o.imageQw = k.gif.imageQw;
  o.imageUnit = double(ee::gSpent[0]) / 1e6; o.disc = double(ee::gSpent[1]) / 1e6; o.sound = double(ee::gSpent[2]) / 1e6;
  return o;
}

bool countBlocks(bool on) {
  const auto* real = vuBlocks();
  if (!real) return false;
  if (gList.empty()) {
    gList.assign(real->list, real->list + real->first[0x800]);
    for (auto& b : gList) b.run = counted;
    gCounted = *real; gCounted.list = gList.data();
  }
  auto& vu = ee::K(*gCtx).vu;
  vu.blocks = on ? &gCounted : real;
  ++vu.epoch;
  return true;
}

const u8* ram() { return gCtx->ram.get(); }

static u32 value(u32 at, u32 size) { u32 v = 0; std::memcpy(&v, &gCtx->ram[at], size); return v; }

std::string poke(const std::string& elf, u32 at, u32 size, u32 old, u32 now) {
  if (size != 1 && size != 2 && size != 4) return "size must be 1, 2 or 4";
  if (at % size || at < 0x100000 || at > ee::kRam - size) return "address must be aligned and within 00100000-01ffffff";
  if (size < 4 && (old | now) >> (size * 8)) return "value does not fit the size";
  if (gWrites.size() >= 16) return "16 writes are outstanding; unpoke first";
  static const auto code = [&] { MappedFile f(elf); return Elf(f.bytes()).codeRanges(); }();
  for (auto [lo, hi] : code) if (at < hi && at + size > lo) return "address lies in an executable section or segment";
  if (const u32 is = value(at, size); is != old) { char s[80]; std::snprintf(s, sizeof s, "memory holds 0x%x, not the expected 0x%x", is, old); return s; }
  std::memcpy(&gCtx->ram[at], &now, size);
  gWrites.push_back({at, size, old, now});
  return "";
}

std::string unpoke() {
  u32 restored = 0, changed = 0;
  for (; !gWrites.empty(); gWrites.pop_back()) {
    const Write& w = gWrites.back();
    if (value(w.at, w.size) != w.value) { changed++; continue; }  // the game has written there since
    std::memcpy(&gCtx->ram[w.at], &w.old, w.size); restored++;
  }
  return std::to_string(restored) + " restored, " + std::to_string(changed) + " left alone because the game changed them since";
}
}  // namespace tap
