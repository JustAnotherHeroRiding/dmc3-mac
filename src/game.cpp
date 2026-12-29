#include "game.hpp"

#include <cfenv>
#include <chrono>
#include <thread>

#include "kernel.hpp"
#include "program.hpp"

const ee::Vu1::Blocks* vuBlocks();

namespace ee {
std::array<u64, 3> Game::spent() const { return {gSpent[0], gSpent[1], gSpent[2]}; }
std::string Game::run() try {
  std::fesetround(FE_TOWARDZERO);
  MappedFile file(elf), image(disc);
  Elf program(file.bytes());
  if (program.entry != ee_entry_pc) fail("boot.elf does not match the program this application was built from");
  Iso iso(image.bytes()); gDisc = &iso;

  Ctx c;
  for (auto& s : program.segs) if (!s.data.empty()) std::memcpy(&c.ram[s.va], s.data.data(), s.data.size());
  boot(c);
  c.budget = 1ll << 60;
  c.r[31].d[0] = sx(kSentinel); c.r[29].d[0] = 0x01FF0000; c.pc = program.entry;
  auto& k = K(c);
  k.vu.blocks = vuBlocks();
  if (!card.empty()) k.card.load(card, true);
  k.gif.live = [&](std::vector<u64>&& records) { field(std::move(records)); };
  k.gif.begin();
  gPadInput = [&](u64 n) { return input(n); };
  if (sound) gOnSound = sound;
  if (soundProblem) gOnSoundProblem = soundProblem;
  using Clock = std::chrono::steady_clock;
  const auto from = Clock::now();
  Schedule schedule; FilmWatch films;
  gOnField = [&](Ctx& x) {
    auto& n = K(x);
    fields = n.vblanks;
    const float scale = wideScale;
    n.vu.wide = scale > 0 && scale < 1 ? scale : 1;
    if (stop) { x.halt(Stop::Budget, x.pc); return; }
    if (!paced) return;
    const Pace p = pace ? pace(films.field(n.ipu.blocks, n.vuStarts)) : Pace{};
    std::this_thread::sleep_until(from + std::chrono::microseconds(schedule.next(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - from).count(), p)));
  };
  while (c.stop == Stop::None) {
    if (eeKernelPc(c)) continue;
    Fn f = ee_lookup(c.pc);
    if (!f) c.halt(c.pc == kSentinel ? Stop::Returned : Stop::Undiscovered, c.pc); else f(c);
  }
  if (k.sound) { auto& s = k.sound->spu; chip = {s.keyed, s.voiced[0] + s.voiced[1], s.played[0] + s.played[1], s.starved, s.clipped, s.limited, s.frames}; }
  gOnField = nullptr; gOnSound = nullptr; gOnSoundProblem = nullptr; gPadInput = nullptr; gDisc = nullptr;
  char s[300];
  if (k.sound && k.sound->dead) {  // before `stop`: a run asked to end at the same moment has failed all the same
    std::snprintf(s, sizeof s, "The game's sound processor stopped: %s, field %llu.", k.sound->fatal.c_str(), k.vblanks);
    return s;
  }
  if (stop) return "";
  std::snprintf(s, sizeof s, "The game stopped: %s at 0x%08x (0x%x), field %llu.", stopName(c.stop), c.stopPc, c.stopInfo, k.vblanks);
  return s;
} catch (const std::exception& e) { gOnField = nullptr; gOnSound = nullptr; gOnSoundProblem = nullptr; gPadInput = nullptr; gDisc = nullptr; return e.what(); }
}  // namespace ee
