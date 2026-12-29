// Runs the translated game natively, without the reference interpreter, for long progressions driven by a timed input script.
//   play <elf> <disc.iso> <last-field> <output-dir> [input-script] [field,field...]
// For every listed field the GS commands leading up to it are written to <output-dir>/<field>.bin for the Metal renderer.
#include <cfenv>
#include <chrono>
#include <csignal>
#include <thread>

#include "branch.hpp"
#include "gamepad.hpp"
#include "kernel.hpp"
#include "program.hpp"
using namespace ee;

// What the sound chip did since the last report, by source. Percentages are of the frames it put out.
static struct { u64 loud = 0, frames = 0; s32 peak = 0; double power = 0, steps = 0, seam[256]{}; u64 total = 0; } gHeard;  // `seam`: how much the signal moves, by position in a stream block
static void sound(Ctx& c) {
  auto& k = K(c);
  if (!k.sound) return;
  static u64 last[10]{};
  auto& s = k.sound->spu;
  const u64 now[10] = {s.keyed, s.voiced[0], s.voiced[1], s.played[0], s.played[1], s.starved, s.clipped, k.sound->steps, k.sound->texts, s.frames};
  const double all = std::max<double>(1, double(now[9] - last[9])) / 100;
  std::printf("  sound: loud=%.0f%% peak=%d rms=%.0f voices_started=%llu voices=%.0f%%/%.0f%% stream=%.0f%%/%.0f%% stream_gaps=%llu clipped=%llu instructions=%.1fM\n",
              100. * double(gHeard.loud) / double(std::max<u64>(1, gHeard.frames)), gHeard.peak, std::sqrt(gHeard.power / double(std::max<u64>(1, gHeard.frames * 2))), now[0] - last[0],
              double(now[1] - last[1]) / all, double(now[2] - last[2]) / all, double(now[3] - last[3]) / all, double(now[4] - last[4]) / all, now[5] - last[5], now[6] - last[6], double(now[7] - last[7]) / 1e6);
  // White noise moves by twice its power from frame to frame, music by a small part of it. A seam at block edges would stand out.
  if (gHeard.power > 0) std::printf("  signal: roughness=%.3f worst_block_position=%.2fx\n", gHeard.steps / gHeard.power, *std::max_element(gHeard.seam, gHeard.seam + 256) * 256 / std::max(gHeard.steps, 1.));
  std::memcpy(last, now, sizeof now); const u64 total = gHeard.total; gHeard = {}; gHeard.total = total;
}
static void progress(Ctx& c) {
  static u64 last[5]{}, lastBlocks = 0; static auto since = std::chrono::steady_clock::now();
  auto& k = K(c);
  const u64 every = 100;
  if (k.vblanks % every) return;
  const u64 now[5] = {k.gif.prims, k.gif.kicks, k.gif.imageQw, k.vuStarts, k.discSectors};
  auto t = std::chrono::steady_clock::now();
  std::printf("field %llu: per field blocks=%llu prims=%llu vertices=%llu image_qw=%llu vu1=%llu; disc_sectors=+%llu wall=%.1fs\n", k.vblanks, (c.blocks - lastBlocks) / every,
              (now[0] - last[0]) / every, (now[1] - last[1]) / every, (now[2] - last[2]) / every, (now[3] - last[3]) / every, now[4] - last[4],
              std::chrono::duration<double>(t - since).count());
  sound(c);
  std::fflush(stdout);
  std::memcpy(last, now, sizeof now); lastBlocks = c.blocks; since = t;
}

int main(int argc, char** argv) try {
  if (argc == 3 && std::string(argv[1]) == "check") {  // self-authored device checks, without game data; argv[2] is a scratch folder to create and remove
    std::fesetround(FE_TOWARDZERO);
    const std::pair<const char*, bool> r[] = {{"vector unit 1", vu1Check()}, {"image unit", ipuCheck()}, {"memory card", cardCheck(argv[2])}, {"Mac gamepad", gamepadCheck()},
                                              {"sound chip", spu2Check()}, {"sound processor", iopCheck()}};
    bool all = true;
    for (auto& [n, ok] : r) { std::printf("%-14s %s\n", n, ok ? "PASS" : "FAIL"); all &= ok; }
    return all ? 0 : 1;
  }
  if (argc < 5) fail("usage: play <elf> <disc.iso> <last-field> <output-dir> [input-script] [field,field...]");
  std::fesetround(FE_TOWARDZERO);
  MappedFile file(argv[1]), image(argv[2]);
  Elf elf(file.bytes());
  if (elf.entry != ee_entry_pc) fail("ELF does not match the generated module");
  Iso disc(image.bytes()); gDisc = &disc;
  PadScript script; script.parse(argc > 5 ? argv[5] : "");
  const char* live = std::getenv("PAD");  // a controller connected to the Mac plays along with the script, at the speed of a console at most
  const bool gamepad = live && *live;
  auto due = std::chrono::steady_clock::now();
  gPadInput = [&](u64 field) {
    PadInput in = script.at(field), hand;
    if (!gamepad) return in;
    due = std::max(due + std::chrono::milliseconds(20), std::chrono::steady_clock::now() - std::chrono::milliseconds(200));
    std::this_thread::sleep_until(due);
    static int was = -1;
    const int now = gamepadRead(hand);
    if (now != was) { std::printf("field %llu: %s controller connected to the Mac\n", field, now ? "a" : "no"); std::fflush(stdout); was = now; }
    if (!now) return in;
    in.buttons |= hand.buttons;
    if (in.lx == 128 && in.ly == 128) in.lx = hand.lx, in.ly = hand.ly;
    if (in.rx == 128 && in.ry == 128) in.rx = hand.rx, in.ry = hand.ry;
    return in;
  };
  gOnSound = [](const s16* p, size_t n) {
    static s16 was[2]{};
    for (size_t i = 0; i < n; i++, p += 2) {
      const double d = double(p[0] - was[0]) * (p[0] - was[0]) + double(p[1] - was[1]) * (p[1] - was[1]); was[0] = p[0]; was[1] = p[1];
      gHeard.steps += d; gHeard.seam[(gHeard.total++) & 255] += d; gHeard.loud += p[0] || p[1]; gHeard.peak = std::max({gHeard.peak, std::abs(p[0]), std::abs(p[1])}); gHeard.power += p[0] * p[0] + p[1] * p[1]; }
    gHeard.frames += n;
  };
  std::set<u64> shots;
  for (const char* q = argc > 6 ? argv[6] : ""; *q;) { char* e; shots.insert(std::strtoull(q, &e, 10)); q = *e ? e + 1 : e; }
  gStopField = std::stoull(argv[3]);

  Ctx c;
  for (auto& s : elf.segs) if (!s.data.empty()) std::memcpy(&c.ram[s.va], s.data.data(), s.data.size());
  boot(c);
  c.budget = 1ll << 60; c.verbose = std::getenv("NOTES") != nullptr;
  c.r[31].d[0] = sx(kSentinel); c.r[29].d[0] = 0x01FF0000; c.pc = elf.entry;
  if (const char* dir = std::getenv("CARD"); dir && *dir) K(c).card.load(dir, true);
  auto& gif = K(c).gif;
  gif.begin(); gif.recording = false;
  Branches branches;
  if (const char* b = std::getenv("BRANCH"); b && *b) { branches.parse(b); shots.insert(branches.at + branches.length); }
  const char* l = std::getenv("LEAD");
  const u64 lead = l && *l ? std::stoull(l) : 8;  // fields recorded before a requested one, so that frames built over several fields are complete
  gOnField = [&](Ctx& x) {
    auto& k = K(x);
    if (branches.me < 0) progress(x);
    const bool last = branches.field(x, script);
    if (auto next = shots.lower_bound(k.vblanks); next != shots.end()) {
      if (!k.gif.recording && *next - k.vblanks <= lead) k.gif.start();
      if (*next == k.vblanks) {
        k.gif.save((std::string(argv[4]) + "/" + std::to_string(k.vblanks) + (branches.me < 0 ? "" : "-" + std::to_string(branches.me)) + ".bin").c_str());
        k.gif.recording = false;
      }
    }
    if (last && branches.me >= 0) { std::fflush(stdout); _exit(0); }
    if (last) { branches.report(); x.halt(Stop::Budget, x.pc); }
  };
  while (c.stop == Stop::None) {
    if (eeKernelPc(c)) continue;
    Fn f = ee_lookup(c.pc);
    if (!f) c.halt(c.pc == kSentinel ? Stop::Returned : Stop::Undiscovered, c.pc); else f(c);
  }
  auto& k = K(c);
  std::printf("image unit commands:"); for (int i = 0; i < 10; i++) std::printf(" %d=%llu", i, k.ipu.commands[i]);
  std::printf(" blocks=%llu errors=%llu\n", k.ipu.blocks, k.ipu.errors);
  if (k.card.present) std::printf("card: entries=%zu free_kb=%u bytes_written=%llu bytes_read=%llu refused_names=%llu\n", k.card.nodes.size(), k.card.room(), k.card.written, k.card.reads, k.card.refused);
  std::printf("stop=\"%s\" at 0x%08x info=0x%x fields=%llu blocks=%llu ra=0x%08x thread=%d\n", stopName(c.stop), c.stopPc, c.stopInfo, k.vblanks, c.blocks, c.r[31].w[0], k.cur);
  if (!c.verbose) for (auto& [n, count] : k.notes) if (n.find("sound processor") != n.npos || n.find("not ") != n.npos || n.find("unknown") != n.npos || n.find("unsupported") != n.npos) std::printf("  note x%llu: %.200s\n", count, n.c_str());
  return c.stop == Stop::Budget ? 0 : 1;
} catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 2; }
