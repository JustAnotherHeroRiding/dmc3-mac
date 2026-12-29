// Checks of the sound path with made-up input: the chip, the sound processor, the pacing with its ring, the queue of fields and the
// verdict of the smoke run. Contains and runs no game code, opens no window and no audio device.
#include <cfenv>
#include <memory>
#include <thread>

#include "audio_out.hpp"
#include "iop.hpp"
#include "smoke.hpp"
using namespace ee;

static bool gAll = true;
static void result(const char* name, bool ok, const std::string& detail = "") { std::printf("%-34s %s  %s\n", name, ok ? "PASS" : "FAIL", detail.c_str()); gAll &= ok; }
template <class... A> static std::string text(const char* f, A... a) { char b[300]; std::snprintf(b, sizeof b, f, a...); return b; }

// A game thread and an audio thread in simulated time. `work` gives a field's cost in milliseconds, `film` its kind.
struct Sim {
  std::unique_ptr<AudioOut> out = std::make_unique<AudioOut>();
  Schedule schedule; int64_t now = 0, nextCall = 0; uint32_t slice = 512; double drift = 1; uint64_t field = 0;
  double low = 1e9, high = 0, sync = 0; std::vector<float> buffer = std::vector<float>(1 << 14);
  double raw() const { return double(out->fed.frames - out->heard.frames) / 48; }
  void until(int64_t t) { for (; nextCall <= t; nextCall += int64_t(slice / 48. * 1000 * drift)) out->fill(buffer.data(), slice); now = std::max(now, t); }
  void run(uint64_t fields, double (*work)(uint64_t), bool film) {
    low = 1e9; high = sync = 0;
    for (uint64_t i = 0; i < fields; i++, field++) {
      const int64_t begin = now, cost = int64_t(work(i) * 1000);  // the sound arrives in pieces while the field is computed
      const std::vector<int16_t> s(96 * 2, 1000);
      for (int k = 1; k <= 10; k++) { until(begin + cost * k / 10); out->put(s.data(), 96); }
      const double wait = raw() - out->ahead();  // how long after its picture this field's sound is heard
      if (i > 20) sync = std::max(sync, std::fabs(wait - 64));
      low = std::min(low, raw()); high = std::max(high, raw());
      until(std::max(now, schedule.next(now, out->pace(film))));
    }
  }
};

static void pacing() {
  auto light = [](uint64_t) { return 8.; };
  Sim s;
  s.run(500, light, false);
  result("steady play", !s.out->heard.gaps && s.high < 90, text("ring %.0f-%.0f ms, gaps %llu", s.low, s.high, u64(s.out->heard.gaps)));
  s.run(1000, [](uint64_t i) { return i >= 75 && i % 25 == 0 ? 150. : i % 6 == 0 ? 50. : 6.; }, true);  // as close together as measured
  result("film with 150 ms stalls", !s.out->heard.gaps && s.high < 260, text("ring %.0f-%.0f ms, gaps %llu", s.low, s.high, u64(s.out->heard.gaps)));
  s.run(120, light, false);
  const double left = s.raw();
  s.run(500, light, false);
  result("back to the usual delay", !s.out->heard.gaps && left < 85 && s.high < 90, text("after 120 fields %.0f ms, then %.0f-%.0f ms, picture and sound move by %.0f ms at most", left, s.low, s.high, s.sync));
  Sim g; g.run(300, light, false);
  g.run(60, [](uint64_t i) { return i == 5 ? 150. : 8.; }, false);
  const double peak = g.high; g.run(200, light, false);
  result("stall in play, no excess after", g.out->heard.gaps == 1 && peak < 100 && g.high < 90, text("gaps %llu, ring at most %.0f ms after it, then %.0f-%.0f ms", u64(g.out->heard.gaps), peak, g.low, g.high));
  Sim o; o.run(300, light, false); o.run(500, [](uint64_t i) { return i % 25 ? 14.5 : 55.; }, false);
  result("55 ms fields in play", !o.out->heard.gaps, text("ring %.0f-%.0f ms, gaps %llu", o.low, o.high, u64(o.out->heard.gaps)));
  bool ok = true; std::string d;
  for (double drift : {0.998, 1.002}) { Sim x; x.drift = drift; x.run(5000, light, false); ok &= !x.out->heard.gaps && !x.out->fed.dropped && x.high < 90; d += text(" %.0f-%.0f ms", x.low, x.high); }
  result("device clock off by 0.2%", ok, "ring" + d);
  Sim big; big.slice = 4096; big.run(100, light, false); const u64 before = big.out->heard.gaps; big.run(2000, light, false);
  result("device taking 4096 at a time", big.out->heard.gaps == before, text("ring %.0f-%.0f ms, gaps %llu while settling, %llu after", big.low, big.high, before, big.out->heard.gaps - before));
  Sim dead; dead.nextCall = int64_t(1) << 60; dead.run(200, light, false);
  const Pace p = dead.out->pace(false); result("stopped device is not followed", !p.nudge && p.behind == 40 && !dead.out->ahead());
}

static void films() {
  FilmWatch w; u64 blocks = 0, programs = 0; int on = -1, off = -1; bool play = false;
  for (int i = 0; i < 300; i++) if (w.field(blocks += 1000, programs) && on < 0) on = i;
  for (int i = 0; i < 40; i++) play |= !w.field(blocks, programs);  // the pause between two films
  for (int i = 0; i < 300; i++) if (!w.field(blocks, programs) && off < 0) off = i + 40;
  FilmWatch g; bool wrong = false; blocks = programs = 0;
  for (int i = 0; i < 2000; i++) wrong |= g.field(blocks += 2000, programs += 700);
  result("film recognition", on > 0 && on < 25 && !play && off < 200 && !wrong, text("on after %d fields, off after %d", on, off));
}

static void queue() {
  using Clock = std::chrono::steady_clock;
  auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  Fields f; std::vector<uint64_t> v; const auto t = Clock::now();
  for (u64 i = 0; i < 8; i++) f.push({i}, 60 + double(i) * 10);  // more than two may wait when they are held back
  const double pushed = ms(t, Clock::now()); bool order = true; double first = 0;
  for (u64 i = 0; i < 8; i++) { f.pop(v); order &= v[0] == i; if (!i) first = ms(t, Clock::now()); }
  const double last = ms(t, Clock::now());
  f.push({1}); f.push({2});
  std::thread late([&] { std::this_thread::sleep_for(std::chrono::milliseconds(30)); std::vector<uint64_t> x; f.pop(x); });
  const auto u = Clock::now(); f.push({3}); const double held = ms(u, Clock::now()); late.join();
  f.pop(v); f.push({4}, 5000); f.close();
  const auto c = Clock::now(); int rest = 0; while (f.pop(v)) rest++;
  result("queue of fields", order && pushed < 20 && first >= 60 && last >= 130 && held >= 25 && rest == 2 && ms(c, Clock::now()) < 50, text("first after %.0f ms, last %.0f, late renderer holds %.0f", first, last, held));
}

static void chip() {
  auto near = [](s32 a, s32 b) { return std::abs(a - b) <= 1; };
  const auto& k = Spu2::kernel(); bool sums = true;
  for (auto& r : k) sums &= std::abs(r[0] + r[1] + r[2] + r[3] - 0x7F80) <= 2;
  // The published table of the hardware starts with these four and is symmetric.
  result("interpolation against known values", sums && near(k[0][0], 0x12C7) && near(k[0][1], 0x59B3) && near(k[0][2], 0x1307) && near(k[0][3], -1), text("0x%x 0x%x 0x%x %d", k[0][0], k[0][1], k[0][2], k[0][3]));

  // Reverb with one comb of 256 half-rate steps and two all-pass stages of one step: an echo at a known time, unity gain for a
  // constant, and nothing before the echo.
  auto unit = [] {
    auto s = std::make_unique<Spu2>(); auto& c = s->core[0]; auto& r = c.rev; c.attr = 0x80; r.from = 0x10000; r.to = 0x12000;
    r.a[0] = r.a[1] = 1; r.a[2] = 0x200; r.a[4] = 0x100; for (u32 i : {3u, 10u, 11u}) r.a[i] = 0x1000; r.a[8] = r.a[9] = r.a[16] = r.a[17] = r.a[5] = 0x1800;
    r.a[18] = 0x400; r.a[20] = 0x500; r.a[19] = 0x1400; r.a[21] = 0x1500; r.v[0] = r.v[1] = r.v[8] = r.v[9] = 0x7FFF;
    return s;
  };
  auto s = unit(); s32 o[2], top = 0, early = 0; int at = 0; bool right = false;
  for (int i = 0; i < 2000; i++) { s->reverb(s->core[0], i < 2 ? 12000 : 0, 0, o); if (i < 480) early = std::max(early, std::abs(o[0])); if (std::abs(o[0]) > top) top = std::abs(o[0]), at = i; right |= o[1] != 0; }
  auto d = unit(); for (int i = 0; i < 2500; i++) d->reverb(d->core[0], 8000, 0, o);
  result("reverb echo and gain", early == 0 && at >= 548 && at <= 560 && top > 8000 && top < 14000 && !right && o[0] > 7900 && o[0] <= 8010, text("echo at frame %d of %d, constant 8000 gives %d", at, top, o[0]));

  // A stream whose data comes late must pause, keep its order and never repeat a half. Block n holds the value 100 + n.
  Spu2 l; l.write(0x788, 0x3FFF); l.write(0x78A, 0x3FFF); l.write(0x794, 0x7FFF); l.write(0x796, 0x7FFF); l.write(0x598, 0xFFC);
  int given = 0, tick = 0; auto ready = [&] { return given < 4 ? true : given < 5 ? tick > 1100 : given < 20 ? tick > 1500 + given * 256 : false; };
  l.feed = [&](u32 c, u32 h) { if (c != 1 || !ready()) return false; for (u32 i = 0; i < 256; i++) l.mem[0x2400 + h * 256 + i] = l.mem[0x2600 + h * 256 + i] = s16(1000 + given * 100); given++; return true; };
  l.write(0x5B0, 2); u32 played[20]{}, silent = 0; int last = -1; bool order = true;
  for (; tick < 9000; tick++) { l.out.clear(); l.tick(); const s32 v = l.out[0]; if (!v) { silent++; continue; } const int n = (v + 50 - 1000) / 100; if (n < 0 || n > 19) { order = false; break; } order &= n == last || n == last + 1; last = n; played[n]++; }
  bool whole = true; for (u32 n : played) whole &= n == 256;
  result("late stream data", order && whole && silent == l.starved, text("20 blocks in order and once each: %d, %u silent frames, %llu counted", order && whole, silent, l.starved));
}

static void processor() {
  std::vector<u8> ram(Iop::kSize); Iop p(ram, 0); u32 heap = 0x80000; p.alloc = [&](u32 n) { const u32 a = heap; heap += n; return a; };
  p.threads.push_back({}); auto& t = p.threads[1]; t.status = Iop::Dormant; t.entry = 0x1000; t.stack = 0x3000; t.size = 0x1000; t.first = 20;
  p.store(0x1000, 0x3C08FF00u); p.store(0x1004, 0x01000008u); p.begin(1, 0);  // jumps outside memory
  p.run(100000); const u64 frames = p.spu.frames; p.run(200000);
  result("faulty module stops cleanly", p.dead && p.problems.size() == 1 && p.now == 200000 && p.spu.frames == frames, p.problems.empty() ? "" : p.problems.begin()->first);

  // A harmless problem is told once and does not end the run. A fatal one does, even when its text has been told before.
  Iop q(ram, 0); std::map<std::string, u64> notes; int told = 0; auto tell = [&](const std::string&) { told++; };
  q.problem("jump to 0x%08x", 0x123); bool ok = q.faults(notes, tell) && told == 1;
  q.problem("jump to 0x%08x", 0x123); ok &= q.faults(notes, tell) && told == 1 && q.fatal.empty();
  q.die("jump to 0x%08x", 0x123); ok &= !q.faults(notes, tell) && told == 1 && q.fatal == "jump to 0x00000123" && !q.faults(notes, tell);
  result("fatal and harmless problems", ok && notes.size() == 1 && notes.begin()->second == 3, q.fatal);
}

// Counters as measured: a run of 600 fields, silent as the game is by then, and one of 3500.
static void verdicts() {
  SmokeRun a; a.asked = a.fields = 600; a.visible = a.onScreen = true; a.lit = 18; a.changed = 7; a.wanted = a.polled = 10; a.idle = 54; a.connects = 2;
  a.calls = 1100; a.chip = a.fed = 575000; a.heard = 572000; a.ring = 32768; a.share = {0, 0};
  SmokeRun b = a; b.asked = b.fields = 3500; b.lit = 118; b.changed = 96; b.wanted = b.polled = 364; b.calls = 6568; b.chip = b.fed = 3354168; b.heard = 3351278; b.fedLoud = 2409628; b.heardLoud = 2406738;
  b.share = {0, 0, 18, 40, 91, 100, 54, 100, 100, 100, 100, 100, 100, 100};
  auto fails = [](SmokeRun r, auto change, const char* want) { change(r); std::string bad; for (auto& c : r.checks()) if (c.state == SmokeRun::Fail) bad += std::string(bad.empty() ? "" : ",") + c.name; if (bad != want) std::printf("  expected \"%s\", found \"%s\"\n", want, bad.c_str()); return bad == want && r.passed() == bad.empty(); };
  bool ok = a.startupOnly() && !b.startupOnly();
  ok &= fails(a, [](SmokeRun&) {}, "") && fails(b, [](SmokeRun&) {}, "");
  ok &= fails(b, [](SmokeRun& r) { r.share.assign(14, 0); r.heardLoud = r.fedLoud = 0; }, "audible sound");          // a silent long run
  ok &= fails(b, [](SmokeRun& r) { r.share[8] = 1; }, "audible sound");                                               // sound lost for a while
  ok &= fails(b, [](SmokeRun& r) { r.share.resize(5); }, "audible sound");
  ok &= fails(b, [](SmokeRun& r) { r.gaps = 1; }, "audio gaps") && fails(b, [](SmokeRun& r) { r.dropped = 100; r.fed -= 100; }, "audio drops");
  ok &= fails(b, [](SmokeRun& r) { r.dropped = 100; r.gaps = 3; r.fed -= 100; r.paced = false; }, "") && fails(b, [](SmokeRun& r) { r.streamGaps = 9; }, "sound streams");
  ok &= fails(b, [](SmokeRun& r) { r.problems = {"jump"}; r.error = "The game's sound processor stopped: jump"; r.fields = 2000; r.chip = r.fed = r.heard = 1920000; r.fedLoud = r.heardLoud = 1500000; r.share.resize(8); }, "completed,sound processor,audible sound");
  ok &= fails(a, [](SmokeRun& r) { r.calls = r.heard = 0; r.silence = "no device"; }, "audio output,audio delivery") && fails(a, [](SmokeRun& r) { r.polled = 9; }, "inputs");
  ok &= fails(a, [](SmokeRun& r) { r.fields = 13; r.chip = r.fed = r.heard = 12480; r.visible = r.onScreen = false; r.lit = 0; r.wanted = r.polled = 0; r.idle = 0; r.connects = 1; }, "completed,window,picture,inputs,reconnect");
  ok &= fails(b, [](SmokeRun& r) { r.error = "stopped"; }, "completed");
  result("verdict of the smoke run", ok);

  // Snapshots as the window keeps them: one before the first field and one after each, heard after field 640 and until `end`.
  using Totals = std::array<uint64_t, 5>;
  auto snapshots = [](u64 fields, u64 end) { std::vector<Totals> v(1); for (u64 n = 1; n <= fields; n++) { Totals t = v.back(); t[0] += 960; if (n > 640 && n <= end) t[1] += 960; v.push_back(t); } return v; };
  bool exact = true;
  for (u64 n : {1000, 3500}) {
    SmokeRun r = b; r.asked = r.fields = n; r.chip = r.fed = r.heard = n * 960; r.fedLoud = r.heardLoud = (n - 640) * 960;
    exact &= fails(r, [&](SmokeRun& x) { x.windows(snapshots(n, n)); }, "") && fails(r, [&](SmokeRun& x) { x.windows(snapshots(n + 3, n)); }, "");
    exact &= fails(r, [&](SmokeRun& x) { x.windows(snapshots(n, n - 250)); }, "audible sound");        // the last window silent
    exact &= fails(r, [&](SmokeRun& x) { x.windows(snapshots(n - 1, n)); }, "audible sound");          // the last window incomplete
    r.windows(snapshots(n, n)); exact &= r.share.size() == n / 250 && r.share[1] == 0 && r.share.back() == 100;
  }
  SmokeRun none = a; none.windows(std::vector<Totals>{}); exact &= none.share.empty(); none.windows(snapshots(0, 0)); exact &= none.share.empty(); none.windows(snapshots(13, 13)); exact &= none.share.empty();
  result("windows of 1000 and 3500 fields", exact);
}

int main() {
  result("sound chip", spu2Check()); result("sound processor", iopCheck());
  std::fesetround(FE_TOWARDZERO);  // as on the game thread
  result("both, rounding toward zero", spu2Check() && iopCheck());
  chip(); processor(); films(); pacing(); queue(); verdicts();
  return gAll ? 0 : 1;
}
