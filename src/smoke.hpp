// Judges a smoke run from its counters. Kept apart from the window so that the rules can be checked with made-up numbers.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct SmokeRun {
  static constexpr uint64_t kSoundBy = 1000, kWindow = 250;  // the scripted game is silent through field 600 and heard before 750
  static constexpr double kShare = 5;                        // per cent of a window's frames that must not be silent
  uint64_t asked = 0, fields = 0; bool paced = true; std::string error;
  bool visible = false, onScreen = false; uint64_t lit = 0, changed = 0;
  uint64_t wanted = 0, polled = 0, idle = 0, connects = 0;
  std::string silence;                                      // why there is no output, if there is none
  uint64_t calls = 0, heard = 0, heardLoud = 0, gaps = 0;   // what the audio thread took
  uint64_t fed = 0, fedLoud = 0, dropped = 0, ring = 0;     // what the game gave, and the most that may lie between the two
  uint64_t chip = 0, streamGaps = 0;
  std::vector<std::string> problems;                        // of the sound processor
  std::vector<double> share;                                // per cent not silent in each window of 250 fields, from the first

  // `share` from totals of frames taken and frames not silent. Entry 0 is the start, entry n the end of field n.
  template <class Totals> void windows(const std::vector<Totals>& at) {
    share.clear();
    for (size_t i = kWindow; i < at.size(); i += kWindow) {
      const uint64_t all = at[i][0] - at[i - kWindow][0], loud = at[i][1] - at[i - kWindow][1];
      share.push_back(all ? 100. * double(loud) / double(all) : 0);
    }
  }

  enum State { Pass, Fail, Skipped };
  struct Check { const char* name; State state; std::string detail; };

  bool startupOnly() const { return asked < kSoundBy; }
  std::vector<Check> checks() const {
    std::vector<Check> o;
    auto text = [](const char* f, auto... a) { char b[200]; std::snprintf(b, sizeof b, f, a...); return std::string(b); };
    auto check = [&](const char* name, bool ok, std::string detail) { o.push_back({name, ok ? Pass : Fail, std::move(detail)}); };
    auto skip = [&](const char* name, const char* why) { o.push_back({name, Skipped, why}); };
    using ull = unsigned long long;
    const double due = double(fields) * 960;
    check("completed", error.empty() && fields >= asked, error.empty() ? text("%llu of %llu fields", ull(fields), ull(asked)) : error);
    check("window", visible && onScreen, text("visible %d, listed on screen %d", visible, onScreen));
    check("picture", lit > 0 && changed > 2, text("%llu readings with a picture, %llu changes", ull(lit), ull(changed)));
    check("inputs", polled > 0 && polled == wanted, text("%llu of %llu", ull(polled), ull(wanted)));
    check("reconnect", idle > 0 && connects >= 2, text("%llu fields without a controller, %llu connections", ull(idle), ull(connects)));
    check("sound chip", double(chip) >= due * 0.95 && double(chip) <= due * 1.05 + 960, text("%llu frames, %.0f expected", ull(chip), due));
    std::string all; for (auto& p : problems) all += (all.empty() ? "" : "; ") + p;
    check("sound processor", problems.empty(), problems.empty() ? "no problems" : all);
    check("sound streams", !streamGaps, text("%llu frames without data", ull(streamGaps)));
    check("audio output", silence.empty() && calls > 0 && (!paced || double(heard) >= due * 0.95), silence.empty() ? text("%llu calls took %llu frames", ull(calls), ull(heard)) : silence);
    check("audio delivery", fed + dropped == chip && heard <= fed && fed - heard <= ring && heardLoud <= fedLoud && fedLoud - heardLoud <= ring,
          text("chip %llu, given %llu, taken %llu; not silent %llu given, %llu taken", ull(chip), ull(fed), ull(heard), ull(fedLoud), ull(heardLoud)));
    if (paced) {
      check("audio drops", !dropped, text("%llu frames", ull(dropped)));
      check("audio gaps", !gaps, text("%llu", ull(gaps)));
    } else { skip("audio drops", "expected without pacing"); skip("audio gaps", "expected without pacing"); }
    if (startupOnly()) skip("audible sound", "the run ends before the game is expected to be heard");
    else {
      std::string quiet; size_t n = 0; const size_t first = kSoundBy / kWindow - 1, needed = asked / kWindow - first;
      for (size_t i = first; i < share.size(); i++, n++) if (share[i] < kShare) quiet += text(" %zu-%zu", i * kWindow + 1, (i + 1) * kWindow);
      check("audible sound", n >= needed && quiet.empty(), quiet.empty() ? text("%llu frames not silent, %zu of %zu windows checked", ull(heardLoud), n, needed) : "too quiet in fields" + quiet);
    }
    return o;
  }
  bool passed() const { for (auto& c : checks()) if (c.state == Fail) return false; return true; }
  void print() const {
    std::string bad;
    for (auto& c : checks()) {
      std::printf("smoke: check %-16s %-11s %s\n", c.name, c.state == Pass ? "ok" : c.state == Fail ? "FAILED" : "not checked", c.detail.c_str());
      if (c.state == Fail) bad += std::string(bad.empty() ? "" : ", ") + c.name;
    }
    std::printf("smoke: result=%s%s%s\n", bad.empty() ? "PASS" : "FAIL: ", bad.c_str(), bad.empty() && startupOnly() ? " (startup only, audible sound not checked)" : "");
  }
};
