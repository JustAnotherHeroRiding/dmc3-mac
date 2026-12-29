// Plays the sound chip's output on the Mac's default output device, following it when the user picks another one. The game thread
// puts frames into a ring, the system's audio thread takes them out. That side never waits, locks, allocates or calls the system.
#pragma once
#include <AudioToolbox/AudioToolbox.h>
#include <mach/mach_time.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>

#include "pace.hpp"

class AudioOut {
 public:
  // Frames. The ring is kept about 64 ms full, and 213 ms in films, whose pictures the caller holds back by the difference.
  static constexpr uint32_t kRate = 48000, kRing = 1 << 15, kTarget = 3072, kDeep = 10240;
  // Counters for reports. Each is written by one thread only, except `peak`, which `takePeak` restarts.
  struct {
    std::atomic<uint64_t> calls{0}, frames{0}, silent{0}, gaps{0}, loud{0}, sum{0}, slowest{0}, slice{0};
    std::atomic<int> peak{0};
  } heard;
  struct { std::atomic<uint64_t> frames{0}, dropped{0}, loud{0}, sum{0}; } fed;

  AudioOut() = default;
  AudioOut(const AudioOut&) = delete;
  ~AudioOut() { stop(); }

  // Returns an empty string, or why there is no sound. The game can go on without it.
  std::string start() {
    const AudioComponentDescription d{kAudioUnitType_Output, kAudioUnitSubType_DefaultOutput, kAudioUnitManufacturer_Apple, 0, 0};
    AudioComponent c = AudioComponentFindNext(nullptr, &d);
    if (!c) return "no audio output unit";
    OSStatus e = AudioComponentInstanceNew(c, &unit_);
    AudioStreamBasicDescription f{kRate, kAudioFormatLinearPCM, kAudioFormatFlagsNativeFloatPacked, 8, 1, 8, 2, 32, 0};
    const AURenderCallbackStruct cb{render, this};
    if (!e) e = AudioUnitSetProperty(unit_, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &f, sizeof f);
    if (!e) e = AudioUnitSetProperty(unit_, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof cb);
    if (!e) e = AudioUnitInitialize(unit_);
    if (!e) e = AudioOutputUnitStart(unit_);
    if (!e) return "";
    stop();
    return "audio output failed with status " + std::to_string(int(e));
  }
  void stop() {
    if (!unit_) return;
    AudioOutputUnitStop(unit_); AudioUnitUninitialize(unit_); AudioComponentInstanceDispose(unit_);
    unit_ = nullptr;
  }

  // Game thread: takes interleaved stereo. What does not fit is dropped, which happens only when the game runs unpaced.
  void put(const int16_t* p, size_t n) {
    const uint64_t in = in_.load(std::memory_order_relaxed), room = kRing - (in - out_.load(std::memory_order_acquire));
    const size_t fit = std::min<uint64_t>(n, room);
    uint64_t loud = 0, sum = 0;
    for (size_t i = 0; i < fit; i++) {
      const int l = p[i * 2], r = p[i * 2 + 1];
      int16_t* q = ring_ + ((in + i) & (kRing - 1)) * 2; q[0] = int16_t(l); q[1] = int16_t(r);
      loud += l || r; sum += uint64_t(std::abs(l) + std::abs(r));
    }
    in_.store(in + fit, std::memory_order_release);
    add(fed.frames, fit); add(fed.dropped, n - fit); add(fed.loud, loud); add(fed.sum, sum);
  }

  // Game thread, once per field. Keeps the pace of the audio device by at most one per cent of a field. A ring that is too full, or
  // that a film wants deeper, is corrected faster: `ahead` delays the pictures by the same time, so neither can be noticed.
  // Without sound going in or being taken there is nothing to follow.
  Pace pace(bool film) {
    const uint64_t in = in_.load(std::memory_order_relaxed), calls = heard.calls.load(std::memory_order_relaxed);
    const double raw = double(in - out_.load(std::memory_order_relaxed)), base = usual();
    quiet_ = calls == calls_ ? quiet_ + 1 : 0; following_ = in != inLast_ && quiet_ < 25;
    calls_ = calls; inLast_ = in;
    if (!following_) { level_ = base; return {}; }
    level_ += (raw - level_) * 0.2;
    const double goal = film ? std::max<double>(base, kDeep) : base, off = (level_ - goal) / 48;
    return {std::fabs(off) < 10 ? std::clamp(off * 0.03, -0.2, 0.2) : std::clamp(off * 0.05, film ? -6. : -0.2, 6.), std::clamp((goal - raw) / 48, 0., 250.)};
  }
  // Game thread: milliseconds that the sound of the current field waits beyond the usual.
  double ahead() const {
    if (!following_) return 0;
    const double raw = double(in_.load(std::memory_order_relaxed) - out_.load(std::memory_order_relaxed));
    return std::clamp((std::min(raw + 960, level_) - usual()) / 48 - 8, 0., 250.);
  }
  double level() const { return level_ / 48; }  // milliseconds
  int takePeak() { return heard.peak.exchange(0, std::memory_order_relaxed); }

  // Audio thread. After running dry it fades the last value out and waits for half the target before it fades in again, so a gap
  // does not click.
  void fill(float* o, uint32_t n) {
    const uint64_t t = mach_absolute_time(), out = out_.load(std::memory_order_relaxed), have = in_.load(std::memory_order_acquire) - out;
    if (!playing_ && have >= std::max(kTarget / 2, n)) playing_ = true;
    const uint32_t use = playing_ ? uint32_t(std::min<uint64_t>(n, have)) : 0;
    uint64_t loud = 0, sum = 0; int peak = 0;
    for (uint32_t i = 0; i < use; i++) {
      const int16_t* q = ring_ + ((out + i) & (kRing - 1)) * 2;
      gain_ = std::min(1.f, gain_ + 1.f / 240);
      for (uint32_t k = 0; k < 2; k++) { o[i * 2 + k] = last_[k] = float(q[k]) / 32768 * gain_; peak = std::max(peak, std::abs(int(q[k]))); sum += uint64_t(std::abs(int(q[k]))); }
      loud += q[0] || q[1];
    }
    for (uint32_t i = use; i < n; i++) for (uint32_t k = 0; k < 2; k++) { last_[k] *= 0.98f; if (std::fabs(last_[k]) < 1e-5f) last_[k] = 0; o[i * 2 + k] = last_[k]; }
    if (playing_ && use < n) { playing_ = false; gain_ = 0; add(heard.gaps, 1); }
    out_.store(out + use, std::memory_order_release);
    add(heard.frames, use); add(heard.silent, n - use); add(heard.loud, loud); add(heard.sum, sum); add(heard.calls, 1);
    int was = heard.peak.load(std::memory_order_relaxed);  // tried twice: the other side changes it once per field at most
    if (peak > was && !heard.peak.compare_exchange_strong(was, peak, std::memory_order_relaxed) && peak > was) heard.peak.compare_exchange_strong(was, peak, std::memory_order_relaxed);
    if (n > heard.slice.load(std::memory_order_relaxed)) heard.slice.store(n, std::memory_order_relaxed);
    heard.slowest.store(std::max(heard.slowest.load(std::memory_order_relaxed), mach_absolute_time() - t), std::memory_order_relaxed);
  }

 private:
  AudioUnit unit_ = nullptr;
  int16_t ring_[kRing * 2]{};
  std::atomic<uint64_t> in_{0}, out_{0};
  // Game thread only.
  double level_ = kTarget; bool following_ = false; uint32_t quiet_ = 0; uint64_t calls_ = 0, inLast_ = 0;
  // Audio thread only.
  bool playing_ = false;
  float gain_ = 0, last_[2]{};

  // More than the target only for a device that takes large pieces.
  double usual() const { return double(std::max<uint64_t>(kTarget, std::min<uint64_t>(heard.slice.load(std::memory_order_relaxed) + 1920, kRing / 2))); }
  static void add(std::atomic<uint64_t>& a, uint64_t v) { a.store(a.load(std::memory_order_relaxed) + v, std::memory_order_relaxed); }

  static OSStatus render(void* me, AudioUnitRenderActionFlags*, const AudioTimeStamp*, UInt32, UInt32 n, AudioBufferList* to) {
    static_cast<AudioOut*>(me)->fill(static_cast<float*>(to->mBuffers[0].mData), n);
    return noErr;
  }
};
