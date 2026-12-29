// The translated game as one object the window can start, feed and stop. Keeps the kernel model out of the user interface code.
#pragma once
#include <array>
#include <atomic>
#include <functional>
#include <string>
#include <vector>

#include "pace.hpp"
#include "pad.hpp"

namespace ee {
struct Game {
  std::string elf, disc, card;                    // files of the game and the folder of the memory card, empty for none
  std::function<PadInput(u64 field)> input;       // asked once per display field, on the thread that called `run`
  std::function<void(std::vector<u64>&&)> field;  // the GS commands of every field, in order; may block to hold the game back
  std::function<void(const s16*, size_t)> sound;  // stereo frames at 48000 Hz, some every half millisecond of game time
  std::function<Pace(bool film)> pace;            // timing of a paced field; `film` while the game plays one
  std::function<void(const std::string&)> soundProblem;  // each kind of fault of the sound processor once; `run` ends when one stops it
  struct { u64 voices = 0, voiceFrames = 0, streamFrames = 0, streamGaps = 0, clipped = 0, limited = 0, frames = 0; } chip;  // totals, valid after `run`
  std::array<u64, 3> spent() const;               // on the game's thread: nanoseconds so far in the image unit, disc requests and sound
  bool paced = true;                              // 50 fields per second at most
  std::atomic<bool> stop{false};
  std::atomic<float> wideScale{1.0f};             // horizontal scale for a camera that fills a wider picture: 4/3 over its aspect, 1 for 4:3
  std::atomic<u64> fields{0};

  // Runs until `stop` is set. Returns an empty string then, or what went wrong. Needs a stack of some megabytes.
  std::string run();
};
}  // namespace ee
