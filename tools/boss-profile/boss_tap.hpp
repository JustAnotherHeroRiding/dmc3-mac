// What the harness sees of the running game's machine. Everything except `install` is for use while the game is paused.
#pragma once
#include <functional>
#include <string>

#include "game.hpp"

namespace tap {
using ee::u8; using ee::u32; using ee::u64;
struct Counters {  // totals since power-on
  u64 programs = 0, pairs = 0, kicks = 0;     // VU1
  u64 compiledPairs = 0, compiledCalls = 0;   // only while block counting is on
  u64 imageQw = 0;                            // quadwords uploaded to the GS
  double imageUnit = 0, disc = 0, sound = 0;  // milliseconds
};
// Calls `atField` on the game thread at the end of every field, after its GS commands were handed over. To be called from the
// first Game::field callback, when Game::run has set its own hook.
void install(std::function<void(u64 field)> atField);
Counters counters();
bool countBlocks(bool on);  // false when there are no compiled blocks
const u8* ram();            // 32 MB
std::string poke(const std::string& elf, u32 at, u32 size, u32 old, u32 value);  // empty, or why it was refused
std::string unpoke();       // undoes the writes, newest first, and says what it did
}  // namespace tap
