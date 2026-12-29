#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>

#include "pad.hpp"

namespace ee {
// For command line programs: turns the run loop itself. False when no controller is connected to the Mac.
bool gamepadRead(PadInput& out);
bool gamepadCheck();

// For applications with a running main loop. `gamepadWatch` follows controllers as they come and go and reports the name of the one
// in use, or an empty one, on the main thread; `gamepadPoll` may be called from any thread.
void gamepadWatch(std::function<void(const std::string& name)> changed);
bool gamepadPoll(PadInput& out);
// A software controller for tests, announced to the application the way the system announces a real one.
void gamepadSoftConnect(bool connected);
void gamepadSoftSet(const PadInput& in);
}  // namespace ee
