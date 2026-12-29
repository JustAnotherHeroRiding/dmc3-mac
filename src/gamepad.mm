// A controller connected to the Mac, read through the GameController framework and turned into the state of the pad in port 1.
// Buttons go by position: the lower face button is cross, the upper one triangle, and so on.
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

#include <mutex>

#include "gamepad.hpp"

namespace ee {
static PadInput translate(GCExtendedGamepad* g) {
  PadInput o;
  auto axis = [](float v) { return u8(std::clamp(128 + int(std::lround(v * 128)), 0, 255)); };
  const std::pair<GCControllerButtonInput*, const char*> map[] = {
      {g.buttonA, "cross"}, {g.buttonB, "circle"}, {g.buttonX, "square"}, {g.buttonY, "triangle"},
      {g.dpad.up, "up"}, {g.dpad.down, "down"}, {g.dpad.left, "left"}, {g.dpad.right, "right"},
      {g.leftShoulder, "l1"}, {g.rightShoulder, "r1"}, {g.leftTrigger, "l2"}, {g.rightTrigger, "r2"},
      {g.leftThumbstickButton, "l3"}, {g.rightThumbstickButton, "r3"}, {g.buttonMenu, "start"}, {g.buttonOptions, "select"}};
  for (auto& [button, name] : map)
    if (button.value > 0.25f) for (u32 b = 0; b < 16; b++) if (!std::strcmp(kButtons[b], name)) o.buttons |= u16(1u << b);
  o.lx = axis(g.leftThumbstick.xAxis.value); o.ly = axis(-g.leftThumbstick.yAxis.value);  // up is 0 on the console
  o.rx = axis(g.rightThumbstick.xAxis.value); o.ry = axis(-g.rightThumbstick.yAxis.value);
  return o;
}

bool gamepadRead(PadInput& out) {
  @autoreleasepool {
    static const bool once = [] { if (@available(macOS 11.3, *)) GCController.shouldMonitorBackgroundEvents = YES; return true; }();
    (void)once;
    // Connections and values are delivered by the run loop, which nothing else turns in a command line program.
    while (CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0, true) == kCFRunLoopRunHandledSource) {}
    for (GCController* c in GCController.controllers) if (c.extendedGamepad) { out = translate(c.extendedGamepad); return true; }
    return false;
  }
}

static std::mutex gLock;
static GCController *gCurrent = nil, *gSoft = nil;
static std::function<void(const std::string&)> gChanged;

static void adopt(GCController* c) {
  { std::lock_guard l(gLock); gCurrent = c; }
  NSString* name = c.vendorName ?: @"Controller";
  if (gChanged) gChanged(c ? name.UTF8String : "");
}
void gamepadWatch(std::function<void(const std::string&)> changed) {
  gChanged = std::move(changed);
  NSNotificationCenter* center = NSNotificationCenter.defaultCenter;
  [center addObserverForName:GCControllerDidConnectNotification object:nil queue:NSOperationQueue.mainQueue usingBlock:^(NSNotification* n) {
    GCController* c = n.object;
    if (c.extendedGamepad) adopt(c);  // the newest one plays
  }];
  [center addObserverForName:GCControllerDidDisconnectNotification object:nil queue:NSOperationQueue.mainQueue usingBlock:^(NSNotification* n) {
    if (n.object != gCurrent) return;
    GCController* other = nil;
    for (GCController* c in GCController.controllers) if (c != n.object && c.extendedGamepad) other = c;
    adopt(other);
  }];
  GCController* first = nil;
  for (GCController* c in GCController.controllers) if (c.extendedGamepad) first = c;
  adopt(first);
}
bool gamepadPoll(PadInput& out) {
  @autoreleasepool {
    std::lock_guard l(gLock);
    if (!gCurrent) return false;
    out = translate(gCurrent.extendedGamepad);
    return true;
  }
}
void gamepadSoftConnect(bool connected) {
  if (!gSoft) gSoft = [GCController controllerWithExtendedGamepad];
  [NSNotificationCenter.defaultCenter postNotificationName:connected ? GCControllerDidConnectNotification : GCControllerDidDisconnectNotification object:gSoft];
}
void gamepadSoftSet(const PadInput& in) {
  @autoreleasepool {
    GCExtendedGamepad* g = gSoft.extendedGamepad;
    if (!g) return;
    auto on = [&](const char* n) { for (u32 b = 0; b < 16; b++) if (!std::strcmp(kButtons[b], n)) return float(in.buttons >> b & 1); return 0.f; };
    [g.buttonA setValue:on("cross")]; [g.buttonB setValue:on("circle")]; [g.buttonX setValue:on("square")]; [g.buttonY setValue:on("triangle")];
    [g.leftShoulder setValue:on("l1")]; [g.rightShoulder setValue:on("r1")]; [g.leftTrigger setValue:on("l2")]; [g.rightTrigger setValue:on("r2")];
    [g.leftThumbstickButton setValue:on("l3")]; [g.rightThumbstickButton setValue:on("r3")]; [g.buttonMenu setValue:on("start")]; [g.buttonOptions setValue:on("select")];
    [g.dpad setValueForXAxis:on("right") - on("left") yAxis:on("up") - on("down")];
    auto axis = [](u8 v) { return v == 255 ? 1.f : float(int(v) - 128) / 128; };
    [g.leftThumbstick setValueForXAxis:axis(in.lx) yAxis:-axis(in.ly)]; [g.rightThumbstick setValueForXAxis:axis(in.rx) yAxis:-axis(in.ry)];
  }
}

// Drives a software controller of the framework, so the mapping is checked without hardware.
bool gamepadCheck() {
  @autoreleasepool {
    GCExtendedGamepad* g = [GCController controllerWithExtendedGamepad].extendedGamepad;
    if (!g) return false;
    auto bit = [](const char* n) { for (u32 b = 0; b < 16; b++) if (!std::strcmp(kButtons[b], n)) return u16(1u << b); return u16(0); };
    PadInput p = translate(g);
    bool ok = !p.buttons && p.lx == 128 && p.ly == 128 && p.rx == 128 && p.ry == 128;
    auto press = [&](GCControllerButtonInput* b, const char* n) {
      if (!b) return;  // not every profile has the optional ones
      [b setValue:1]; ok &= translate(g).buttons == bit(n);
      [b setValue:0]; ok &= translate(g).buttons == 0;
    };
    press(g.buttonA, "cross"); press(g.buttonB, "circle"); press(g.buttonX, "square"); press(g.buttonY, "triangle");
    press(g.leftShoulder, "l1"); press(g.rightShoulder, "r1"); press(g.leftTrigger, "l2"); press(g.rightTrigger, "r2");
    press(g.leftThumbstickButton, "l3"); press(g.rightThumbstickButton, "r3"); press(g.buttonMenu, "start"); press(g.buttonOptions, "select");
    [g.dpad setValueForXAxis:-1 yAxis:0]; ok &= translate(g).buttons == bit("left");
    [g.dpad setValueForXAxis:0 yAxis:1]; ok &= translate(g).buttons == bit("up");
    [g.dpad setValueForXAxis:0 yAxis:0];
    [g.leftThumbstick setValueForXAxis:-1 yAxis:1]; [g.rightThumbstick setValueForXAxis:1 yAxis:-1];
    p = translate(g); ok &= p.lx == 0 && p.ly == 0 && p.rx == 255 && p.ry == 255 && !p.buttons;
    return ok;
  }
}
}  // namespace ee
