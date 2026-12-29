// The game in a window. Three threads: the game runs and paces itself, the renderer turns its GS commands into pictures, and the
// main thread shows the newest picture at every refresh of the screen and collects input. None waits for the main thread.
// Sound goes from the game thread straight to the system's audio thread.
//   DMC3 [--data <folder>] [--card <folder>]
//   DMC3 --smoke <fields> --input <script> [--unpaced]    plays by itself through a software controller, reports and quits
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>

#include <chrono>
#include <mutex>

#include "audio_out.hpp"
#include "game.hpp"
#include "gamepad.hpp"
#include "gs_renderer.hpp"
#include "smoke.hpp"

using ee::PadInput;
using Clock = std::chrono::steady_clock;

struct Options {
  std::string data, card, input;
  u64 smoke = 0;
  bool unpaced = false;
};
static Options gOptions;

// Finished pictures on their way from the renderer to the window. A picture is reused only when it is neither the newest one nor
// in use by either side.
class Pictures {
  struct Slot { id<MTLTexture> texture; u32 users = 0; bool wide = false; };  // wide: shown in the shape of its pixels, else as 4:3
  std::mutex lock_;
  Slot slot_[8];
  int newest_ = -1;

 public:
  u64 made = 0;  // under the lock as well; read after the threads ended or through `count`
  u64 count() { std::lock_guard l(lock_); return made; }
  int claim(id<MTLDevice> dev, u32 w, u32 h, bool wide, id<MTLTexture> __strong& out) {
    std::lock_guard l(lock_);
    for (int i = 0; i < 8; i++) {  // large pictures must not stay behind after a change of size
      Slot& s = slot_[i];
      if (i != newest_ && !s.users && s.texture && (s.texture.width != w || s.texture.height != h)) s.texture = nil;
    }
    for (int i = 0; i < 8; i++) {
      Slot& s = slot_[i];
      if (i == newest_ || s.users) continue;
      if (!s.texture || s.texture.width != w || s.texture.height != h) {
        MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
        d.storageMode = MTLStorageModePrivate; d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        s.texture = [dev newTextureWithDescriptor:d];
      }
      if (!s.texture) return -1;
      s.users = 1; s.wide = wide; out = s.texture;
      return i;
    }
    return -1;
  }
  void publish(int i) { std::lock_guard l(lock_); slot_[i].users--; newest_ = i; made++; }
  int take(id<MTLTexture> __strong& out, bool& wide) {
    std::lock_guard l(lock_);
    if (newest_ >= 0) { slot_[newest_].users++; out = slot_[newest_].texture; wide = slot_[newest_].wide; }
    return newest_;
  }
  void release(int i) { std::lock_guard l(lock_); slot_[i].users--; }
};

// The largest exact 4:3 picture in whole pixels: a television picture is 4:3.
struct Extent { u32 w, h; };
static Extent television(double w, double h) { const u32 k = u32(std::max(1.0, std::min(w / 4, h / 3) + 1e-6)); return {k * 4, k * 3}; }
// The picture for the widescreen preset: all of the space, within the 4096 pixels a side the renderer draws. 4:3 where the space is no
// wider than that, since a camera can only add to the sides, or is smaller than the renderer's least wide size.
static Extent widescreen(double w, double h) {
  const double k = std::min(1.0, 4096 / std::max(w, h));
  const Extent e{u32(std::round(w * k)), u32(std::round(h * k))};
  return e.w * 3 > e.h * 4 && e.w >= 512 && e.h >= 256 ? e : television(w, h);
}
// The largest picture of the shape of `t` that fits. At the size of the texture its pixels are shown one to one.
static Extent fitted(Extent t, double w, double h) {
  const double k = std::min(w / t.w, h / t.h);
  return {u32(std::max(1.0, std::round(t.w * k))), u32(std::max(1.0, std::round(t.h * k)))};
}
// The part of a screen that the camera housing leaves free, in screen coordinates.
static NSRect unobstructed(NSScreen* s) {
  const NSRect f = s.frame; const NSEdgeInsets e = s.safeAreaInsets;
  return NSMakeRect(NSMinX(f) + e.left, NSMinY(f) + e.bottom, NSWidth(f) - e.left - e.right, NSHeight(f) - e.top - e.bottom);
}

// Incident capture (Window > Capture Incident): what gs_metal needs to redraw the next fields, the picture shown, and counters.
// One line of the history that is always kept, a few numbers per field.
struct FieldNote { u64 field, game, words, prims, batches, waits, mask, made, gaps, silent, dropped, size; double at, idle, draw; u32 parity; bool shown; };
struct Photo { std::string name; id<MTLBuffer> pixels; u32 w, h; };
struct Incident {
  static constexpr u32 kFields = 4;
  NSString* folder; std::vector<u64> stream; std::vector<Photo> photos; std::string text, history, problem; u32 left = kFields;
};
template <class... A> static void addLine(std::string& to, const char* f, A... a) { char b[600]; std::snprintf(b, sizeof b, f, a...); to += b; to += '\n'; }

// The commands around the first write that changed SCANMSK, which carries the reason if a packet was misread. Images are only counted.
static std::string maskContext(const std::vector<u64>& v, u64 before) {
  std::vector<size_t> at; size_t hit = ~size_t(0); u64 unknown = 0, writes = 0;
  auto known = [](u64 n) {
    return n <= 0x0A || n == 0x0C || n == 0x0D || n == 0x0F || (n >= 0x14 && n <= 0x1C) || n == 0x22 || (n >= 0x34 && n <= 0x37) || n == 0x3B || n == 0x3D || n == 0x3F ||
           (n >= 0x40 && n <= 0x54) || (n >= 0x60 && n <= 0x62) || n == 0x7F;
  };
  for (size_t i = 0; i + 1 < v.size(); i += v[i] == gs::kImage ? 2 + v[i + 1] * 2 : 2) {
    if (v[i] == 0x22) { writes++; if (hit == ~size_t(0) && v[i + 1] != before) hit = at.size(); }
    unknown += v[i] < 128 && !known(v[i]);
    at.push_back(i);
  }
  std::string o;
  addLine(o, "  commands in the field %llu, SCANMSK writes %llu, writes to registers that do not exist %llu", u64(at.size()), writes, unknown);
  if (hit == ~size_t(0)) return o;
  for (size_t j = hit > 48 ? hit - 48 : 0; j < std::min(at.size(), hit + 25); j++)
    addLine(o, v[at[j]] == gs::kImage ? "  %c %7llu image %03llx quadwords %llu" : "  %c %7llu register %03llx = %016llx", j == hit ? '>' : ' ', u64(j), v[at[j]], v[at[j] + 1]);
  return o;
}
static std::string writeFile(NSString* folder, NSString* name, NSData* data) {
  NSError* e = nil;
  if (data && [data writeToFile:[folder stringByAppendingPathComponent:name] options:NSDataWritingAtomic error:&e]) return "";
  return std::string(name.UTF8String) + ": " + (e ? e.localizedDescription.UTF8String : "no data") + "; ";
}
static std::string writeText(NSString* folder, NSString* name, const std::string& s) { return writeFile(folder, name, [NSData dataWithBytes:s.data() length:s.size()]); }
// Away from the game's threads. Returns what went wrong, or an empty string.
static std::string saveIncident(const Incident& c) {
  @autoreleasepool {
    std::string bad = c.problem;
    if (!c.stream.empty()) bad += writeFile(c.folder, @"fields.bin", [NSData dataWithBytesNoCopy:const_cast<u64*>(c.stream.data()) length:c.stream.size() * 8 freeWhenDone:NO]);
    for (const Photo& p : c.photos) {
      unsigned char* planes[1] = {static_cast<unsigned char*>(p.pixels.contents)};
      NSBitmapImageRep* rep = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:planes pixelsWide:p.w pixelsHigh:p.h bitsPerSample:8 samplesPerPixel:4 hasAlpha:YES isPlanar:NO
                                                                  colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:NSInteger(p.w) * 4 bitsPerPixel:32];
      bad += writeFile(c.folder, @(p.name.c_str()), [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}]);
    }
    bad += writeText(c.folder, @"history.csv", c.history);
    bad += writeText(c.folder, @"diagnostics.txt", c.text + "problems: " + (bad.empty() ? "none" : bad) + "\n");
    return bad;
  }
}
// A new folder in the project's build folder, or in the user's logs when the game data lies elsewhere.
static NSString* incidentFolder(u32 serial, NSError** e) {
  NSFileManager* fm = NSFileManager.defaultManager;
  NSString* project = [NSURL fileURLWithPath:@(gOptions.data.c_str())].URLByStandardizingPath.path.stringByDeletingLastPathComponent.stringByDeletingLastPathComponent;
  NSString* build = [project stringByAppendingPathComponent:@"build"]; BOOL isFolder = NO;
  NSMutableArray<NSString*>* parents = [NSMutableArray new];
  if ([fm fileExistsAtPath:build isDirectory:&isFolder] && isFolder) [parents addObject:[build stringByAppendingPathComponent:@"incidents"]];
  [parents addObject:[NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs/DMC3"]];
  NSDateFormatter* f = [NSDateFormatter new]; f.locale = [NSLocale localeWithLocaleIdentifier:@"en_US_POSIX"]; f.dateFormat = @"yyyyMMdd-HHmmss";
  NSString* name = [NSString stringWithFormat:@"%@-%d-%u", [f stringFromDate:NSDate.date], NSProcessInfo.processInfo.processIdentifier, serial];
  for (NSString* parent in parents) {
    NSString* path = [parent stringByAppendingPathComponent:name];
    if ([fm createDirectoryAtPath:parent withIntermediateDirectories:YES attributes:nil error:e] && [fm createDirectoryAtPath:path withIntermediateDirectories:NO attributes:nil error:e]) return path;
  }
  return nil;
}

// Keyboard state as pad buttons, plus four bits for each stick (up, down, left, right).
static std::atomic<u32> gKeys{0};
static u32 keyBits(unsigned short code) {
  auto button = [](const char* n) { for (u32 b = 0; b < 16; b++) if (!std::strcmp(ee::kButtons[b], n)) return 1u << b; return 0u; };
  switch (code) {  // by position on the keyboard, whatever its layout
    case 126: return button("up"); case 125: return button("down"); case 123: return button("left"); case 124: return button("right");
    case 36: case 76: return button("start"); case 48: return button("select");
    case 40: case 49: return button("cross"); case 37: return button("circle"); case 38: return button("square"); case 34: return button("triangle");
    case 12: return button("l1"); case 14: return button("r1"); case 18: return button("l2"); case 20: return button("r2");
    case 6: return button("l3"); case 7: return button("r3");
    case 13: return 1 << 16; case 1: return 1 << 17; case 0: return 1 << 18; case 2: return 1 << 19;        // W S A D
    case 17: return 1 << 20; case 5: return 1 << 21; case 3: return 1 << 22; case 4: return 1 << 23;        // T G F H
  }
  return 0;
}
static PadInput keyboard() {
  const u32 k = gKeys;
  auto axis = [&](u32 less, u32 more) { const bool a = k >> less & 1, b = k >> more & 1; return u8(a == b ? 128 : a ? 0 : 255); };
  PadInput p; p.buttons = ee::u16(k); p.ly = axis(16, 17); p.lx = axis(18, 19); p.ry = axis(20, 21); p.rx = axis(22, 23);
  return p;
}
static NSString* const kControls = @"Controller (by position)\n"
  "Lower / right / left / upper button: Cross / Circle / Square / Triangle\nSticks, d-pad, shoulders, triggers: the same on the pad\nMenu: Start      Options: Select\n\n"
  "Keyboard\nW A S D: left stick      Arrows: d-pad      T F G H: right stick\nK or Space: Cross      L: Circle      J: Square      I: Triangle\n"
  "Q / E: L1 / R1      1 / 3: L2 / R2      Z / X: L3 / R3\nReturn: Start      Tab: Select";

@interface GameView : NSView
@end
@implementation GameView
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)isOpaque { return YES; }
- (CALayer*)makeBackingLayer { return [CAMetalLayer layer]; }
- (void)resize {
  const NSSize s = [self convertSizeToBacking:self.bounds.size];
  CAMetalLayer* l = (CAMetalLayer*)self.layer;
  l.contentsScale = self.window.backingScaleFactor ?: 1;
  if (s.width >= 1 && s.height >= 1) l.drawableSize = s;
}
- (void)setFrameSize:(NSSize)s { [super setFrameSize:s]; [self resize]; }
- (void)viewDidChangeBackingProperties { [super viewDidChangeBackingProperties]; [self resize]; }
- (void)keyDown:(NSEvent*)e { if (!(e.modifierFlags & NSEventModifierFlagCommand)) gKeys |= keyBits(e.keyCode); }  // no call to super: it would beep
- (void)keyUp:(NSEvent*)e { gKeys &= ~keyBits(e.keyCode); }
@end

@interface App : NSObject <NSApplicationDelegate, NSWindowDelegate>
@end
@implementation App {
  NSWindow* window_;
  GameView* view_;
  CAMetalLayer* layer_;
  CADisplayLink* link_;
  id<NSObject> activity_;
  std::unique_ptr<Renderer> renderer_;
  id<MTLCommandQueue> queue_;
  id<MTLRenderPipelineState> show_;
  Pictures pictures_;
  NSInteger quality_;  // 0 original, 1 balanced, 2 native, 3 native with Metal surfaces, 4 the same in the shape of the screen
  std::atomic<u64> drawSize_;  // mode in the top byte, then width and height; zero for original
  Fields fields_;
  AudioOut audio_;
  std::string silence_;  // why there is no sound, if there is none
  ee::Game game_;
  int running_;    // threads that have not ended yet
  bool quitting_;
  NSString* error_;
  // What the smoke run reports.
  u64 presented_, lit_, readBack_, changed_, lastSum_, connects_, disconnects_;
  std::atomic<u64> wanted_, polled_, idle_;
  std::vector<Clock::time_point> times_;
  std::vector<double> render_, blocked_, held_;
  std::vector<std::array<u64, 3>> spent_;
  std::vector<std::string> problems_;  // of the sound processor
  dispatch_source_t watch_; u64 watched_; int still_;
  std::vector<std::array<u64, 5>> sound_;  // frames, loud frames, gaps, and the level and peak of what the audio thread took so far
  std::vector<double> level_;
  std::vector<std::array<u64, 3>> work_;  // primitives, batches and waits so far
  bool visible_, onScreen_;
  // Incident capture. Main thread: the request. Whoever clears `captureWanted_` serves it and may read the folder.
  NSMenuItem* captureItem_; NSString* captureFolder_; bool captureBusy_; u32 captureSerial_;
  std::atomic<bool> captureWanted_;
  dispatch_group_t captureGroup_;  // files still being written
  // Renderer thread only.
  std::shared_ptr<Incident> incident_;
  std::array<FieldNote, 1500> history_; u64 notes_;  // the last 30 seconds
  u64 mask_, missed_; std::string maskLog_, firstMask_; u32 maskChanges_; Clock::time_point drawnAt_;
}

- (void)applicationDidFinishLaunching:(NSNotification*)n {
  captureGroup_ = dispatch_group_create();
  [self menu];
  window_ = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 960, 720)
                                        styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                                          backing:NSBackingStoreBuffered defer:NO];
  window_.releasedWhenClosed = NO; window_.title = @"DMC3"; window_.delegate = self; window_.backgroundColor = NSColor.blackColor;
  window_.contentMinSize = NSMakeSize(320, 240); window_.collectionBehavior = NSWindowCollectionBehaviorFullScreenPrimary;
  try {
    renderer_ = std::make_unique<Renderer>();
    [self pipeline];
  } catch (const std::exception& e) { error_ = @(e.what()); [self stop]; return; }
  view_ = [[GameView alloc] initWithFrame:NSMakeRect(0, 0, 960, 720)];
  view_.wantsLayer = YES; view_.layerContentsRedrawPolicy = NSViewLayerContentsRedrawNever;
  layer_ = (CAMetalLayer*)view_.layer;
  layer_.device = renderer_->device(); layer_.pixelFormat = MTLPixelFormatBGRA8Unorm; layer_.opaque = YES;
  layer_.framebufferOnly = gOptions.smoke == 0;  // the smoke run reads back what the window shows
  window_.contentView = view_;
  [window_ makeFirstResponder:view_];
  [view_ resize];
  [window_ center]; [window_ makeKeyAndOrderFront:nil];
  [self chooseSize];
  [NSApp activateIgnoringOtherApps:YES];

  activity_ = [NSProcessInfo.processInfo beginActivityWithOptions:NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleDisplaySleepDisabled reason:@"The game is running"];
  __weak App* weak = self;
  ee::gamepadWatch([weak](const std::string& name) {
    App* me = weak; if (!me) return;
    if (name.empty()) me->disconnects_++; else me->connects_++;
    me->window_.subtitle = name.empty() ? @"No controller connected: using the keyboard" : @(name.c_str());
  });
  link_ = [view_ displayLinkWithTarget:self selector:@selector(refresh:)];
  [link_ addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
  [self start];
}

- (void)pipeline {
  NSError* err = nil;
  id<MTLLibrary> lib = [renderer_->device() newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
struct Corner { float4 at [[position]]; float2 uv; };
vertex Corner corner(uint i [[vertex_id]]) { float2 p = float2(i << 1 & 2, i & 2); return {float4(p.x * 2 - 1, 1 - p.y * 2, 0, 1), p}; }
fragment float4 show(Corner c [[stage_in]], texture2d<float> t [[texture(0)]]) { constexpr sampler s(filter::linear, address::clamp_to_edge); return float4(t.sample(s, c.uv).rgb, 1); }
)" options:nil error:&err];
  need(lib, err, "window shaders");
  MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
  d.vertexFunction = [lib newFunctionWithName:@"corner"]; d.fragmentFunction = [lib newFunctionWithName:@"show"]; d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
  show_ = [renderer_->device() newRenderPipelineStateWithDescriptor:d error:&err]; need(show_, err, "window pipeline");
  queue_ = [renderer_->device() newCommandQueue];
}

- (void)menu {
  NSMenu *bar = [NSMenu new], *app = [NSMenu new], *view = [[NSMenu alloc] initWithTitle:@"Window"], *help = [[NSMenu alloc] initWithTitle:@"Help"];
  [app addItemWithTitle:@"Hide DMC3" action:@selector(hide:) keyEquivalent:@"h"];
  [app addItem:NSMenuItem.separatorItem];
  [app addItemWithTitle:@"Quit DMC3" action:@selector(terminate:) keyEquivalent:@"q"];
  [view addItemWithTitle:@"Close" action:@selector(performClose:) keyEquivalent:@"w"];
  [view addItemWithTitle:@"Minimize" action:@selector(performMiniaturize:) keyEquivalent:@"m"];
  [view addItem:NSMenuItem.separatorItem];
  NSArray<NSString*>* modes = @[@"Original PS2", @"Balanced 4:3", @"Native 4:3", @"Native 4:3 (Fast Metal)", @"Widescreen (Fast Metal)"];
  quality_ = gOptions.smoke ? 0 : 1;
  for (NSInteger i = 0; i < NSInteger(modes.count); ++i) {
    NSMenuItem* item = [view addItemWithTitle:modes[i] action:@selector(setQuality:) keyEquivalent:@[@"1", @"2", @"3", @"4", @"5"][i]];
    item.target = self; item.tag = i; item.state = i == quality_ ? NSControlStateValueOn : NSControlStateValueOff;
  }
  [view addItem:NSMenuItem.separatorItem];
  [view addItemWithTitle:@"Enter Full Screen" action:@selector(toggleFullScreen:) keyEquivalent:@"f"].keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagControl;
  [view addItem:NSMenuItem.separatorItem];
  captureItem_ = [view addItemWithTitle:@"Capture Incident" action:@selector(captureIncident:) keyEquivalent:@"d"];
  captureItem_.target = self; captureItem_.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagShift;
  [help addItemWithTitle:@"Controls" action:@selector(controls:) keyEquivalent:@"/"];
  for (NSMenu* m in @[ app, view, help ]) { NSMenuItem* i = [NSMenuItem new]; i.submenu = m; [bar addItem:i]; }
  NSApp.mainMenu = bar;
}
- (void)controls:(id)sender {
  NSAlert* a = [NSAlert new]; a.messageText = @"Controls"; a.informativeText = kControls;
  [a beginSheetModalForWindow:window_ completionHandler:nil];
}

// The size to draw at follows the screen and not the window, so resizing and full screen never change it.
- (void)setQuality:(NSMenuItem*)item {
  quality_ = item.tag;
  for (NSMenuItem* option in item.menu.itemArray)
    if (option.action == @selector(setQuality:)) option.state = option == item ? NSControlStateValueOn : NSControlStateValueOff;
  [self chooseSize];
}
- (void)chooseSize {
  if (!quality_) { drawSize_ = 0; game_.wideScale = 1; return; }
  NSScreen* s = window_.screen ?: NSScreen.mainScreen;
  const NSSize free = s ? [s convertRectToBacking:unobstructed(s)].size : NSZeroSize;
  if (free.width < 4 || free.height < 3) return;  // no screen at the moment: keep what there is
  const Extent e = quality_ == 4 ? widescreen(free.width, free.height) : television(free.width, free.height);
  const bool wide = e.w * 3 > e.h * 4;
  drawSize_ = u64(quality_ == 4 && !wide ? 3 : quality_) << 56 | u64(e.w) << 32 | e.h;
  game_.wideScale = wide ? 4.0f * float(e.h) / (3.0f * float(e.w)) : 1.0f;
}
- (void)windowDidChangeScreen:(NSNotification*)n { [self chooseSize]; }
- (void)windowDidChangeBackingProperties:(NSNotification*)n { [self chooseSize]; }
- (void)applicationDidChangeScreenParameters:(NSNotification*)n { [self chooseSize]; }

// Threads ----------------------------------------------------------------------------------------------------------------
- (void)thread:(NSString*)name body:(void (^)())body {
  running_++;
  NSThread* t = [[NSThread alloc] initWithBlock:^{
    @autoreleasepool { body(); }
    dispatch_async(dispatch_get_main_queue(), ^{ [self ended]; });
  }];
  t.name = name; t.stackSize = 64 << 20; t.qualityOfService = NSQualityOfServiceUserInteractive;
  [t start];
}
- (void)fail:(NSString*)text { dispatch_async(dispatch_get_main_queue(), ^{ if (!self->error_) self->error_ = text; [self stop]; }); }
- (void)start {
  game_.elf = gOptions.data + "/boot.elf"; game_.disc = gOptions.data + "/disc.iso"; game_.card = gOptions.card;
  game_.paced = !gOptions.unpaced;
  game_.field = [self, n = u64(0)](std::vector<u64>&& v) mutable {
    if (gOptions.smoke) [self smoke:++n];
    const auto t = Clock::now(); const double ahead = audio_.ahead();
    fields_.push(std::move(v), ahead);
    if (gOptions.smoke) held_.push_back(ahead), blocked_.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t).count());
  };
  game_.sound = [self](const ee::s16* p, size_t n) { audio_.put(p, n); };
  game_.pace = [self](bool film) { return audio_.pace(film); };
  game_.soundProblem = [self](const std::string& what) { problems_.push_back(what); NSLog(@"DMC3 sound processor: %s", what.c_str()); };
  // Entry 0 is the state before the first field, so that entry n belongs to the end of field n.
  times_.push_back(Clock::now()); sound_.push_back({}); level_.push_back(0); spent_.push_back({}); work_.push_back({});
  if (gOptions.smoke) {  // a run that no longer moves ends as a failure instead of never
    watch_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    dispatch_source_set_timer(watch_, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), NSEC_PER_SEC, NSEC_PER_SEC / 10);
    dispatch_source_set_event_handler(watch_, ^{
      const u64 n = self->game_.fields;
      self->still_ = n == self->watched_ ? self->still_ + 1 : 0; self->watched_ = n;
      if (self->still_ < 30) return;
      std::printf("smoke: check %-16s %-11s nothing moved for 30 s after field %llu\nsmoke: result=FAIL: progress\n", "progress", "FAILED", n);
      std::fflush(stdout); _exit(3);
    });
    dispatch_resume(watch_);
  }
  silence_ = audio_.start();
  if (!silence_.empty()) NSLog(@"DMC3 plays without sound: %s", silence_.c_str());
  auto script = std::make_shared<ee::PadScript>();
  if (gOptions.smoke) script->parse(gOptions.input);
  game_.input = [self, script](u64 field) {
    if (gOptions.smoke) ee::gamepadSoftSet(script->at(field));
    PadInput p = keyboard(), hand;
    if (!ee::gamepadPoll(hand)) return p;
    p.buttons |= hand.buttons;
    if (p.lx == 128 && p.ly == 128) p.lx = hand.lx, p.ly = hand.ly;
    if (p.rx == 128 && p.ry == 128) p.rx = hand.rx, p.ry = hand.ry;
    if (gOptions.smoke) {
      const PadInput want = script->at(field); const bool stick = want.lx != 128 || want.ly != 128;
      wanted_ += want.buttons || stick;
      polled_ += (want.buttons || stick) && want.buttons == p.buttons && want.lx == p.lx && want.ly == p.ly;
    }
    return p;
  };
  [self thread:@"game" body:^{
    const std::string e = self->game_.run();
    self->fields_.close();
    if (!e.empty()) [self fail:@(e.c_str())];
  }];
  [self thread:@"renderer" body:^{
    try {
      std::vector<u64> v; u64 size = 0;
      while (self->fields_.pop(v)) @autoreleasepool {
        [self beginIncident:size];
        const auto t = Clock::now(); u32 parity = 0; bool shown = false;
        if (const u64 want = self->drawSize_; want != size) { size = want; self->renderer_->resolution(size != 0, u32(size >> 32) & 0xFFFFFF, u32(size), size >> 56 == 1, size >> 56 >= 3, size >> 56 == 4); }
        self->renderer_->records(v.data(), v.size(), [&](u64 mark) {
          __block int slot = -1;
          const u64 drawn = size;
          parity = mark & 1;
          shown = self->renderer_->present(mark & 1, ^(u32 w, u32 h) {
            // Menus and films may still come at the original resolution, whatever the preset; those stay 4:3.
            const bool wide = drawn == (4ull << 56 | u64(w) << 32 | h);
            id<MTLTexture> o = nil; slot = self->pictures_.claim(self->renderer_->device(), w, h, wide, o);
            return o;
          }, ^{ self->pictures_.publish(slot); });
        });
        [self noteField:v parity:parity shown:shown size:size from:t];
        if (gOptions.smoke) {
          self->render_.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t).count());
          const u64* n = self->renderer_->prims;
          self->work_.push_back({n[0] + n[1] + n[2] + n[3], self->renderer_->batches, self->renderer_->waits});
        }
      }
      [self finishIncident];
      self->renderer_->flush();
    } catch (const std::exception& e) { self->fields_.close(); [self finishIncident]; [self fail:@(e.what())]; }
  }];
}

// Incident capture -------------------------------------------------------------------------------------------------------
- (void)captureIncident:(id)sender {
  if (captureBusy_ || !running_) { NSBeep(); return; }
  NSError* e = nil; NSString* folder = incidentFolder(++captureSerial_, &e);
  if (!folder) { window_.title = [NSString stringWithFormat:@"DMC3 - capture failed: %@", e.localizedDescription ?: @"no folder"]; NSBeep(); return; }
  captureFolder_ = folder; captureBusy_ = true; window_.title = @"DMC3 - capturing..."; captureItem_.title = @"Capturing Incident...";
  captureWanted_ = true;
  const u32 serial = captureSerial_;
  dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
    if (!self->captureBusy_ || self->captureSerial_ != serial) return;
    if (self->captureWanted_.exchange(false)) {  // the renderer never came back for a field: only the counters can be read
      const std::string bad = "the renderer took no field for 10 seconds; ";
      [self captured:folder problem:bad + writeText(folder, @"diagnostics.txt", [self counters] + "problems: " + bad + "\n")];
    } else self->window_.title = @"DMC3 - capture is waiting for more fields or for the disk";
  });
}
- (void)captured:(NSString*)folder problem:(const std::string&)problem {
  captureBusy_ = false;
  window_.title = [NSString stringWithFormat:problem.empty() ? @"DMC3 - captured: %@" : @"DMC3 - capture INCOMPLETE: %@", folder];
  captureItem_.title = @"Capture Incident"; captureItem_.toolTip = folder;
  NSLog(@"DMC3 incident in %@ (%s)", folder, problem.empty() ? "complete" : problem.c_str());
}
// Any thread: atomic values only.
- (std::string)counters {
  std::string o; const auto& h = audio_.heard; const auto& f = audio_.fed; const u64 size = drawSize_;
  addLine(o, "game fields %llu, camera scale %.6f", u64(game_.fields), double(float(game_.wideScale)));
  addLine(o, "preset wanted: mode %llu (0 original, 1 balanced, 2 native, 3 fast Metal, 4 widescreen), %llu x %llu", size >> 56, size >> 32 & 0xFFFFFF, size & 0xFFFFFFFF);
  addLine(o, "audio given: %llu frames, %llu not silent, %llu dropped", u64(f.frames), u64(f.loud), u64(f.dropped));
  addLine(o, "audio taken: %llu calls, %llu frames, %llu not silent, %llu filled, %llu gaps, largest piece %llu, slowest call %llu ticks", u64(h.calls), u64(h.frames), u64(h.loud), u64(h.silent), u64(h.gaps), u64(h.slice), u64(h.slowest));
  return o;
}
// The rest runs on the renderer thread. A capture that fails is reported and never stops the game.
- (void)photograph:(const char*)name into:(Incident&)c {
  id<MTLTexture> t = nil; bool wide = false;
  const int slot = pictures_.take(t, wide);
  if (slot < 0) { c.problem += "no picture has been shown yet; "; return; }
  const u32 w = u32(t.width), h = u32(t.height);
  id<MTLBuffer> b = [renderer_->device() newBufferWithLength:size_t(w) * h * 4 options:MTLResourceStorageModeShared];
  bool ok = false;
  if (b) {
    id<MTLCommandBuffer> cb = [renderer_->queue() commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:b destinationOffset:0 destinationBytesPerRow:size_t(w) * 4 destinationBytesPerImage:size_t(w) * h * 4];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    ok = cb.status == MTLCommandBufferStatusCompleted;
  }
  pictures_.release(slot);
  if (!ok) { c.problem += std::string(name) + ": the picture could not be copied; "; return; }
  addLine(c.text, "%s: %u x %u, shown %s", name, w, h, wide ? "in its own shape" : "as 4:3");
  c.photos.push_back({name, b, w, h});
}
- (void)beginIncident:(u64)size {
  if (incident_ || !captureWanted_ || !captureWanted_.exchange(false)) return;
  auto c = std::make_shared<Incident>(); c->folder = captureFolder_; incident_ = c;
  try {
    Renderer& g = *renderer_; std::string& o = c->text;
    o = [self counters];
    addLine(o, "preset drawn: mode %llu, %llu x %llu; device %s", size >> 56, size >> 32 & 0xFFFFFF, size & 0xFFFFFFFF, g.name());
    addLine(o, "renderer: %llu fields, %llu points, %llu lines, %llu triangles, %llu sprites, %llu batches, %llu high-resolution, %llu page uploads, %llu waits, %llu fields without a picture", g.fields, g.prims[0], g.prims[1],
            g.prims[2], g.prims[3], g.batches, g.fineBatches, g.pastes, g.waits, missed_);
    for (auto& [what, n] : g.undefined) addLine(o, "undefined %s format %u: %llu primitives", what.first.c_str(), what.second, n);
    addLine(o, "SCANMSK now %llu (2 and 3 leave out every other line), changes %u", g.r[0x22] & 3, maskChanges_);
    o += maskLog_ + firstMask_;
    for (u32 i = 0; i < 128; i++) if (g.r[i]) addLine(o, "GS register %02x = %016llx", i, g.r[i]);
    for (u32 i = 0; i < 16; i++) if (g.display[i]) addLine(o, "display register %x = %016llx", i, g.display[i]);
    // The picture first: reading local memory makes the high-resolution surfaces start again from it.
    [self photograph:"shown-before.png" into:*c];
    const uint8_t* memory = g.memory();
    c->stream.resize(1 + gs::kVram / 8); c->stream[0] = gs::kMagic; std::memcpy(&c->stream[1], memory, gs::kVram);
    c->stream.insert(c->stream.end(), g.r, g.r + 128);
    for (u64 i = 0; i < 16; i++) { c->stream.push_back(gs::kDisplay + i); c->stream.push_back(g.display[i]); }
  } catch (const std::exception& e) { c->stream.clear(); c->problem += std::string("snapshot: ") + e.what() + "; "; }
}
- (void)noteField:(const std::vector<u64>&)v parity:(u32)parity shown:(bool)shown size:(u64)size from:(Clock::time_point)from {
  auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
  const Renderer& g = *renderer_; const auto now = Clock::now(); const u64 mask = g.r[0x22];
  missed_ += !shown;
  history_[notes_ % history_.size()] = {g.fields, u64(game_.fields), u64(v.size()), g.prims[0] + g.prims[1] + g.prims[2] + g.prims[3], g.batches, g.waits, mask, pictures_.count(), u64(audio_.heard.gaps),
                                      u64(audio_.heard.silent), u64(audio_.fed.dropped), size, ms(now.time_since_epoch()), notes_ ? ms(from - drawnAt_) : 0, ms(now - from), parity, shown};
  notes_++; drawnAt_ = now;
  try {
    if (mask != mask_) {
      if (maskChanges_++ < 64) addLine(maskLog_, "SCANMSK %llx -> %llx in renderer field %llu, camera scale %.6f, mode %llu", mask_, mask, g.fields, double(float(game_.wideScale)), size >> 56);
      if ((mask & 2) && firstMask_.empty()) {
        firstMask_ = "first field that ended with lines left out:\n" + maskContext(v, mask_);
        NSLog(@"DMC3: SCANMSK became %llx in field %llu; use Window > Capture Incident", mask, g.fields);
      }
      mask_ = mask;
    }
    if (incident_ && !incident_->stream.empty()) incident_->stream.insert(incident_->stream.end(), v.begin(), v.end());
  } catch (const std::exception& e) { mask_ = mask; if (incident_) { incident_->stream.clear(); incident_->problem += std::string("fields: ") + e.what() + "; "; } }
  if (incident_ && !--incident_->left) [self finishIncident];
}
- (void)finishIncident {
  const std::shared_ptr<Incident> c = std::move(incident_); incident_ = nullptr;
  if (!c) return;
  try {
    if (c->left) addLine(c->problem, "the game ended %u fields too early; ", c->left);
    else [self photograph:"shown-after.png" into:*c];
    addLine(c->text, "fields.bin holds local memory, registers and %u fields", Incident::kFields - c->left);
    c->text += "after those fields:\n" + [self counters] + maskLog_;
    c->history = "time_ms,renderer_field,game_field,parity,scanmsk,mode,width,height,words,primitives,batches,waits,pictures,shown,idle_ms,draw_ms,audio_gaps,audio_filled,audio_dropped\n";
    for (u64 i = notes_ - std::min<u64>(notes_, history_.size()); i < notes_; i++) {
      const FieldNote& n = history_[i % history_.size()];
      addLine(c->history, "%.3f,%llu,%llu,%u,%llx,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%d,%.3f,%.3f,%llu,%llu,%llu", n.at, n.field, n.game, n.parity, n.mask, n.size >> 56, n.size >> 32 & 0xFFFFFF, n.size & 0xFFFFFFFF, n.words, n.prims,
              n.batches, n.waits, n.made, int(n.shown), n.idle, n.draw, n.gaps, n.silent, n.dropped);
    }
  } catch (const std::exception& e) { c->problem += std::string("report: ") + e.what() + "; "; }
  dispatch_group_async(captureGroup_, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
    std::string bad;
    try { bad = saveIncident(*c); } catch (const std::exception& e) { bad = e.what(); }
    dispatch_async(dispatch_get_main_queue(), ^{ [self captured:c->folder problem:bad]; });
  });
}

// Window -----------------------------------------------------------------------------------------------------------------
- (void)refresh:(CADisplayLink*)link {
  if (!(window_.occlusionState & NSWindowOcclusionStateVisible)) return;
  id<MTLTexture> t = nil;
  bool wide = false;
  const int slot = pictures_.take(t, wide);
  if (slot < 0) return;
  id<CAMetalDrawable> to = [layer_ nextDrawable];
  if (!to) { pictures_.release(slot); return; }
  MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
  pass.colorAttachments[0].texture = to.texture; pass.colorAttachments[0].loadAction = MTLLoadActionClear; pass.colorAttachments[0].storeAction = MTLStoreActionStore;
  pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
  // Centred in what can be seen: in full screen the window may reach behind the camera housing.
  const double w = double(to.texture.width), h = double(to.texture.height);
  double left = 0, top = 0, fw = w, fh = h;
  if (NSScreen* s = window_.screen; s && (window_.styleMask & NSWindowStyleMaskFullScreen)) {
    const NSRect all = [window_ convertRectToScreen:[view_ convertRect:view_.bounds toView:nil]], seen = NSIntersectionRect(all, unobstructed(s));
    if (!NSIsEmptyRect(seen)) {
      const double kx = w / NSWidth(all), ky = h / NSHeight(all);
      left = std::round((NSMinX(seen) - NSMinX(all)) * kx); top = std::round((NSMaxY(all) - NSMaxY(seen)) * ky);
      fw = std::round(NSWidth(seen) * kx); fh = std::round(NSHeight(seen) * ky);
    }
  }
  const Extent box = wide ? fitted({u32(t.width), u32(t.height)}, fw, fh) : television(fw, fh);  // as large as a native picture where the whole screen is free, so its pixels are shown one to one
  id<MTLCommandBuffer> cb = [queue_ commandBuffer];
  id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
  [e setRenderPipelineState:show_];
  [e setViewport:{left + std::floor((fw - box.w) / 2), top + std::floor((fh - box.h) / 2), double(box.w), double(box.h), 0, 1}];
  [e setFragmentTexture:t atIndex:0];
  [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [e endEncoding];
  presented_++;
  if (gOptions.smoke && presented_ % 60 == 0) [self readBack:to.texture with:cb];
  Pictures* p = &pictures_;
  [cb addCompletedHandler:^(id<MTLCommandBuffer>) { p->release(slot); }];
  [cb presentDrawable:to]; [cb commit];
}
- (void)windowDidResignKey:(NSNotification*)n { gKeys = 0; }
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)a { return YES; }

// Quitting: the game stops at its next field, the renderer after what it still has, then the application ends.
- (void)stop {
  game_.stop = true; fields_.close();
  if (!running_ && !quitting_) [self ended];
}
- (void)ended {
  if (running_) running_--;
  if (running_) return;
  audio_.stop();
  if (captureGroup_) dispatch_group_wait(captureGroup_, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));  // an incident still being written
  if (gOptions.smoke) exit([self report] ? 0 : 1);  // all threads have ended; terminating the application would always report success
  if (error_ && !quitting_) {
    NSAlert* a = [NSAlert new]; a.alertStyle = NSAlertStyleCritical; a.messageText = @"DMC3 cannot continue"; a.informativeText = error_;
    [a runModal]; error_ = nil;
  }
  if (quitting_) [NSApp replyToApplicationShouldTerminate:YES]; else [NSApp terminate:nil];
}
- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication*)a {
  [link_ invalidate]; link_ = nil;
  if (!running_) return NSTerminateNow;
  quitting_ = true;
  [self stop];
  return NSTerminateLater;
}

// Smoke run --------------------------------------------------------------------------------------------------------------
- (void)smoke:(u64)field {  // on the game thread
  times_.push_back(Clock::now());
  sound_.push_back({audio_.heard.frames, audio_.heard.loud, audio_.heard.gaps, audio_.heard.sum, u64(audio_.takePeak())}); level_.push_back(audio_.level());
  spent_.push_back(game_.spent());
  const u64 away = gOptions.smoke - 300, back = gOptions.smoke - 240;  // the controller is unplugged for a while
  if (field == 1 || field == back) dispatch_async(dispatch_get_main_queue(), ^{ ee::gamepadSoftConnect(true); });
  if (field == away) dispatch_async(dispatch_get_main_queue(), ^{ ee::gamepadSoftConnect(false); });
  PadInput p;
  if (field > away + 5 && field < back) idle_ += !ee::gamepadPoll(p);
  if (field == gOptions.smoke - 100) dispatch_async(dispatch_get_main_queue(), ^{
    self->visible_ = self->window_.visible && (self->window_.occlusionState & NSWindowOcclusionStateVisible);
    NSArray* list = CFBridgingRelease(CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID));
    for (NSDictionary* w in list) if ([w[(id)kCGWindowNumber] integerValue] == self->window_.windowNumber) self->onScreen_ = true;
  });
  if (field == gOptions.smoke) dispatch_async(dispatch_get_main_queue(), ^{ [self->window_ performClose:nil]; });  // the way a user quits
}
- (void)readBack:(id<MTLTexture>)t with:(id<MTLCommandBuffer>)cb {
  const NSUInteger w = t.width, h = t.height, row = w * 4;
  id<MTLBuffer> b = [renderer_->device() newBufferWithLength:row * h options:MTLResourceStorageModeShared];
  id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
  [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:{0, 0, 0} sourceSize:{w, h, 1} toBuffer:b destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * h];
  [e endEncoding];
  [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
    const uint8_t* p = static_cast<const uint8_t*>(b.contents); u64 on = 0, sum = 0;
    for (size_t i = 0; i < w * h * 4; i += 16) { const u32 v = p[i] | p[i + 1] << 8 | p[i + 2] << 16; on += v != 0; sum = ee::mix(sum, v); }
    const u64 share = 400 * on / (w * h);
    dispatch_async(dispatch_get_main_queue(), ^{ self->readBack_++; self->lit_ += share >= 5; self->changed_ += sum != self->lastSum_; self->lastSum_ = sum; });
  }];
}
- (BOOL)report {
  std::printf("smoke: window visible=%d listed_on_screen=%d size=%.0fx%.0f drawable=%.0fx%.0f\n", visible_, onScreen_, view_.bounds.size.width, view_.bounds.size.height, layer_.drawableSize.width, layer_.drawableSize.height);
  std::printf("smoke: fields=%llu pictures=%llu refreshes_presented=%llu; window read back %llu times: %llu with a picture, %llu changed\n", u64(game_.fields), pictures_.count(), presented_, readBack_, lit_, changed_);
  std::printf("smoke: controller connected %llu times, disconnected %llu; the game read %llu of %llu scripted inputs from it; %llu fields without it\n", connects_, disconnects_, u64(polled_), u64(wanted_), u64(idle_));
  auto waited = [&](size_t n) { return n >= 2 && n - 2 < blocked_.size() ? blocked_[n - 2] : 0; };  // field n starts by handing over field n - 1
  for (size_t i = 500; i < times_.size(); i += 500) {
    std::vector<double> d; for (size_t j = i - 499; j <= i; j++) d.push_back(std::chrono::duration<double, std::milli>(times_[j] - times_[j - 1]).count());
    const double total = std::chrono::duration<double>(times_[i] - times_[i - 500]).count();
    std::sort(d.begin(), d.end());
    double r = 0; for (size_t j = i - 500; j < i && j < render_.size(); j++) r += render_[j] / 500;
    std::printf("smoke: fields %zu-%zu: %.1f per second, field time median %.1f ms, 99%% %.1f, longest %.1f; renderer %.1f ms\n", i - 499, i, 500 / total, d[250], d[495], d[499], r);
  }
  if (gOptions.unpaced) for (size_t i = 100; i < std::min(times_.size(), work_.size()); i += 100) {  // where the time goes
    double g = 0, r = 0;
    for (size_t j = i - 99; j <= i; j++) g += std::chrono::duration<double, std::milli>(times_[j] - times_[j - 1]).count() - waited(j), r += render_[j - 1];
    std::printf("smoke: until %zu: game %.1f ms, renderer %.1f ms, primitives %llu, batches %llu, waits %.1f\n", i, g / 100, r / 100,
                (work_[i][0] - work_[i - 100][0]) / 100, (work_[i][1] - work_[i - 100][1]) / 100, double(work_[i][2] - work_[i - 100][2]) / 100);
  }
  SmokeRun r; r.windows(sound_);
  for (size_t i = 250; i < sound_.size(); i += 250) {
    const auto &a = sound_[i - 250], &b = sound_[i]; u64 peak = 0; double low = 1e9, high = 0, held = 0;
    for (size_t j = i - 249; j <= i; j++) peak = std::max(peak, sound_[j][4]), low = std::min(low, level_[j]), high = std::max(high, level_[j]), held = std::max(held, j <= held_.size() ? held_[j - 1] : 0);
    std::printf("smoke: sound in fields %zu-%zu: %llu frames taken, %.0f%% not silent, mean level %.0f, peak %llu, gaps %llu, buffered %.0f-%.0f ms, pictures held back up to %.0f ms\n", i - 249, i, b[0] - a[0],
                r.share[i / 250 - 1], double(b[3] - a[3]) / double(std::max<u64>(1, b[0] - a[0])) / 2, peak, b[2] - a[2], low, high, held);
  }
  const auto& h = audio_.heard; const auto& f = audio_.fed; const auto& c = game_.chip;
  mach_timebase_info_data_t tb; mach_timebase_info(&tb);
  std::printf("smoke: sound chip: %llu frames, %llu voices started, voices heard in %llu frames, streams in %llu, stream gaps %llu, samples clipped at the output %llu, at sums before it %llu\n", c.frames, c.voices, c.voiceFrames, c.streamFrames, c.streamGaps, c.clipped, c.limited);
  std::printf("smoke: sound output%s%s: the game gave %llu frames (%llu not silent, sum %llu), %llu dropped; the audio thread took %llu (%llu not silent, sum %llu) in %llu calls, slowest %.0f us, %llu gaps, %llu frames filled\n",
              silence_.empty() ? "" : " NOT RUNNING: ", silence_.c_str(), u64(f.frames), u64(f.loud), u64(f.sum), u64(f.dropped), u64(h.frames), u64(h.loud), u64(h.sum), u64(h.calls),
              double(h.slowest) * tb.numer / tb.denom / 1000, u64(h.gaps), u64(h.silent));
  std::printf("smoke: sound gaps in field:");
  for (size_t i = 1; i < sound_.size(); i++) if (sound_[i][2] != sound_[i - 1][2]) std::printf(" %zu (which took %.0f ms)", i, std::chrono::duration<double, std::milli>(times_[i] - times_[i - 1]).count());
  std::printf("\nsmoke: fields over 40 ms:");
  for (size_t i = 1; i < times_.size(); i++) if (const double ms = std::chrono::duration<double, std::milli>(times_[i] - times_[i - 1]).count(); ms > 40) {
    auto part = [&](size_t n) { return double(spent_[i][n] - spent_[i - 1][n]) / 1e6; };
    std::printf(" %zu:%.0f(%.0f,%.0f,%.0f,%.0f)", i, ms, part(0), part(1), part(2), waited(i));
  }
  std::printf(" (in the image unit, on disc requests, in the sound processor, waiting for the renderer)\n");
  if (error_) r.error = error_.UTF8String;
  r.asked = gOptions.smoke; r.fields = times_.empty() ? 0 : times_.size() - 1; r.paced = !gOptions.unpaced; r.visible = visible_; r.onScreen = onScreen_; r.lit = lit_; r.changed = changed_;
  r.wanted = wanted_; r.polled = polled_; r.idle = idle_; r.connects = connects_; r.silence = silence_; r.calls = h.calls; r.heard = h.frames; r.heardLoud = h.loud; r.gaps = sound_.empty() ? 0 : sound_.back()[2];  // not the end of the sound while the application quits
  r.fed = f.frames; r.fedLoud = f.loud; r.dropped = f.dropped; r.ring = AudioOut::kRing; r.chip = c.frames; r.streamGaps = c.streamGaps; r.problems = problems_;
  r.print();
  std::fflush(stdout);
  return r.passed();
}
@end

int main(int argc, char** argv) {
  @autoreleasepool {
    // The game data lies in the project: next to the application, or where the build found it.
    NSFileManager* fm = NSFileManager.defaultManager;
    NSString *beside = [NSBundle.mainBundle.bundlePath.stringByDeletingLastPathComponent stringByAppendingPathComponent:@"data/game"], *built = [NSBundle.mainBundle objectForInfoDictionaryKey:@"GameData"];
    gOptions.data = ([fm fileExistsAtPath:[beside stringByAppendingPathComponent:@"boot.elf"]] || !built ? beside : built).fileSystemRepresentation;
    bool card = false;
    for (int i = 1; i < argc; i++) {
      const std::string a = argv[i]; const char* v = i + 1 < argc ? argv[i + 1] : "";
      if (a == "--data") gOptions.data = v, i++;
      else if (a == "--card") gOptions.card = v, card = true, i++;
      else if (a == "--smoke") gOptions.smoke = std::strtoull(v, nullptr, 10), i++;
      else if (a == "--input") gOptions.input = v, i++;
      else if (a == "--unpaced") gOptions.unpaced = true;
    }
    if (gOptions.smoke && (gOptions.smoke < 600 || !card)) { std::fprintf(stderr, "a smoke run needs at least 600 fields and its own --card\n"); return 2; }
    if (!card) gOptions.card = gOptions.data + "/cards/main";
    NSApplication* app = NSApplication.sharedApplication;
    [app setActivationPolicy:NSApplicationActivationPolicyRegular];
    static App* delegate = [App new];
    app.delegate = delegate;
    [app run];
  }
  return 0;
}
