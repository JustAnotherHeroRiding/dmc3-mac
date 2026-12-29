// Interactive offline profiler: the real game, unpaced, with the real renderer drawing offscreen. No window, no audio output.
// Three threads: game, renderer, and the main thread reading commands. Between commands the first two are idle. `help` lists commands.
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <time.h>
#include <unistd.h>

#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <sstream>

#include "boss_tap.hpp"
#include "gs_renderer.hpp"

static double ms(clockid_t c) { return double(clock_gettime_nsec_np(c)) / 1e6; }
static double wallNow() { return ms(CLOCK_UPTIME_RAW); }
static double threadCpu() { return ms(CLOCK_THREAD_CPUTIME_ID); }
static double processCpu() { return ms(CLOCK_PROCESS_CPUTIME_ID); }
struct Stamp { double wall = 0, cpu = 0; };

// The unlock code: all four shoulder buttons held while the left stick makes ten turns of 32 fields.
static const char* const kCombo =
    "0*320:l1+l2+r1+r2,0-288/32*4:ly=0,4-292/32*4:lx=218+ly=37,8-296/32*4:lx=255,12-300/32*4:lx=218+ly=218,"
    "16-304/32*4:ly=255,20-308/32*4:lx=37+ly=218,24-312/32*4:lx=0,28-316/32*4:lx=37+ly=37";

static const char* const kHelp =
    "run N [script]            play N fields (1-20000), report averages, save the last picture, pause\n"
    "                          script: FIELD[*HOLD]:ACTION or FROM-TO/EVERY[*HOLD]:ACTION, comma separated, field 0 = first of this run,\n"
    "                          e.g. 0*300:r1+ly=0,20-280/24*6:triangle   buttons joined with +; sticks lx ly rx ry = 0-255, 128 centred\n"
    "                          hold defaults to 4 fields; everything is released when the run ends\n"
    "run N @file               the same with the script in a file (a terminal cuts typed lines at 1024 characters)\n"
    "run N combo               the unlock code, 320 fields long\n"
    "vu on|off                 split VU1 work into compiled and interpreted (adds a little time to the game thread)\n"
    "resolution MODE           original, balanced, or native (2532x1899 output)\n"
    "capture N                 the next run also saves the GS commands of its last N fields (1-600) for build/gs_metal\n"
    "dump                      save the 32 MB of EE memory\n"
    "peek ADDR [WORDS]         show EE memory; addresses are hexadecimal\n"
    "poke ADDR SIZE OLD NEW    change 1, 2 or 4 bytes of EE data if they hold OLD; at most 16 at a time, never code\n"
    "unpoke                    undo the pokes\n"
    "help, quit\n";

// GPU time of every command buffer the renderer submits.
class GpuClock {
  std::mutex lock_;
  std::condition_variable change_;
  u64 sent_ = 0, done_ = 0;
  double busy_ = 0, sum_ = 0, last_ = 0;  // seconds; `busy_` counts overlapping buffers once
  void finished(double from, double to) {
    std::lock_guard l(lock_);
    done_++;
    if (to > from) { sum_ += to - from; busy_ += std::max(0.0, to - std::max(from, last_)); last_ = std::max(last_, to); }
    change_.notify_all();
  }

 public:
  void watch(id<MTLCommandBuffer> cb) {
    { std::lock_guard l(lock_); sent_++; }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) { this->finished(b.GPUStartTime, b.GPUEndTime); }];
  }
  void drain(u64& buffers, double& busy, double& sum) {  // waits for the handlers of everything submitted
    std::unique_lock l(lock_);
    change_.wait(l, [&] { return done_ == sent_; });
    buffers = done_; busy = busy_ * 1000; sum = sum_ * 1000;
  }
};

// Offscreen pictures, one more than the renderer has command buffers in flight.
class Screen {
  id<MTLDevice> dev_;
  id<MTLTexture> ring_[4];
  u32 at_ = 0;

 public:
  explicit Screen(id<MTLDevice> d) : dev_(d) {}
  id<MTLTexture> next(u32 w, u32 h) {
    at_ = (at_ + 1) % 4;
    if (!ring_[at_] || ring_[at_].width != w || ring_[at_].height != h) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
      d.storageMode = MTLStorageModePrivate; d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      ring_[at_] = [dev_ newTextureWithDescriptor:d]; need(ring_[at_], nil, "picture texture");
    }
    return ring_[at_];
  }
  id<MTLTexture> last() const { return ring_[at_]; }
};

static void savePng(id<MTLCommandQueue> queue, id<MTLTexture> t, const std::string& path) {
  const NSUInteger w = t.width, h = t.height, row = w * 4;
  id<MTLBuffer> b = [t.device newBufferWithLength:row * h options:MTLResourceStorageModeShared]; need(b, nil, "picture buffer");
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
  [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:b destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * h];
  [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) need(nil, cb.error, "picture copy");
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
  CGDataProviderRef dp = CGDataProviderCreateWithData(nullptr, b.contents, row * h, nullptr);
  CGImageRef im = CGImageCreate(w, h, 8, 32, row, cs, kCGBitmapByteOrderDefault | CGBitmapInfo(kCGImageAlphaNoneSkipLast), dp, nullptr, false, kCGRenderingIntentDefault);
  NSURL* url = [NSURL fileURLWithPath:@(path.c_str())];
  CGImageDestinationRef d = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
  bool ok = im && d;
  if (ok) { CGImageDestinationAddImage(d, im, nullptr); ok = CGImageDestinationFinalize(d); }
  if (d) CFRelease(d);
  CGImageRelease(im); CGDataProviderRelease(dp); CGColorSpaceRelease(cs);
  if (!ok) throw std::runtime_error("cannot write " + path);
}

static pthread_t launch(std::function<void()> body) {  // stack and priority as in the application
  pthread_attr_t a; pthread_attr_init(&a);
  pthread_attr_setstacksize(&a, 64 << 20); pthread_attr_set_qos_class_np(&a, QOS_CLASS_USER_INTERACTIVE, 0);
  auto* f = new std::function<void()>(std::move(body));
  pthread_t t;
  const int bad = pthread_create(&t, &a, [](void* p) -> void* {
    std::unique_ptr<std::function<void()>> f(static_cast<std::function<void()>*>(p));
    @autoreleasepool { (*f)(); }
    return nullptr;
  }, f);
  pthread_attr_destroy(&a);
  if (bad) { delete f; throw std::runtime_error("cannot start a thread"); }
  return t;
}

struct Harness {
  struct Drawn { u64 prims[4]{}, batches = 0, waits = 0, pastes = 0, buffers = 0; double gpuBusy = 0, gpuSum = 0, wall = 0, cpu = 0; };  // totals

  std::string out;  // folder of this session
  Renderer renderer;
  Screen screen{renderer.device()};
  GpuClock gpu;
  Fields fields;    // the application's queue: the game waits when the renderer is two fields late
  ee::Game game;

  std::mutex lock;
  std::condition_variable change;
  u64 target = 0;   // the game pauses at the end of this field
  bool settled = false, quit = false;
  std::string error;

  // Written by the main thread, and only while the game is paused.
  ee::PadScript script;
  u64 base = 0, serial = 0;
  Stamp begin;
  // Written by the game thread before it pauses or after it goes on.
  bool tapped = false;
  u64 field = 0;
  double held = 0;
  Stamp gameBegin, gameEnd;
  tap::Counters countBegin, countEnd;
  // Written by the renderer thread before it reports `settled`.
  bool shown = false;
  Stamp end;
  Drawn drawnBegin, drawnEnd, now;
  std::string picture;
  // Capture of GS commands, armed by the main thread while everything is idle.
  u64 captureFields = 0, captureFrom = ~0ull, drawnFields = 0;
  std::ofstream capture;

  void openCapture() {  // renderer thread, between two fields
    renderer.flush();
    capture.open(path("-gs.bin"), std::ios::binary);
    auto put = [&](const void* p, size_t n) { capture.write(static_cast<const char*>(p), std::streamsize(n)); };
    put(&gs::kMagic, 8); put(renderer.memory(), gs::kVram); put(renderer.r, sizeof renderer.r);
    for (u64 i = 0; i < 16; i++) { const u64 d[2] = {gs::kDisplay + i, renderer.display[i]}; put(d, 16); }
  }
  std::string path(const char* suffix) const {
    char s[64]; std::snprintf(s, sizeof s, "/%03llu-field%06llu%s", serial, field, suffix);
    return out + s;
  }
  void failed(const std::string& what) { { std::lock_guard l(lock); if (!quit && error.empty()) error = what; } change.notify_all(); }

  void atField(u64 n) {  // game thread
    if (n < target) return;
    field = n;
    gameEnd = {wallNow(), threadCpu()}; countEnd = tap::counters();
    fields.push({});  // asks the renderer to finish
    { std::unique_lock l(lock); change.wait(l, [&] { return quit || target > n; }); }
    held = 0; countBegin = countEnd; gameBegin = {wallNow(), threadCpu()};
  }

  void draw() {  // renderer thread
    std::vector<u64> v;
    while (fields.pop(v)) @autoreleasepool {
      const Stamp from{wallNow(), threadCpu()};
      if (!v.empty()) {
        if (drawnFields++ == captureFrom) openCapture();
        if (capture.is_open()) capture.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 8));
        renderer.records(v.data(), v.size(), [&](u64 mark) {
          Screen* to = &screen;
          shown = renderer.present(mark & 1, ^(u32 w, u32 h) { return to->next(w, h); }, ^{});
        });
        now.wall += wallNow() - from.wall; now.cpu += threadCpu() - from.cpu;
      } else {
        renderer.flush(); gpu.drain(now.buffers, now.gpuBusy, now.gpuSum);
        now.wall += wallNow() - from.wall; now.cpu += threadCpu() - from.cpu;
        end = {wallNow(), processCpu()};
        // Not timed from here on.
        std::copy(renderer.prims, renderer.prims + 4, now.prims);
        now.batches = renderer.batches; now.waits = renderer.waits; now.pastes = renderer.pastes;
        drawnBegin = drawnEnd; drawnEnd = now;
        picture.clear();
        if (capture.is_open()) { capture.close(); captureFrom = ~0ull; std::printf("captured %s\n", capture ? "GS commands" : "NOTHING: write error"); }
        if (shown) { const std::string p = path(".png"); savePng(renderer.queue(), screen.last(), p); picture = p; }
        { std::lock_guard l(lock); settled = true; }
        change.notify_all();
      }
    }
  }

  // Main thread ----------------------------------------------------------------------------------------------------------
  bool wait() { std::unique_lock l(lock); change.wait(l, [&] { return settled || !error.empty(); }); return error.empty(); }
  bool run(u64 n) {
    base = field + 1; serial++;
    if (captureFields) { captureFrom = drawnFields + n - std::min(n, captureFields); captureFields = 0; }
    begin = {wallNow(), processCpu()};
    { std::lock_guard l(lock); settled = false; target = field + n; }
    change.notify_all();
    return wait();
  }
  void report(u64 n, bool counting) const {
    const double k = 1 / double(n), wall = (end.wall - begin.wall) * k;
    const Drawn &a = drawnBegin, &b = drawnEnd; const tap::Counters &p = countBegin, &q = countEnd;
    auto per = [&](u64 x, u64 y) { return double(y - x) * k; };
    std::printf("fields %llu-%llu, averages per field over %llu\n", base, field, n);
    std::printf("  wall      %.3f ms (%.1f fields/s)   cpu %.3f ms (all threads)\n", wall, 1000 / wall, (end.cpu - begin.cpu) * k);
    std::printf("  game      %.3f ms, cpu %.3f; held by renderer %.3f; of it image unit %.3f, disc %.3f, sound chip %.3f\n", (gameEnd.wall - gameBegin.wall - held) * k,
                (gameEnd.cpu - gameBegin.cpu) * k, held * k, (q.imageUnit - p.imageUnit) * k, (q.disc - p.disc) * k, (q.sound - p.sound) * k);
    std::printf("  renderer  %.3f ms, cpu %.3f; gpu wait events per field %.3f\n", (b.wall - a.wall) * k, (b.cpu - a.cpu) * k, per(a.waits, b.waits));
    std::printf("  gpu       %.3f ms busy, %.3f summed, %.2f command buffers\n", (b.gpuBusy - a.gpuBusy) * k, (b.gpuSum - a.gpuSum) * k, per(a.buffers, b.buffers));
    u64 prims = 0; for (int i = 0; i < 4; i++) prims += b.prims[i] - a.prims[i];
    std::printf("  drawing   %.1f prims (%.1f triangles, %.1f sprites, %.1f lines, %.1f points), %.1f batches, %.1f page uploads, %.0f KB images\n", double(prims) * k, per(a.prims[2], b.prims[2]),
                per(a.prims[3], b.prims[3]), per(a.prims[1], b.prims[1]), per(a.prims[0], b.prims[0]), per(a.batches, b.batches), per(a.pastes, b.pastes), per(p.imageQw, q.imageQw) / 64);
    const u64 pairs = q.pairs - p.pairs, compiled = q.compiledPairs - p.compiledPairs;
    std::printf("  vu1       %.1f programs, %.0f instruction pairs, %.1f kicks; ", per(p.programs, q.programs), double(pairs) * k, per(p.kicks, q.kicks));
    if (counting && pairs) std::printf("compiled %.2f%% (%.0f pairs in %.1f calls), interpreted %.0f pairs\n", 100 * double(compiled) / double(pairs), double(compiled) * k, per(p.compiledCalls, q.compiledCalls), double(pairs - compiled) * k);
    else std::printf(counting ? "idle\n" : "compiled share not counted (vu on)\n");
    showPicture();
  }
  void showPicture() const { std::printf("  picture   %s\n", picture.empty() ? "none, the display is off" : picture.c_str()); }
};

static std::string trimmed(const std::string& s) {
  const auto a = s.find_first_not_of(" \t\r"), z = s.find_last_not_of(" \t\r");
  return a == s.npos ? "" : s.substr(a, z - a + 1);
}
static u32 number(const std::string& s, int radix) {
  size_t used = 0; unsigned long v = 0;
  try { v = std::stoul(s, &used, radix); } catch (const std::exception&) { used = 0; }
  if (!used || used != s.size() || s[0] == '-' || v > 0xFFFFFFFFul) throw std::runtime_error("bad number \"" + s + "\"");
  return u32(v);
}

// False when the game or the renderer has failed.
static bool command(Harness& h, const std::string& line, bool& counting) {
  std::istringstream in(line);
  std::string what; in >> what;
  if (what == "run") {
    u64 n = 0;
    if (!(in >> n) || !n || n > 20000) throw std::runtime_error("run needs 1 to 20000 fields");
    std::string text; std::getline(in, text); text = trimmed(text);
    if (text == "combo") text = kCombo;
    else if (!text.empty() && text[0] == '@') {
      std::ifstream f(text.substr(1));
      if (!f) throw std::runtime_error("cannot open " + text.substr(1));
      text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
      std::erase(text, '\r');
    }
    ee::PadScript script; script.parse(text);
    u64 last = 0; for (auto& s : script.steps) last = std::max(last, s.to + s.hold);
    if (last > n) std::printf("note: the script goes on to field %llu of this run and is cut at %llu\n", last, n);
    h.script = std::move(script);
    if (!h.run(n)) return false;
    h.report(n, counting);
  } else if (what == "vu") {
    std::string s; in >> s;
    if (s != "on" && s != "off") throw std::runtime_error("vu on or vu off");
    if (!tap::countBlocks(s == "on")) throw std::runtime_error("this build has no compiled VU1 blocks: everything is interpreted");
    counting = s == "on"; std::printf("vu1 block counting %s\n", s.c_str());
  } else if (what == "resolution") {
    std::string mode; in >> mode;
    if (mode != "original" && mode != "balanced" && mode != "native") throw std::runtime_error("resolution original|balanced|native");
    h.renderer.resolution(mode != "original", 2532, 1899, mode == "balanced");
    std::printf("resolution %s\n", mode.c_str());
  } else if (what == "capture") {
    std::string n; in >> n;
    const u32 fields = number(n, 10);
    if (!fields || fields > 600) throw std::runtime_error("capture needs 1 to 600 fields");
    h.captureFields = fields;
  } else if (what == "dump") {
    h.serial++;
    const std::string p = h.path("-ee.bin");
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(tap::ram()), ee::kRam); f.close();
    if (!f) throw std::runtime_error("cannot write " + p);
    std::printf("dumped %s\n", p.c_str());
  } else if (what == "peek") {
    std::string a, c; in >> a >> c;
    const u32 at = number(a, 16), n = c.empty() ? 4 : number(c, 0);
    if (at % 4 || !n || n > 256 || at >= ee::kRam || n * 4 > ee::kRam - at) throw std::runtime_error("peek needs an aligned address below 02000000 and 1 to 256 words");
    for (u32 i = 0; i < n; i++) {
      u32 v; std::memcpy(&v, tap::ram() + at + i * 4, 4);
      if (i % 4 == 0) std::printf("%s%08x:", i ? "\n" : "", at + i * 4);
      std::printf(" %08x", v);
    }
    std::printf("\n");
  } else if (what == "poke") {
    std::string a, s, o, v, more;
    if (!(in >> a >> s >> o >> v) || in >> more) throw std::runtime_error("poke ADDR SIZE OLD NEW");
    const std::string no = tap::poke(h.game.elf, number(a, 16), number(s, 0), number(o, 0), number(v, 0));
    if (!no.empty()) throw std::runtime_error("poke refused: " + no);
    std::printf("poked %s\n", a.c_str());
  } else if (what == "unpoke") std::printf("%s\n", tap::unpoke().c_str());
  else if (what == "help") std::printf("%s", kHelp);
  else throw std::runtime_error("unknown command \"" + what + "\"; try help");
  return true;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      if (argc > 2) { std::fprintf(stderr, "usage: boss [game data folder]\n"); return 2; }
      unsetenv("FIELD"); unsetenv("NOTES");  // both change what the kernel model does
      namespace fs = std::filesystem;
      const std::string data = argc > 1 ? argv[1] : GAME_DATA;
      const fs::path out = fs::absolute("out/" + std::to_string(time(nullptr)) + "-" + std::to_string(getpid()));
      fs::create_directories(out.parent_path());
      if (!fs::create_directory(out)) throw std::runtime_error("the session folder already exists");  // so that the card is a fresh one

      id<NSObject> activity = [NSProcessInfo.processInfo beginActivityWithOptions:NSActivityUserInitiated | NSActivityLatencyCritical reason:@"Profiling"];
      auto h = std::make_unique<Harness>();
      Harness* const me = h.get();
      h->out = out.string();
      h->renderer.onCommit = [me](id<MTLCommandBuffer> cb) { me->gpu.watch(cb); };
      h->game.elf = data + "/boot.elf"; h->game.disc = data + "/disc.iso"; h->game.card = h->out + "/card";
      h->game.paced = false;  // `sound` stays empty: the sound chip is emulated, its output discarded
      h->game.input = [me](u64 field) { return field >= me->base ? me->script.at(field - me->base) : ee::PadInput{}; };
      h->game.field = [me](std::vector<u64>&& v) {
        if (!me->tapped) { me->tapped = true; tap::install([me](u64 n) { me->atField(n); }); }
        const double t = wallNow();
        me->fields.push(std::move(v));
        me->held += wallNow() - t;
      };
      h->game.soundProblem = [](const std::string& s) { std::fprintf(stderr, "sound processor: %s\n", s.c_str()); };

      const pthread_t renderer = launch([me] {
        try { me->draw(); } catch (const std::exception& e) { me->fields.close(); me->failed(std::string("renderer: ") + e.what()); }
      });
      const pthread_t game = launch([me] {
        const std::string e = me->game.run();
        me->failed(e.empty() ? "the game ended" : e);
        me->fields.close();
      });

      std::printf("device %s\nsession %s\n", h->renderer.name(), h->out.c_str());
      bool ok = h->wait(), counting = false;
      if (ok) h->showPicture();
      while (ok) {
        std::printf("ready field=%llu\n", h->field); std::fflush(stdout);
        std::string line;
        if (!std::getline(std::cin, line)) break;
        line = trimmed(line);
        if (line.empty()) continue;
        if (line == "quit") break;
        try { ok = command(*h, line, counting); } catch (const std::exception& e) { std::printf("error: %s\n", e.what()); }
      }
      if (!ok) {
        std::string what; { std::lock_guard l(h->lock); what = h->error; }
        std::printf("FAILED: %s\n", what.c_str()); std::fflush(stdout);
        _exit(1);  // the other thread may be anywhere
      }
      h->script = {};
      h->game.stop = true;
      { std::lock_guard l(h->lock); h->quit = true; }
      h->change.notify_all();
      pthread_join(game, nullptr); pthread_join(renderer, nullptr);
      h->renderer.onCommit = nullptr;  // the clock is destroyed before the renderer
      [NSProcessInfo.processInfo endActivity:activity];
      std::printf("ended at field=%llu\n", h->field); std::fflush(stdout);
      return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); std::fflush(stdout); _exit(2); }
  }
}
