// Offscreen use of the Metal renderer.
//   gs_metal                                     self-check with self-authored packets, no game data
//   gs_metal <stream> <field.png>                redraws the fields recorded by a game run and saves the last displayed one
//   gs_metal <stream> <field.png> <full.png>     also saves the full picture the window shows, made of the last fields
//   gs_metal <stream> <field.png> fast           skips the provenance renders
//   gs_metal <stream> compare <folder> [w h [balanced|surfaces|wide]]     draws the stream both ways, checks that high resolution leaves local memory alone,
//                                                compares and times the pictures and saves a matched pair as <folder>-*.png
//   gs_metal <stream> state <fields>             lists targets, offsets, textures that were drawn, and display circuits; no pixels
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>

#include <chrono>

#include "gs_renderer.hpp"

static u32 coverage(const Image& o) {  // percentage of pixels that are not black
  size_t n = 0;
  for (size_t i = 0; i < o.px.size(); i += 4) n += (o.px[i] | o.px[i + 1] | o.px[i + 2]) != 0;
  return o.px.empty() ? 0 : u32(400 * n / o.px.size());
}
// The renderer's output texture, read back.
static Image picture(Renderer& g, bool lower) {
  __block id<MTLTexture> t = nil;
  g.present(lower, ^(u32 w, u32 h) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModeShared; d.usage = MTLTextureUsageShaderWrite;
    return t = [g.device() newTextureWithDescriptor:d];
  }, ^{});
  g.flush();
  Image o;
  if (!t) return o;
  o.w = u32(t.width); o.h = u32(t.height); o.px.resize(size_t(o.w) * o.h * 4);
  [t getBytes:o.px.data() bytesPerRow:o.w * 4 fromRegion:MTLRegionMake2D(0, 0, o.w, o.h) mipmapLevel:0];
  return o;
}

static bool selfCheck() {
  Renderer g(true);
  bool all = true;
  auto report = [&](const char* what, bool ok) { std::printf("  %-34s %s\n", what, ok ? "ok" : "WRONG"); all &= ok; };
  // Spot values of the published block and column tables, then agreement of both address functions.
  report("storage tables", gs::address(0, 0, 10, 8, 0) == 64 && gs::address(0, 0, 10, 0, 1) == 2 && gs::address(48, 0, 10, 0, 0) == 24 * 64 &&
                               gs::address(2, 0, 10, 8, 0) == 1 && gs::address(19, 0, 10, 0, 2) == 33 && gs::address(19, 0, 10, 8, 4) == 98 &&
                               gs::address(20, 0, 10, 0, 6) == 129 && gs::address(20, 0, 10, 16, 0) == 4 && gs::address(10, 0, 10, 0, 16) == 8 * 128);
  report("shader addressing", g.addressesMatch());

  auto tag = [](u64 loops, u64 nreg, u64 prim, bool pre) { return loops | u64(pre) << 46 | prim << 47 | nreg << 60; };
  auto xy = [](u64 x, u64 y) { return (x * 16 + 0x6000) | (y * 16 + 0x7000) << 32; };
  ee::Gif gif;
  gif.begin();
  auto feed = [&](std::vector<u64> d) { for (size_t i = 0; i + 1 < d.size(); i += 2) gif.qword(d[i], d[i + 1]); };
  auto ad = [&](std::vector<std::pair<u32, u64>> regs) { std::vector<u64> d{tag(regs.size(), 1, 0, false), 0xE}; for (auto [n, v] : regs) { d.push_back(v); d.push_back(n); } feed(d); };
  // 640x448 32-bit target at 0, depth behind it, no tests.
  ad({{0x18, 0x6000 | 0x7000ull << 32}, {0x4C, 10ull << 16}, {0x4E, 140}, {0x40, 639ull << 16 | 447ull << 48}, {0x47, 1ull << 16 | 1ull << 17}, {0x46, 1}, {0x1A, 1}, {0x3B, 0x80ull << 32}});
  // A flat sprite and a Gouraud triangle in PACKED mode.
  feed({tag(1, 3, 6, true), 0x551, 0xFFull << 32 | 0x20, 0x80ull << 32 | 0x40, xy(64, 32), 5, xy(320, 224), 5,
        tag(3, 2, 3 | 8, true), 0x51, 255, 0x80ull << 32, xy(400, 100), 5, 255ull << 32, 0x80ull << 32, xy(600, 100), 5, 0, 0x80ull << 32 | 255, xy(400, 400), 5});
  // An 8-bit texture with a 32-bit palette, uploaded as image data: texel (x, y) has index x + 16y, colour (index, 255 - index, 7).
  auto upload = [&](u64 bp, u64 psm, u64 bw, u64 w, u64 h, const std::vector<uint8_t>& px) {
    ad({{0x50, bp << 32 | bw << 48 | psm << 56}, {0x51, 0}, {0x52, w | h << 32}, {0x53, 0}});
    std::vector<u64> d(2 + px.size() / 8); d[0] = (px.size() / 16) | 2ull << 58; std::memcpy(&d[2], px.data(), px.size()); feed(d);
  };
  std::vector<uint8_t> idx(256), pal(1024);
  for (u32 i = 0; i < 256; i++) { idx[i] = uint8_t(i); u32 j = (i & ~24u) | (i & 8) << 1 | (i & 16) >> 1; uint8_t c[4] = {uint8_t(i), uint8_t(255 - i), 7, 0x80}; std::memcpy(&pal[j * 4], c, 4); }
  upload(0x3000, 19, 2, 16, 16, idx); upload(0x3100, 0, 1, 16, 16, pal);
  const u64 tex0 = 0x3000 | 2ull << 14 | 19ull << 20 | 4ull << 26 | 4ull << 30 | 1ull << 34 | 1ull << 35 | 0x3100ull << 37 | 1ull << 61;
  ad({{0x06, tex0}, {0x14, 0}, {0x08, 0}});
  feed({tag(1, 4, 6 | 16 | 256, true), 0x5353, 0, 0, xy(100, 300), 5, 16ull * 16 | (16ull * 16) << 32, 0, xy(132, 332), 5});  // drawn at twice the size
  // Half transparent white over the flat sprite, then a sprite that must fail the depth test.
  ad({{0x42, 0 | 1ull << 2 | 0ull << 4 | 1ull << 6}});
  feed({tag(1, 3, 6 | 64, true), 0x551, 0xFFull << 32 | 0xFF, 0x40ull << 32 | 0xFF, xy(80, 40), 5, xy(90, 50), 5});
  ad({{0x47, 1ull << 16 | 3ull << 17}});
  feed({tag(1, 3, 6, true), 0x551, 0, 0, xy(200, 100), 5, xy(210, 110), 5});
  gif.field({{0, 1 | 1ull << 5 | 0xFFull << 8}, {7, 10ull << 9}, {8, 2559ull << 32 | 447ull << 44 | 3ull << 23}});
  Image out;
  g.records(gif.now.records.data(), gif.now.records.size(), [&](u64) { out = g.scanout(); });
  report("display size", out.w == 640 && out.h == 448);
  const Image full = picture(g, false);
  size_t off = 0;
  if (full.w == 640 && full.h == 896) for (size_t y = 0; y < 896; y++) off += std::memcmp(&full.px[y * 2560], &out.px[y / 2 * 2560], 2560) != 0;
  report("display on the GPU", full.w == 640 && full.h == 896 && !off);
  auto near = [&](const char* what, u32 x, u32 y, int r, int gr, int b) {
    if (out.w != 640) return report(what, false);
    const uint8_t* q = &out.px[(size_t(y) * 640 + x) * 4];
    report(what, std::abs(q[0] - r) <= 1 && std::abs(q[1] - gr) <= 1 && std::abs(q[2] - b) <= 1);
  };
  near("sprite first pixel", 64, 32, 0x20, 0xFF, 0x40);
  near("sprite last pixel", 319, 223, 0x20, 0xFF, 0x40);
  near("outside left", 63, 32, 0, 0, 0);
  near("outside right", 320, 224, 0, 0, 0);
  const double u = 50 / 200.0, v = 60 / 300.0;  // (450,160) in the triangle (400,100) (600,100) (400,400)
  near("Gouraud interpolation", 450, 160, int((1 - u - v) * 255), int(u * 255), int(v * 255));
  near("palette texture, index 0", 100, 300, 0, 255, 7);
  near("palette texture, index 0xA9", 100 + 2 * 9, 300 + 2 * 10, 0xA9, 0xFF - 0xA9, 7);
  near("blending", 85, 45, (255 - 0x20) / 2 + 0x20, 255, (255 - 0x40) / 2 + 0x40);
  near("depth test", 205, 105, 0x20, 0xFF, 0x40);
  // Interpolating equal values gives that value everywhere: with alpha 128 at every vertex, a test for 128 passes on every pixel.
  // The same triangles are drawn flat first, so the pixels they cover are known.
  auto triangles = [&](u64 mode) {
    Renderer t(true);
    ee::Gif s; s.begin();
    std::vector<u64> d;
    auto put = [&](u32 n, u64 v) { d.push_back(tag(1, 1, 0, false)); d.push_back(0xE); d.push_back(v); d.push_back(n); };
    for (auto [n, v] : std::vector<std::pair<u32, u64>>{{0x18, 0}, {0x4C, 10ull << 16}, {0x4E, 140 | 1ull << 32}, {0x40, 639ull << 16 | 447ull << 48}, {0x46, 1}, {0x1A, 1},
                                                        {0x47, mode ? 1 | 5 << 1 | 128 << 4 | 1ull << 16 | 1ull << 17 : 1ull << 16 | 1ull << 17}}) put(n, v);
    u32 seed = 7; auto rnd = [&](u32 n) { seed = seed * 1664525 + 1013904223; return u64(seed >> 8) % n; };
    for (int i = 0; i < 300; i++) {
      put(0, 3 | mode << 3);
      const u64 rgb = rnd(256) | rnd(256) << 8 | rnd(256) << 16;
      for (int j = 0; j < 3; j++) { put(1, rgb | 128ull << 24); put(5, rnd(640 * 16) | rnd(448 * 16) << 16); }
    }
    for (size_t i = 0; i < d.size(); i += 2) s.qword(d[i], d[i + 1]);
    t.records(s.now.records.data(), s.now.records.size(), nullptr);
    std::vector<u32> o(size_t(640) * 448);
    for (u32 y = 0; y < 448; y++) for (u32 x = 0; x < 640; x++) o[y * 640 + x] = gs::read(t.memory(), 0, 0, 10, x, y);
    return std::pair{o, t.drawn()};
  };
  auto [flat, flatPixels] = triangles(0);
  auto [smooth, smoothPixels] = triangles(1);
  size_t wrong = 0; for (size_t i = 0; i < flat.size(); i++) wrong += flat[i] != smooth[i];
  std::printf("  constant colour: %u pixels drawn flat, %u interpolated with alpha test 128, %zu of the final pixels differ\n", flatPixels, smoothPixels, wrong);
  report("constant colour is exact", !wrong && flatPixels == smoothPixels);
  // A chain of copies, each reading what the one before drew: 16-pixel squares move from left to right, so the first colour must
  // reach the last square. Every step is a primitive that reads the current target.
  {
    ee::Gif s; s.begin(); Renderer t(true);
    auto put = [&](u32 n, u64 v) { s.qword(tag(1, 1, 0, false), 0xE); s.qword(v, n); };
    for (auto [n, v] : std::vector<std::pair<u32, u64>>{{0x18, 0}, {0x4C, 10ull << 16}, {0x4E, 140 | 1ull << 32}, {0x40, 639ull << 16 | 447ull << 48}, {0x46, 1}, {0x1A, 1}, {0x47, 1ull << 16 | 1ull << 17},
                                                        {0x06, 10ull << 14 | 10ull << 26 | 9ull << 30 | 1ull << 34 | 1ull << 35}, {0x14, 0}, {0x08, 0}, {0, 6}, {1, 0x80123456}, {5, 0}, {5, 256 | 256 << 16}}) put(n, v);
    put(0, 6 | 1 << 4 | 1 << 8);
    for (u64 i = 1; i < 40; i++) { put(3, (i - 1) * 256); put(5, i * 256); put(3, i * 256 | 256ull << 16); put(5, (i + 1) * 256 | 256ull << 16); }
    t.records(s.now.records.data(), s.now.records.size(), nullptr);
    report("reading the current target", gs::read(t.memory(), 0, 0, 10, 639, 15) == 0x80123456 && t.batches == 40);
  }
  std::printf("metal device=%s primitives=%llu pixels=%u result=%s\n", g.name(), g.prims[0] + g.prims[1] + g.prims[2] + g.prims[3], g.drawn(), all ? "PASS" : "FAIL");
  return all;
}

static void savePng(const Image& o, const char* path) {
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
  CGDataProviderRef dp = CGDataProviderCreateWithData(nullptr, o.px.data(), o.px.size(), nullptr);
  CGImageRef im = CGImageCreate(o.w, o.h, 8, 32, o.w * 4, cs, kCGBitmapByteOrderDefault | CGBitmapInfo(kCGImageAlphaNoneSkipLast), dp, nullptr, false, kCGRenderingIntentDefault);
  auto url = [NSURL fileURLWithPath:@(path)];
  CGImageDestinationRef d = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, CFSTR("public.png"), 1, nullptr);
  bool ok = im && d;
  if (ok) { CGImageDestinationAddImage(d, im, nullptr); ok = CGImageDestinationFinalize(d); }
  if (d) CFRelease(d);
  CGImageRelease(im); CGDataProviderRelease(dp); CGColorSpaceRelease(cs);
  if (!ok) throw std::runtime_error("cannot write the image");
}

// Numbers that tell a cleared or flat screen from structured content without showing the picture.
static void describe(const Image& o) {
  std::set<u32> colours; u64 lit = 0, edges = 0, sum = 0; double sq = 0;
  std::vector<u64> rows(8), cols(8);
  auto lum = [&](u32 x, u32 y) { const uint8_t* q = &o.px[(size_t(y) * o.w + x) * 4]; return (q[0] * 2 + q[1] * 5 + q[2]) / 8; };
  for (u32 y = 0; y < o.h; y++) for (u32 x = 0; x < o.w; x++) {
    u32 c; std::memcpy(&c, &o.px[(size_t(y) * o.w + x) * 4], 4); colours.insert(c);
    int l = lum(x, y); sum += u64(l); sq += double(l) * l;
    if (c & 0xFFFFFF) { lit++; rows[y * 8 / o.h]++; cols[x * 8 / o.w]++; }
    if (x && std::abs(l - lum(x - 1, y)) > 16) edges++;
  }
  const double n = double(o.w) * o.h, mean = double(sum) / n;
  std::printf("image: %ux%u non-black=%.2f%% distinct_colours=%zu mean_luma=%.2f deviation=%.2f strong_edges=%llu\n", o.w, o.h, 100 * double(lit) / n, colours.size(), mean,
              std::sqrt(std::max(0.0, sq / n - mean * mean)), edges);
  std::printf("non-black share by eighth: rows"); for (u64 v : rows) std::printf(" %.0f%%", 800 * double(v) / n);
  std::printf(", columns"); for (u64 v : cols) std::printf(" %.0f%%", 800 * double(v) / n);
  std::printf("\n");
  // A picture put together with wrong memory addressing jumps at the storage block and page borders more than elsewhere.
  auto step = [&](bool across, u32 every) {
    u64 on = 0, off = 0, nOn = 0, nOff = 0;
    for (u32 y = 1; y < o.h; y++) for (u32 x = 1; x < o.w; x++) {
      u64 d = u64(std::abs(lum(x, y) - (across ? lum(x - 1, y) : lum(x, y - 1))));
      if ((across ? x : y) % every) { off += d; nOff++; } else { on += d; nOn++; }
    }
    return std::pair{double(on) / double(std::max<u64>(nOn, 1)), double(off) / double(std::max<u64>(nOff, 1))};
  };
  std::printf("mean brightness step on/off storage borders:");
  for (auto [across, every] : {std::pair{true, 8u}, {true, 64u}, {false, 8u}, {false, 32u}}) { auto [on, off] = step(across, every); std::printf(" %c%u %.2f/%.2f", across ? 'x' : 'y', every, on, off); }
  std::printf("\nvertical step by line within a block:");
  for (u32 p = 0; p < 8; p++) {
    u64 s = 0, k = 0;
    for (u32 y = p ? p : 8; y < o.h; y += 8) for (u32 x = 0; x < o.w; x++) { s += u64(std::abs(lum(x, y) - lum(x, y - 1))); k++; }
    std::printf(" %.2f", double(s) / double(std::max<u64>(k, 1)));
  }
  std::printf("\n");
}

static double differing(const Image& a, const Image& b) {
  if (a.px.size() != b.px.size() || a.px.empty()) return 100;
  size_t n = 0;
  for (size_t i = 0; i < a.px.size(); i += 4) n += std::memcmp(&a.px[i], &b.px[i], 4) != 0;
  return 400.0 * double(n) / double(a.px.size());
}

// Render state of the first fields, one line for every run of vertices that share it. Strips that differ in scissor columns alone count as one.
static void state(const std::vector<u64>& d, size_t head, int show) {
  u64 r[128], disp[16]{}, seq = 0, vertices = 0, uv[2]{}; int field = 0;
  std::memcpy(r, &d[1 + gs::kVram / 8], sizeof r);
  using Pages = std::bitset<512>;
  auto pages = [](u32 psm, u32 bp, u32 bw, u32 w, u32 h) {
    Pages s; if (!gs::known(psm)) return s;
    const u32 perPage = psm == gs::T8 ? 8192 : psm == gs::T4 ? 16384 : gs::bits(psm) == 16 ? 4096 : 2048;
    for (u32 y = 0; y < h; y += 8) for (u32 x = 0; x < w; x += 8) s.set(gs::address(psm, bp, bw, x, y) / perPage & 511);
    return s;
  };
  std::map<u64, Pages> cache; Pages drawn; std::string last; int x0 = 0, x1 = 0, y0 = 0, y1 = 0;
  auto out = [&] {
    if (vertices) std::printf("f%d #%llu %s n=%llu x %.2f..%.2f y %.2f..%.2f uv %llu,%llu %llu,%llu\n", field, seq++, last.c_str(), vertices, x0 / 16., x1 / 16., y0 / 16., y1 / 16.,
                              uv[1] & 0x3FFF, uv[1] >> 16 & 0x3FFF, uv[0] & 0x3FFF, uv[0] >> 16 & 0x3FFF);
    vertices = 0;
  };
  for (size_t i = head; i + 1 < d.size() && field < show; i += 2) {
    u64 k = d[i], a = d[i + 1];
    if (k == gs::kImage) { i += a * 2; continue; }
    if (k == gs::kField) {
      out(); std::printf("f%d end mark=%llu pmode=%llx smode2=%llx", field++, a, disp[0], disp[2]); seq = 0;
      for (u32 c = 0; c < 2; c++) { const u64 f = disp[7 + 2 * c]; std::printf(" [fbp %llx bw %llu psm %llu at %llu,%llu display %llx]", f & 511, f >> 9 & 63, f >> 15 & 31, f >> 32 & 2047, f >> 43 & 2047, disp[8 + 2 * c]); }
      std::printf("\n"); continue;
    }
    if (k >= gs::kDisplay) { disp[(k - gs::kDisplay) & 15] = a; continue; }
    if (k == 0x16 || k == 0x17) { constexpr u64 keep = ~(0x3Full << 20 | ~0ull << 37); k -= 0x10; a = (r[k] & keep) | (a & ~keep); }
    if (k >= 128) continue;
    r[k] = a;
    if (k == 0x53 && (a & 3)) std::printf("f%d transfer direction %llu\n", field, a & 3);
    if (k != 4 && k != 5 && k != 12 && k != 13) continue;
    const u64 p = r[0x1A] & 1 ? r[0] : (r[0x1B] & ~7ull) | (r[0] & 7); const u32 c = p >> 9 & 1;
    const u64 fr = r[0x4C + c], z = r[0x4E + c], t = r[6 + c], sc = r[0x40 + c], of = r[0x18 + c], t1 = r[0x14 + c];
    const Pages target = [&] { const u64 key = 1ull << 63 | (fr & 0x3FFFFFFF) | (sc >> 16 & 2047) << 30 | (sc >> 48 & 2047) << 41; auto [e, fresh] = cache.try_emplace(key);
                               if (fresh) e->second = pages(fr >> 24 & 63, u32(fr & 511) * 32, fr >> 16 & 63, std::min<u32>((sc >> 16 & 2047) + 1, 1024), std::min<u32>((sc >> 48 & 2047) + 1, 1024)); return e->second; }();
    char s[640]; int n = std::snprintf(s, sizeof s, "FB %llx/%llu/%llu mask %llx Z %llx/%llu/%llu lines %llu-%llu offset %.4f,%.4f prim %llu blend %llx test %llx", fr & 511, fr >> 16 & 63, fr >> 24 & 63, fr >> 32,
                                       z & 511, z >> 24 & 15, z >> 32 & 1, sc >> 32 & 2047, sc >> 48 & 2047, double(of & 65535) / 16, double(of >> 32 & 65535) / 16, p & 7, p >> 6 & 1 ? r[0x42 + c] : 0, r[0x47 + c]);
    if (p >> 4 & 1) {
      auto [e, fresh] = cache.try_emplace(t & 0x3FFFFFFFFull);
      if (fresh) e->second = pages(t >> 20 & 63, t & 0x3FFF, t >> 14 & 63, 1u << std::min<u64>(t >> 26 & 15, 10), 1u << std::min<u64>(t >> 30 & 15, 10));
      if ((e->second & drawn).any()) std::snprintf(s + n, sizeof s - size_t(n), " DRAWN%s %llx/%llu/%llu %llux%llu fst %llu mag %llu min %llu k %lld lcm %llu tfx %llu tcc %llu clamp %llx", (e->second & target).any() ? "+TARGET" : "", t & 0x3FFF, t >> 14 & 63, t >> 20 & 63,
                                                   1ull << (t >> 26 & 15), 1ull << (t >> 30 & 15), p >> 8 & 1, t1 >> 5 & 1, t1 >> 6 & 7, t1 >> 32 & 0xFFF, t1 & 1, t >> 35 & 3, t >> 34 & 1, r[8 + c]);
      else std::snprintf(s + n, sizeof s - size_t(n), " texture");
    }
    if (s != last) { out(); last = s; }
    drawn |= target;
    const int X = int(a & 65535) - int(of & 65535), Y = int(a >> 16 & 65535) - int(of >> 32 & 65535);
    if (!vertices++) { x0 = x1 = X; y0 = y1 = Y; }
    x0 = std::min(x0, X); x1 = std::max(x1, X); y0 = std::min(y0, Y); y1 = std::max(y1, Y); uv[1] = uv[0]; uv[0] = r[3];
  }
}

static Image read(id<MTLCommandQueue> queue, id<MTLTexture> t) {
  Image o; if (!t) return o;
  o.w = u32(t.width); o.h = u32(t.height); o.px.resize(size_t(o.w) * o.h * 4);
  id<MTLBuffer> b = [t.device newBufferWithLength:o.px.size() options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
  [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(o.w, o.h, 1) toBuffer:b destinationOffset:0 destinationBytesPerRow:o.w * 4 destinationBytesPerImage:o.px.size()];
  [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
  std::memcpy(o.px.data(), b.contents, o.px.size());
  return o;
}
// Mean over the area of every pixel of a w by h picture, or linear interpolation when it is larger.
static Image scaled(const Image& a, u32 w, u32 h) {
  Image o; o.w = w; o.h = h; o.px.resize(size_t(w) * h * 4, 255);
  const double rx = double(a.w) / w, ry = double(a.h) / h; const int nx = std::max(1, int(std::ceil(rx))), ny = std::max(1, int(std::ceil(ry)));
  for (u32 y = 0; y < h; y++) for (u32 x = 0; x < w; x++) for (u32 c = 0; c < 3; c++) {
    double sum = 0;
    for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
      const double u = std::clamp((x + (i + 0.5) / nx) * rx - 0.5, 0.0, a.w - 1.0), v = std::clamp((y + (j + 0.5) / ny) * ry - 0.5, 0.0, a.h - 1.0);
      const u32 x0 = u32(u), y0 = u32(v), x1 = std::min(x0 + 1, a.w - 1), y1 = std::min(y0 + 1, a.h - 1); const double fx = u - x0, fy = v - y0;
      auto at = [&](u32 X, u32 Y) { return double(a.px[(size_t(Y) * a.w + X) * 4 + c]); };
      sum += (at(x0, y0) * (1 - fx) + at(x1, y0) * fx) * (1 - fy) + (at(x0, y1) * (1 - fx) + at(x1, y1) * fx) * fy;
    }
    o.px[(size_t(y) * w + x) * 4 + c] = uint8_t(sum / (nx * ny) + 0.5);
  }
  return o;
}
struct Likeness { double psnr, mean, correlation, off; };  // `off`: share of pixels that differ by more than 24 somewhere
static Likeness likeness(const Image& a, const Image& b) {
  double e = 0, d = 0, sa = 0, sb = 0, aa = 0, bb = 0, ab = 0; size_t off = 0, n = 0;
  for (size_t i = 0; i + 3 < std::min(a.px.size(), b.px.size()); i += 4) {
    int worst = 0;
    for (size_t c = 0; c < 3; c++) { const double x = a.px[i + c], y = b.px[i + c]; e += (x - y) * (x - y); d += y - x; sa += x; sb += y; aa += x * x; bb += y * y; ab += x * y; worst = std::max(worst, std::abs(int(x) - int(y))); n++; }
    off += worst > 24;
  }
  const double k = double(n), va = aa / k - sa * sa / k / k, vb = bb / k - sb * sb / k / k;
  return {e ? 10 * std::log10(255 * 255 * k / e) : 99, d / k, va > 0 && vb > 0 ? (ab / k - sa * sb / k / k) / std::sqrt(va * vb) : 1, 300.0 * double(off) / k};
}
// Mean brightness step between neighbours: how much detail there is at the scale of single pixels.
static double detail(const Image& o) {
  auto lum = [&](u32 x, u32 y) { const uint8_t* q = &o.px[(size_t(y) * o.w + x) * 4]; return q[0] * 0.25 + q[1] * 0.625 + q[2] * 0.125; };
  double s = 0; for (u32 y = 1; y < o.h; y++) for (u32 x = 1; x < o.w; x++) { const double a = lum(x, y) - lum(x - 1, y), b = lum(x, y) - lum(x, y - 1); s += a * a + b * b; }
  return std::sqrt(s / (double(o.w - 1) * (o.h - 1)));
}
static int compare(const std::vector<u64>& d, size_t head, const std::string& out, u32 w, u32 h, const std::string& mode) {
  const bool balanced = mode == "balanced", wide = mode == "wide", surfaces = wide || mode == "surfaces";
  struct Run { std::vector<double> intervals; Image shown, samples, plain; std::vector<uint8_t> memory; double gpu = 0, wall = 0, worst = 0; u64 fields = 0, batches = 0, fine = 0, rereads = 0; };
  auto play = [&](bool fine, bool timed) {
    Run o; Renderer g; if (fine) g.resolution(true, w, h, balanced, surfaces, wide);
    g.load(reinterpret_cast<const uint8_t*>(&d[1]), &d[1 + gs::kVram / 8]);
    id<MTLTexture> t = nil; id<MTLTexture> __strong* shown = &t;
    std::vector<id<MTLCommandBuffer>> commands;
    std::vector<size_t> boundaries;
    g.onCommit = [&](id<MTLCommandBuffer> cb) { commands.push_back(cb); };
    const auto from = std::chrono::steady_clock::now();
    g.records(d.data() + head, d.size() - head, [&](u64 v) {
      g.present(v & 1, ^(u32 pw, u32 ph) {
        if (*shown && (*shown).width == pw && (*shown).height == ph) return *shown;
        MTLTextureDescriptor* k = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:pw height:ph mipmapped:NO];
        k.storageMode = MTLStorageModePrivate; k.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        return *shown = [g.device() newTextureWithDescriptor:k];
      }, ^{});
      boundaries.push_back(commands.size());
    });
    g.flush();
    o.wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count(); o.fields = g.fields; o.batches = g.batches; o.fine = g.fineBatches; o.rereads = g.rereads;
    // Metal can overlap successive command buffers. Count each occupied interval once.
    std::vector<std::pair<double, double>> spans;
    for (id<MTLCommandBuffer> cb : commands) spans.emplace_back(cb.GPUStartTime, cb.GPUEndTime);
    std::sort(spans.begin(), spans.end());
    double until = 0;
    for (auto [start, end] : spans) {
      o.gpu += std::max(0.0, end - std::max(start, until)) * 1000;
      o.worst = std::max(o.worst, (end - start) * 1000);
      until = std::max(end, until);
    }
    if (timed && !spans.empty()) {
      double last = spans.front().first;
      size_t i = 0;
      for (size_t limit : boundaries) {
        double end = last;
        while (i < limit) { end = std::max(end, commands[i].GPUEndTime); ++i; }
        o.intervals.push_back((end - last) * 1000);
        last = end;
      }
      std::sort(o.intervals.begin(), o.intervals.end());
    }
    if (timed) return o;
    o.shown = read(g.queue(), t); if (fine && !surfaces) o.samples = read(g.queue(), g.sampledField());
    const uint8_t* m = g.memory(); o.memory.assign(m, m + gs::kVram); o.plain = g.scanout();
    return o;
  };
  const Run a = play(false, false), b = play(true, false), ta = play(false, true), tb = play(true, true);
  const double n = double(std::max<u64>(a.fields, 1));
  const bool same = a.memory == b.memory;
  std::printf("compare: %llu fields; local memory after both runs %s\n", a.fields, same ? "identical" : "DIFFERS");
  std::printf("compare: original   %.2f ms GPU busy per field (longest buffer %.2f), %.2f ms wall, %.0f batches\n", ta.gpu / n, ta.worst, ta.wall / n, double(ta.batches) / n);
  std::printf("compare: high       %.2f ms GPU busy per field (longest buffer %.2f), %.2f ms wall, %.0f batches and %.0f with samples, %llu reads of the own target\n", tb.gpu / n, tb.worst, tb.wall / n, double(tb.batches) / n, double(tb.fine) / n, tb.rereads);
  std::printf("compare: pictures   original %ux%u, high %ux%u from %ux%u samples\n", a.shown.w, a.shown.h, b.shown.w, b.shown.h, surfaces ? b.shown.w : b.samples.w, surfaces ? b.shown.h : b.samples.h);
  const auto& times = tb.intervals;
  if (!times.empty()) std::printf("compare: GPU completion intervals p50 %.2f p95 %.2f max %.2f ms, %zu/%zu at or above 20 ms\n",
      times[times.size() / 2], times[(times.size() * 95 - 1) / 100], times.back(),
      size_t(times.end() - std::lower_bound(times.begin(), times.end(), 20.0)), times.size());
  if (surfaces) {
    savePng(b.shown, (out + "-high.png").c_str());
    return same && b.fine && b.shown.w == w && b.shown.h == h ? 0 : 1;
  }
  if (!b.samples.w || !a.plain.w) { std::printf("compare: nothing was drawn at high resolution\n"); return same ? 0 : 1; }
  // The sample at the very place where the console takes its own, for either field, must agree with the console's pixel.
  const u32 sx = b.samples.w / a.plain.w, sy = b.samples.h / a.plain.h;
  for (u32 j : {0u, sy / 2}) {
    Image s = a.plain;
    for (u32 y = 0; y < s.h; y++) for (u32 x = 0; x < s.w; x++) std::memcpy(&s.px[(size_t(y) * s.w + x) * 4], &b.samples.px[(size_t(y * sy + j) * b.samples.w + x * sx) * 4], 4);
    const auto k = likeness(a.plain, s);
    std::printf("compare: samples at line +%u/%u against the console's pixels: psnr %.1f, mean %+.2f, correlation %.4f, far off %.2f%%\n", j, sy, k.psnr, k.mean, k.correlation, k.off);
  }
  size_t vary = 0;
  for (u32 y = 0; y < a.plain.h; y++) for (u32 x = 0; x < a.plain.w; x++) {
    u32 first; std::memcpy(&first, &b.samples.px[(size_t(y * sy) * b.samples.w + x * sx) * 4], 4); bool v = false;
    for (u32 i = 0; i < sx * sy && !v; i++) v = std::memcmp(&first, &b.samples.px[(size_t(y * sy + i / sx) * b.samples.w + x * sx + i % sx) * 4], 4) != 0;
    vary += v;
  }
  const Image small = scaled(b.shown, a.shown.w, a.shown.h), large = scaled(a.shown, b.shown.w, b.shown.h);
  const auto k = likeness(a.shown, small);
  std::printf("compare: whole picture at the original size: psnr %.1f, mean %+.2f, correlation %.4f, far off %.2f%%\n", k.psnr, k.mean, k.correlation, k.off);
  std::printf("compare: pixels whose samples differ %.1f%%; detail per screen pixel: original enlarged %.2f, high %.2f\n", 100.0 * double(vary) / (double(a.plain.w) * a.plain.h), detail(large), detail(b.shown));
  savePng(large, (out + "-original.png").c_str()); savePng(b.shown, (out + "-high.png").c_str());
  std::printf("compare: saved %s-original.png and %s-high.png\n", out.c_str(), out.c_str());
  return same ? 0 : 1;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      if (argc < 3) return selfCheck() ? 0 : 1;
      std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
      if (!f) throw std::runtime_error("cannot open the stream");
      std::vector<u64> d(size_t(f.tellg()) / 8);
      f.seekg(0); f.read(reinterpret_cast<char*>(d.data()), std::streamsize(d.size() * 8));
      constexpr size_t head = 1 + gs::kVram / 8 + 128;
      if (d.size() < head || d[0] != gs::kMagic) throw std::runtime_error("not a GS command stream");
      if (argc > 3 && std::string(argv[2]) == "compare") return compare(d, head, argv[3], argc > 5 ? u32(std::atoi(argv[4])) : 3024, argc > 5 ? u32(std::atoi(argv[5])) : 1900, argc > 6 ? argv[6] : "");
      if (argc > 3 && std::string(argv[2]) == "state") { state(d, head, std::atoi(argv[3])); return 0; }
      Renderer g(true);
      g.load(reinterpret_cast<const uint8_t*>(&d[1]), &d[1 + gs::kVram / 8]);
      // Drawing alone, timed the way the window does it: nothing is read back between fields.
      {
        Renderer h; h.load(reinterpret_cast<const uint8_t*>(&d[1]), &d[1 + gs::kVram / 8]); h.flush();
        const u64 waits = h.waits; auto t = std::chrono::steady_clock::now();
        h.records(d.data() + head, d.size() - head, [&](u64) { h.present(false, ^(u32, u32) { return id<MTLTexture>(nil); }, ^{}); });
        h.flush();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(), n = double(std::max<u64>(h.fields, 1));
        std::printf("image: %.2f ms per field, %.0f batches, %.1f waits for the GPU\n", ms / n, double(h.batches) / n, double(h.waits - waits) / n);
      }
      auto play = [&](Renderer& r, Image& last, const std::function<void(u64)>& more) {
        r.records(d.data() + head, d.size() - head, [&](u64 v) { Image i = r.scanout(); if (i.w) last = std::move(i); if (more) more(v); });
      };
      Image out, before, full; std::vector<u32> lit;
      std::pair<double, double> comb;  // mean step between neighbouring lines when the newest field is taken as the upper or as the lower one
      play(g, out, [&](u64 v) {
        lit.push_back(coverage(out)); full = picture(g, v ? v & 1 : g.fields & 1);
        if (before.px.size() == out.px.size()) {
          const size_t row = out.w * 4; double a = 0, b = 0;
          for (size_t i = 0; i + row < out.px.size(); i++) { a += std::abs(before.px[i] - out.px[i + row]); b += std::abs(out.px[i] - before.px[i + row]); }
          comb = {a / double(out.px.size()), b / double(out.px.size())};
          if (v) std::printf("image: field parity %llu, step as upper %.3f, as lower %.3f\n", v & 1, comb.first, comb.second);
        }
        before = out;
      });
      std::printf("metal device=%s fields=%llu points=%llu lines=%llu triangles=%llu sprites=%llu textured=%llu blended=%llu outside=%llu pixels_written=%u\n", g.name(), g.fields,
                  g.prims[0], g.prims[1], g.prims[2], g.prims[3], g.textured, g.blended, g.empty, g.drawn());
      std::printf("texture formats:"); for (u32 p : g.formats) std::printf(" %u", p);
      for (auto& [what, n] : g.undefined) std::printf("; NOT DRAWN: %llu primitives with undefined %s format %u", n, what.first.c_str(), what.second);
      std::printf("; automatic mip levels ignored %llu times\nnon-black %% by field:", g.autoMip);
      for (u32 v : lit) std::printf(" %u", v);
      std::printf("\n");
      if (!out.w) { std::printf("the display circuits were never on: no image\n"); return 1; }
      describe(out);
      if (argc > 3) {
        savePng(out, argv[2]); std::printf("saved %s\n", argv[2]);
        if (std::string(argv[3]) != "fast") { savePng(full, argv[3]); std::printf("image: full picture %ux%u saved %s\n", full.w, full.h, argv[3]); }
        return 0;
      }
      auto again = [&](bool noise, bool drawing) {
        std::vector<uint8_t> m(reinterpret_cast<const uint8_t*>(&d[1]), reinterpret_cast<const uint8_t*>(&d[1]) + gs::kVram);
        u32 s = 1;
        if (noise) for (auto& b : m) { s = s * 1664525 + 1013904223; b = uint8_t(s >> 24); }
        Renderer h; h.drawing = drawing;
        h.load(m.data(), &d[1 + gs::kVram / 8]);
        Image i; play(h, i, nullptr);
        return i;
      };
      std::printf("provenance: %.2f%% of pixels change when graphics memory starts as noise, %.2f%% when primitives are not drawn\n", differing(out, again(true, true)),
                  differing(out, again(false, false)));
      savePng(out, argv[2]);
      std::printf("saved %s\n", argv[2]);
      return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 2; }
  }
}
