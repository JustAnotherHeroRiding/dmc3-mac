// Compares a 512x512 reference capture with a 2532x1899 capture of the same moment, offline.
// Build: xcrun clang++ -std=c++20 -O3 -Wall -Wextra quality.cpp -framework CoreGraphics -framework ImageIO -framework CoreFoundation -o quality
// Usage: quality REFERENCE OUTPUT [--crops NEW_FOLDER] [--grid N]...
//
// Composition: the output is averaged down to 512x512 (both show the same 4:3 picture) and registered against the reference.
// Upscaling: a line interpolated from n samples lies in the space spanned by the n interpolation kernels. The nearest member of that
// space is found by least squares, without using the reference; what remains is only rounding if the line was made that way. The
// same grid moved by half a sample is the control: smooth content fits both, interpolated content only the right one.
// The two axes are judged apart, since a renderer may be native in one of them only.
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr int kRef = 512, kW = 2532, kH = 1899, kTile = 64;
static constexpr double kFits = 1.2, kDetail = 3;  // levels rms on pixels near edges

struct Image {
  int w = 0, h = 0;
  std::vector<uint8_t> px;  // RGB
  bool lossy = false;
  const uint8_t* at(int x, int y) const { return &px[(size_t(y) * w + x) * 3]; }
  uint8_t* at(int x, int y) { return &px[(size_t(y) * w + x) * 3]; }
};
using Plane = std::vector<double>;  // kRef x kRef
struct Area { int x0, y0, x1, y1; };  // the end is exclusive
static double luma(const uint8_t* p) { return 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]; }

static CFURLRef url(const std::string& path) { return CFURLCreateFromFileSystemRepresentation(nullptr, reinterpret_cast<const UInt8*>(path.data()), CFIndex(path.size()), false); }
static Image load(const std::string& path) {
  CFURLRef u = url(path);
  CGImageSourceRef src = u ? CGImageSourceCreateWithURL(u, nullptr) : nullptr;
  CGImageRef im = src ? CGImageSourceCreateImageAtIndex(src, 0, nullptr) : nullptr;
  if (!im) throw std::runtime_error("cannot read " + path);
  Image o; o.w = int(CGImageGetWidth(im)); o.h = int(CGImageGetHeight(im));
  CFStringRef type = CGImageSourceGetType(src);
  o.lossy = type && !CFEqual(type, CFSTR("public.png")) && !CFEqual(type, CFSTR("public.tiff")) && !CFEqual(type, CFSTR("com.microsoft.bmp"));
  // Drawn in the picture's own colour space, so that the stored values are kept.
  CGColorSpaceRef own = CGImageGetColorSpace(im), cs = own && CGColorSpaceGetModel(own) == kCGColorSpaceModelRGB && CGColorSpaceSupportsOutput(own) ? CGColorSpaceRetain(own) : CGColorSpaceCreateDeviceRGB();
  std::vector<uint8_t> raw(size_t(o.w) * o.h * 4);
  CGContextRef g = CGBitmapContextCreate(raw.data(), o.w, o.h, 8, size_t(o.w) * 4, cs, uint32_t(kCGImageAlphaNoneSkipLast));
  if (!g) throw std::runtime_error("cannot decode " + path);
  CGContextSetInterpolationQuality(g, kCGInterpolationNone);
  CGContextDrawImage(g, CGRectMake(0, 0, o.w, o.h), im);
  o.px.resize(size_t(o.w) * o.h * 3);
  for (size_t i = 0; i < size_t(o.w) * o.h; i++) for (int c = 0; c < 3; c++) o.px[i * 3 + c] = raw[i * 4 + c];
  CGContextRelease(g); CGColorSpaceRelease(cs); CGImageRelease(im); CFRelease(src); CFRelease(u);
  return o;
}
static void save(const Image& im, const std::string& path) {
  CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
  CGDataProviderRef dp = CGDataProviderCreateWithData(nullptr, im.px.data(), im.px.size(), nullptr);
  CGImageRef o = CGImageCreate(im.w, im.h, 8, 24, size_t(im.w) * 3, cs, CGBitmapInfo(kCGImageAlphaNone), dp, nullptr, false, kCGRenderingIntentDefault);
  CFURLRef u = url(path);
  CGImageDestinationRef d = u ? CGImageDestinationCreateWithURL(u, CFSTR("public.png"), 1, nullptr) : nullptr;
  bool ok = o && d;
  if (ok) { CGImageDestinationAddImage(d, o, nullptr); ok = CGImageDestinationFinalize(d); }
  if (d) CFRelease(d);
  if (u) CFRelease(u);
  CGImageRelease(o); CGDataProviderRelease(dp); CGColorSpaceRelease(cs);
  if (!ok) throw std::runtime_error("cannot write " + path);
}

// Interpolation from n samples to N pixels, both spread evenly over the same length ---------------------------------------
enum Kernel { Nearest, Linear, Cubic, Lanczos, kKernels };
static const char* const kNames[] = {"nearest", "bilinear", "bicubic", "lanczos3"};
class Basis {
  int taps_, first_;
  std::vector<int> at_;
  std::vector<double> w_, l_;  // weights; banded Cholesky factor of the normal equations
  static double weight(Kernel k, double x) {
    x = std::abs(x);
    if (k == Linear) return std::max(0.0, 1 - x);
    if (k == Cubic) return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0;
    if (x < 1e-9) return 1;
    return x < 3 ? 3 * std::sin(M_PI * x) * std::sin(M_PI * x / 3) / (M_PI * M_PI * x * x) : 0;
  }

 public:
  int n, N;
  Kernel kernel;
  Basis(int from, int to, Kernel k, double phase = 0) : n(from), N(to), kernel(k) {
    taps_ = k == Nearest ? 1 : k == Linear ? 2 : k == Cubic ? 4 : 6; first_ = 1 - taps_ / 2;
    at_.resize(size_t(N) * taps_); w_.resize(at_.size()); l_.assign(size_t(n) * taps_, 0);
    for (int i = 0; i < N; i++) {
      const double s = (i + 0.5) * n / N - 0.5 + phase, f = std::floor(s);
      double sum = 0;
      for (int t = 0; t < taps_; t++) {
        const int j = k == Nearest ? int(std::floor(s + 0.5)) : int(f) + first_ + t;
        at_[i * taps_ + t] = std::clamp(j, 0, n - 1);
        sum += w_[i * taps_ + t] = k == Nearest ? 1 : weight(k, s - j);
      }
      for (int t = 0; t < taps_; t++) w_[i * taps_ + t] /= sum;
      for (int a = 0; a < taps_; a++) for (int b = 0; b < taps_; b++) {
        const int p = at_[i * taps_ + a], q = at_[i * taps_ + b];
        if (p >= q) l_[p * taps_ + p - q] += w_[i * taps_ + a] * w_[i * taps_ + b];
      }
    }
    for (int p = 0; p < n; p++) for (int d = std::min(p, taps_ - 1); d >= 0; d--) {  // l_[p, d] is the element (p, p - d)
      const int q = p - d;
      double v = l_[p * taps_ + d] + (d ? 0 : 1e-6);
      for (int e = d + 1; e < taps_ && e <= p; e++) if (e - d < taps_) v -= l_[p * taps_ + e] * l_[q * taps_ + e - d];
      l_[p * taps_ + d] = d ? v / l_[q * taps_] : std::sqrt(std::max(v, 1e-9));
    }
  }
  void expand(const double* s, double* o) const {
    for (int i = 0; i < N; i++) { double v = 0; for (int t = 0; t < taps_; t++) v += s[at_[i * taps_ + t]] * w_[i * taps_ + t]; o[i] = v; }
  }
  // The member of the space closest to `o`. Values cut off at black or white may lie beyond it: they are re-estimated.
  void fit(const double* o, double* out, std::vector<double>& work) const {
    work.resize(size_t(n) + N);
    double *s = work.data(), *goal = s + n;
    std::copy(o, o + N, goal);
    for (int round = 0;; round++) {
      std::fill(s, s + n, 0);
      for (int i = 0; i < N; i++) for (int t = 0; t < taps_; t++) s[at_[i * taps_ + t]] += goal[i] * w_[i * taps_ + t];
      for (int p = 0; p < n; p++) { for (int d = 1; d < taps_ && d <= p; d++) s[p] -= l_[p * taps_ + d] * s[p - d]; s[p] /= l_[p * taps_]; }
      for (int p = n - 1; p >= 0; p--) { for (int d = 1; d < taps_ && p + d < n; d++) s[p] -= l_[(p + d) * taps_ + d] * s[p + d]; s[p] /= l_[p * taps_]; }
      expand(s, out);
      double moved = 0;
      if (kernel >= Cubic && round < 24) for (int i = 0; i < N; i++) if ((o[i] <= 0 && out[i] < 0) || (o[i] >= 255 && out[i] > 255)) { moved = std::max(moved, std::abs(out[i] - goal[i])); goal[i] = out[i]; }
      if (moved < 0.3) break;
    }
    for (int i = 0; i < N; i++) out[i] = std::clamp(out[i], 0.0, 255.0);
  }
};
static Image enlarge(const Image& in, int w, int h, Kernel k) {
  const Basis bx(in.w, w, k), by(in.h, h, k);
  Image o; o.w = w; o.h = h; o.px.resize(size_t(w) * h * 3);
  std::vector<double> mid(size_t(w) * in.h * 3), a(std::max(in.w, in.h)), b(std::max(w, h));
  for (int c = 0; c < 3; c++) {
    for (int y = 0; y < in.h; y++) { for (int x = 0; x < in.w; x++) a[x] = in.at(x, y)[c]; bx.expand(a.data(), b.data()); for (int x = 0; x < w; x++) mid[(size_t(y) * w + x) * 3 + c] = b[x]; }
    for (int x = 0; x < w; x++) { for (int y = 0; y < in.h; y++) a[y] = mid[(size_t(y) * w + x) * 3 + c]; by.expand(a.data(), b.data()); for (int y = 0; y < h; y++) o.at(x, y)[c] = uint8_t(std::clamp(b[y] + 0.5, 0.0, 255.0)); }
  }
  return o;
}

// Composition ------------------------------------------------------------------------------------------------------------
static Area content(const Image& im) {  // without black rows and columns at the edges
  auto dark = [&](bool row, int i) {
    const int n = row ? im.w : im.h; int lit = 0;
    for (int j = 0; j < n; j++) lit += luma(row ? im.at(j, i) : im.at(i, j)) > 10;
    return lit * 200 <= n;
  };
  Area r{0, 0, im.w, im.h};
  while (r.y0 < r.y1 && dark(true, r.y0)) r.y0++;
  while (r.y1 > r.y0 && dark(true, r.y1 - 1)) r.y1--;
  while (r.x0 < r.x1 && dark(false, r.x0)) r.x0++;
  while (r.x1 > r.x0 && dark(false, r.x1 - 1)) r.x1--;
  return r;
}
static Image reduce(const Image& in, int w, int h) {  // exact area average
  auto spans = [](int from, int to) {
    std::vector<std::vector<std::pair<int, double>>> s(to);
    for (int i = 0; i < to; i++) {
      const double a = double(i) * from / to, b = double(i + 1) * from / to;
      for (int j = int(a); j < from && j < b; j++) if (const double k = std::min(b, j + 1.0) - std::max(a, double(j)); k > 1e-9) s[i].push_back({j, k / (b - a)});
    }
    return s;
  };
  const auto sx = spans(in.w, w), sy = spans(in.h, h);
  Image o; o.w = w; o.h = h; o.px.resize(size_t(w) * h * 3);
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) for (int c = 0; c < 3; c++) {
    double v = 0;
    for (auto [j, k] : sy[y]) for (auto [i, l] : sx[x]) v += in.at(i, j)[c] * k * l;
    o.at(x, y)[c] = uint8_t(v + 0.5);
  }
  return o;
}
static Plane blurred(const Image& im, double sigma) {  // removes the stairs of the coarse picture before comparing
  Plane p(size_t(kRef) * kRef), q(p.size());
  const int r = int(std::ceil(sigma * 3));
  std::vector<double> k(r + 1); double sum = 0;
  for (int i = 0; i <= r; i++) sum += (k[i] = std::exp(-i * i / (2 * sigma * sigma))) * (i ? 2 : 1);
  for (int y = 0; y < kRef; y++) for (int x = 0; x < kRef; x++) { double v = 0; for (int i = -r; i <= r; i++) v += luma(im.at(std::clamp(x + i, 0, kRef - 1), y)) * k[std::abs(i)]; q[y * kRef + x] = v / sum; }
  for (int y = 0; y < kRef; y++) for (int x = 0; x < kRef; x++) { double v = 0; for (int i = -r; i <= r; i++) v += q[std::clamp(y + i, 0, kRef - 1) * kRef + x] * k[std::abs(i)]; p[y * kRef + x] = v / sum; }
  return p;
}
struct Match { double ncc, mae, spread; };
static Match match(const Plane& a, const Plane& b, Area r, int dx = 0, int dy = 0) {  // b is read at an offset
  double n = 0, sa = 0, sb = 0, aa = 0, bb = 0, ab = 0, e = 0;
  for (int y = std::max(r.y0, r.y0 - dy); y < std::min(r.y1, r.y1 - dy); y++) for (int x = std::max(r.x0, r.x0 - dx); x < std::min(r.x1, r.x1 - dx); x++) {
    const double u = a[y * kRef + x], v = b[(y + dy) * kRef + x + dx];
    n++; sa += u; sb += v; aa += u * u; bb += v * v; ab += u * v; e += std::abs(u - v);
  }
  if (!n) return {0, 0, 0};
  const double va = std::max(0.0, aa / n - sa * sa / n / n), vb = std::max(0.0, bb / n - sb * sb / n / n);
  return {va * vb > 1e-6 ? (ab / n - sa * sb / n / n) / std::sqrt(va * vb) : 0, e / n, std::sqrt(va)};
}
// Where a point of the reference, counted from the centre, is found in the output: scale and shift per axis, in reference pixels.
struct Warp { double sx = 1, sy = 1, tx = 0, ty = 0; bool ok = false; };
static bool solve(std::array<std::array<double, 7>, 6>& m) {
  for (int i = 0; i < 6; i++) {
    int p = i; for (int j = i; j < 6; j++) if (std::abs(m[j][i]) > std::abs(m[p][i])) p = j;
    if (std::abs(m[p][i]) < 1e-9) return false;
    std::swap(m[i], m[p]);
    for (int j = 0; j < 6; j++) if (j != i) { const double f = m[j][i] / m[i][i]; for (int k = i; k < 7; k++) m[j][k] -= f * m[i][k]; }
  }
  return true;
}
static Warp align(const Image& ref, const Image& small, Area r) {
  Warp w;
  const Plane a0 = blurred(ref, 6), b0 = blurred(small, 6);
  double best = -2;
  for (int dy = -24; dy <= 24; dy += 3) for (int dx = -24; dx <= 24; dx += 3) if (const double s = match(a0, b0, r, dx, dy).ncc; s > best) best = s, w.tx = dx, w.ty = dy;
  const double c = kRef / 2.0;
  for (double sigma : {6.0, 1.5}) {  // Gauss-Newton on scale, shift, gain and brightness
    const Plane a = blurred(ref, sigma), b = blurred(small, sigma);
    double gain = 1, base = 0;
    w.ok = false;
    for (int round = 0; round < 30; round++) {
      std::array<std::array<double, 7>, 6> m{};
      double used = 0;
      for (int y = r.y0; y < r.y1; y++) for (int x = r.x0; x < r.x1; x++) {
        const double px = x + 0.5 - c, py = y + 0.5 - c, u = w.sx * px + w.tx + c - 0.5, v = w.sy * py + w.ty + c - 0.5;
        const int i = int(std::floor(u)), j = int(std::floor(v));
        if (i < 1 || j < 1 || i + 2 >= kRef || j + 2 >= kRef) continue;
        const double f = u - i, g = v - j;
        auto mix = [&](auto at) { return (at(i, j) * (1 - f) + at(i + 1, j) * f) * (1 - g) + (at(i, j + 1) * (1 - f) + at(i + 1, j + 1) * f) * g; };
        // Central slopes: one-sided ones flip at whole pixels, and the search then jumps to and fro around a shift of zero.
        const double value = mix([&](int x, int y) { return b[y * kRef + x]; });
        const double gx = gain / 2 * mix([&](int x, int y) { return b[y * kRef + x + 1] - b[y * kRef + x - 1]; }), gy = gain / 2 * mix([&](int x, int y) { return b[(y + 1) * kRef + x] - b[(y - 1) * kRef + x]; });
        const double e = a[y * kRef + x] - gain * value - base, weight = 1 / std::max(1.0, std::abs(e) / 6);  // moving parts count less
        const double d[7] = {gx * px / c, gx, gy * py / c, gy, value, 1, e};
        for (int k = 0; k < 6; k++) for (int l = 0; l < 7; l++) m[k][l] += weight * d[k] * d[l];
        used++;
      }
      if (used < 4096) return w;
      for (int k = 0; k < 6; k++) m[k][k] *= 1 + 1e-6;
      if (!solve(m)) return w;
      double d[6]; for (int k = 0; k < 6; k++) d[k] = m[k][6] / m[k][k];
      w.sx += d[0] / c; w.tx += d[1]; w.sy += d[2] / c; w.ty += d[3]; gain += d[4]; base += d[5];
      if (std::abs(w.sx - 1) > 0.5 || std::abs(w.sy - 1) > 0.5 || std::hypot(w.tx, w.ty) > 128) return w;
      w.ok = std::abs(d[0]) + std::abs(d[1]) + std::abs(d[2]) + std::abs(d[3]) < 0.01;
      if (w.ok) break;
    }
  }
  return w;
}

// Upscaling --------------------------------------------------------------------------------------------------------------
struct Axis {
  bool x;
  const Image& im; Area r;
  int size() const { return x ? im.w : im.h; }
  int lines() const { return x ? im.h : im.w; }
  int from() const { return x ? r.x0 : r.y0; }
  int to() const { return x ? r.x1 : r.y1; }
  int firstLine() const { return x ? r.y0 : r.x0; }
  int lastLine() const { return x ? r.y1 : r.x1; }
  void line(int l, int c, double* o) const { for (int i = 0; i < size(); i++) o[i] = (x ? im.at(i, l) : im.at(l, i))[c]; }
  // Marks what lies close to a change of at least 24 levels within 13 pixels. Everything else fits any grid.
  int busy(const double* o, uint8_t* on) const {
    int n = 0;
    std::fill(on, on + size(), 0);
    for (int i = std::max(from(), 6); i < std::min(to(), size() - 6); i++) {
      const auto [lo, hi] = std::minmax_element(o + i - 6, o + i + 7);
      n += on[i] = *hi - *lo >= 24;
    }
    return n;
  }
};
template <class F> static void parallel(size_t n, F f) { F* p = &f; dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { (*p)(i); }); }

// Tries every source size, so that an unexpected one is found as well. 0 when none fits the whole picture.
static int discover(const Axis& a) {
  struct Line { int busy; std::vector<double> v; std::vector<uint8_t> on; };
  std::vector<Line> all;
  const int step = std::max(1, (a.lastLine() - a.firstLine()) / 160);
  for (int l = a.firstLine(); l < a.lastLine(); l += step) for (int c = 0; c < 3; c++) {
    Line s{0, std::vector<double>(a.size()), std::vector<uint8_t>(a.size())};
    a.line(l, c, s.v.data()); s.busy = a.busy(s.v.data(), s.on.data());
    if (s.busy) all.push_back(std::move(s));
  }
  std::sort(all.begin(), all.end(), [](const Line& p, const Line& q) { return p.busy > q.busy; });
  if (all.size() > 48) all.resize(48);
  if (all.size() < 8) return 0;
  const int lo = 160, hi = a.size() * 2 / 3;
  int found = 0;
  for (Kernel k : {Linear, Nearest}) {
    std::vector<double> e(hi - lo);
    double* const out = e.data();
    parallel(e.size(), [&](size_t i) {
      const Basis b(lo + int(i), a.size(), k);
      std::vector<double> f(a.size()), work; double sum = 0, n = 0;
      for (const Line& s : all) { b.fit(s.v.data(), f.data(), work); for (int j = 0; j < a.size(); j++) if (s.on[j]) sum += (s.v[j] - f[j]) * (s.v[j] - f[j]), n++; }
      out[i] = std::sqrt(sum / n);
    });
    for (int i = 0; i < int(e.size()); i++) {
      std::vector<double> near;
      for (int d = 4; d <= 12; d++) { if (i >= d) near.push_back(e[i - d]); if (i + d < int(e.size())) near.push_back(e[i + d]); }
      std::nth_element(near.begin(), near.begin() + near.size() / 2, near.end());
      if (e[i] <= kFits && near[near.size() / 2] >= std::max(2.5, 3 * e[i])) { if (!found || lo + i < found) found = lo + i; break; }
    }
  }
  return found;
}

struct Edges { size_t count = 0; double median = 0, sharp = 0; };
static Edges edges(const Axis& a) {  // width of steps of 40 levels or more: height over steepest slope
  std::vector<double> w, o(a.size()), v(a.size());
  for (int l = a.firstLine(); l < a.lastLine(); l += 3) {
    std::fill(o.begin(), o.end(), 0);
    for (int c = 0; c < 3; c++) { a.line(l, c, v.data()); for (int i = 0; i < a.size(); i++) o[i] += v[i] * (c == 0 ? 0.299 : c == 1 ? 0.587 : 0.114); }
    for (int i = a.from() + 1; i < a.to();) {
      const double d = o[i] - o[i - 1];
      if (std::abs(d) < 1) { i++; continue; }
      double sum = 0, top = 0; const int start = i;
      for (; i < a.to() && (o[i] - o[i - 1]) * d > 0 && std::abs(o[i] - o[i - 1]) >= 1; i++) sum += std::abs(o[i] - o[i - 1]), top = std::max(top, std::abs(o[i] - o[i - 1]));
      if (sum >= 40 && i - start <= 40) w.push_back(sum / top);
    }
  }
  Edges e; e.count = w.size();
  if (w.empty()) return e;
  const double half = double(a.size()) / kRef / 2;
  e.sharp = double(std::count_if(w.begin(), w.end(), [&](double x) { return x < half; })) / double(w.size());
  std::nth_element(w.begin(), w.begin() + w.size() / 2, w.end()); e.median = w[w.size() / 2];
  return e;
}

enum Finding { Unclear, Upscaled, Coarse, Mixed, Detailed };
struct Verdict {
  Finding finding = Unclear;
  int grid = 0; Kernel kernel = Linear;
  int across = 0, tiles = 0, locked = 0, fits = 0, control = 0, soft = 0, detail = 0;
  std::vector<int> n; std::vector<double> rest; std::vector<uint8_t> lockedAt;  // per tile, `across` along the axis
};
static Verdict judge(const Axis& a, std::vector<int> grids, const Edges& e) {
  if (const int n = discover(a); n) grids.push_back(n);
  std::sort(grids.begin(), grids.end()); grids.erase(std::unique(grids.begin(), grids.end()), grids.end());
  std::vector<Basis> models;  // grid, kernel, control
  for (int g : grids) for (int k = 0; k < kKernels; k++) for (double p : {0.0, 0.5}) models.emplace_back(g, a.size(), Kernel(k), p);
  Verdict v;
  v.across = (a.size() + kTile - 1) / kTile;
  const int rows = (a.lines() + kTile - 1) / kTile; const size_t tiles = size_t(v.across) * rows;
  v.n.assign(tiles, 0); v.rest.assign(tiles, 0); v.lockedAt.assign(tiles, 0);
  std::vector<double> sum(models.size() * tiles);
  parallel(size_t(rows), [&](size_t row) {
    std::vector<double> o(a.size()), f(a.size()), work; std::vector<uint8_t> on(a.size());
    for (int l = std::max(int(row) * kTile, a.firstLine()); l < std::min(int(row + 1) * kTile, a.lastLine()); l += 3) for (int c = 0; c < 3; c++) {
      a.line(l, c, o.data());
      if (!a.busy(o.data(), on.data())) continue;
      for (int i = 0; i < a.size(); i++) v.n[row * v.across + i / kTile] += on[i];
      for (size_t m = 0; m < models.size(); m++) {
        models[m].fit(o.data(), f.data(), work);
        for (int i = 0; i < a.size(); i++) if (on[i]) sum[m * tiles + row * v.across + i / kTile] += (o[i] - f[i]) * (o[i] - f[i]);
      }
    }
  });
  auto rms = [&](size_t m, size_t t) { return std::sqrt(sum[m * tiles + t] / v.n[t]); };
  auto only = [](double fits, double other) { return fits <= kFits && other >= std::max(2.5, 3 * fits); };
  std::vector<size_t> use;
  for (size_t t = 0; t < tiles; t++) if (v.n[t] >= 64) use.push_back(t);
  v.tiles = int(use.size());
  size_t best = 0; int most = -1;
  for (size_t m = 0; m < models.size(); m += 2) {
    int n = 0; for (size_t t : use) n += only(rms(m, t), rms(m + 1, t));
    if (n > most + v.tiles / 50) most = n, best = m;  // the coarser grid when two do equally well
  }
  v.grid = models[best].n; v.kernel = models[best].kernel;
  for (size_t t : use) {
    double rest = 1e9;
    for (size_t m = 0; m < models.size(); m += 2) if (models[m].n == kRef) rest = std::min(rest, rms(m, t));
    v.rest[t] = rest; v.lockedAt[t] = only(rms(best, t), rms(best + 1, t));
    if (v.lockedAt[t]) v.locked++; else if (rest <= kFits) v.soft++; else if (rest >= kDetail) v.detail++;
    v.fits += rms(best, t) <= kFits;  // also where the contrast is too low to tell the grid from its control
    v.control += only(rms(best + 1, t), rms(best, t));
  }
  if (v.tiles < 12) v.finding = Unclear;
  else if (v.fits >= 0.8 * v.tiles && v.locked >= 0.25 * v.tiles && v.locked >= 4 * v.control) v.finding = Upscaled;
  else if (v.locked + v.soft >= 0.8 * v.tiles) v.finding = Coarse;
  else if (v.locked >= 0.15 * v.tiles && v.locked >= 4 * v.control) v.finding = Mixed;
  else if (v.detail >= 0.25 * v.tiles && e.sharp >= 0.5) v.finding = Detailed;
  return v;
}

// Any linear enlargement of the reference, sharpened or not, gives each output pixel as fixed weights on 6x6 reference pixels that
// depend only on its place between them. The weights are learned from half of the pixels near edges and tried on the other half.
struct Learned { double rest = 0, plain = 0; size_t count = 0; };  // rms levels: left by the learned filter, and by bilinear
static Learned learn(const Image& ref, const Image& smooth, const Image& out, Area r) {
  constexpr int bins = 16, taps = 6, n = taps * taps;
  std::vector<int> cols[bins], rows[bins];
  auto place = [](int i, int size, int& at) { const double s = (i + 0.5) * kRef / size - 0.5; at = int(std::floor(s)); return std::min(bins - 1, int((s - at) * bins)); };
  int at;
  for (int x = r.x0; x < r.x1; x += 2) if (const int b = place(x, kW, at); at >= 2 && at + 3 < kRef) cols[b].push_back(x);
  for (int y = r.y0; y < r.y1; y += 2) if (const int b = place(y, kH, at); at >= 2 && at + 3 < kRef) rows[b].push_back(y);
  std::array<Learned, bins * bins> part;
  parallel(part.size(), [&](size_t bin) {
    struct Sample { std::array<float, n> in; double goal; int real, plain; bool held; };
    std::vector<Sample> all;
    for (int y : rows[bin / bins]) for (int x : cols[bin % bins]) for (int c = 0; c < 3; c++) {
      int i, j; place(x, kW, i); place(y, kH, j);
      Sample s; for (int k = 0; k < n; k++) s.in[k] = ref.at(i - 2 + k % taps, j - 2 + k / taps)[c];
      const auto [lo, hi] = std::minmax_element(s.in.begin(), s.in.end());
      if (*hi - *lo < 24) continue;
      s.real = out.at(x, y)[c]; s.goal = s.real; s.plain = smooth.at(x, y)[c]; s.held = (x / 2 + y / 2) & 1;
      all.push_back(s);
    }
    if (all.size() < 20 * n) return;
    std::array<double, n> w{};
    auto value = [&](const Sample& s) { double v = 0; for (int k = 0; k < n; k++) v += w[k] * s.in[k]; return v; };
    for (int round = 0; round < 6; round++) {
      std::vector<double> m(n * (n + 1));
      for (Sample& s : all) {
        if (s.held) continue;
        if (round) { const double v = value(s); s.goal = (s.real == 0 && v < 0) || (s.real == 255 && v > 255) ? v : s.real; }  // cut off
        for (int k = 0; k < n; k++) { for (int l = k; l < n; l++) m[k * (n + 1) + l] += double(s.in[k]) * s.in[l]; m[k * (n + 1) + n] += s.in[k] * s.goal; }
      }
      for (int k = 0; k < n; k++) { for (int l = 0; l < k; l++) m[k * (n + 1) + l] = m[l * (n + 1) + k]; m[k * (n + 1) + k] += 1; }
      for (int k = 0; k < n; k++) for (int l = k + 1; l < n; l++) { const double f = m[l * (n + 1) + k] / m[k * (n + 1) + k]; for (int q = k; q <= n; q++) m[l * (n + 1) + q] -= f * m[k * (n + 1) + q]; }
      for (int k = n - 1; k >= 0; k--) { double v = m[k * (n + 1) + n]; for (int l = k + 1; l < n; l++) v -= m[k * (n + 1) + l] * w[l]; w[k] = v / m[k * (n + 1) + k]; }
    }
    for (const Sample& s : all) if (s.held) {
      const double d = std::clamp(value(s), 0.0, 255.0) - s.real, e = s.plain - s.real;
      part[bin].rest += d * d; part[bin].plain += e * e; part[bin].count++;
    }
  });
  Learned o; for (const Learned& p : part) o.rest += p.rest, o.plain += p.plain, o.count += p.count;
  if (o.count) o.rest = std::sqrt(o.rest / double(o.count)), o.plain = std::sqrt(o.plain / double(o.count));
  return o;
}

// Three enlargements of one place side by side: reference with nearest, reference with bilinear, output.
static void crop(const Image& near, const Image& smooth, const Image& out, int cx, int cy, const std::string& path) {
  constexpr int w = 320, h = 240, gap = 4, zoom = 2;
  const int x0 = std::clamp(cx - w / 2, 0, kW - w), y0 = std::clamp(cy - h / 2, 0, kH - h);
  Image o; o.w = (w * 3 + gap * 2) * zoom; o.h = h * zoom; o.px.assign(size_t(o.w) * o.h * 3, 255);
  const Image* const from[3] = {&near, &smooth, &out};
  for (int i = 0; i < 3; i++) for (int y = 0; y < h * zoom; y++) for (int x = 0; x < w * zoom; x++) std::copy_n(from[i]->at(x0 + x / zoom, y0 + y / zoom), 3, o.at(i * (w + gap) * zoom + x, y));
  save(o, path);
  std::printf("  %s: output pixels %d,%d to %d,%d\n", path.c_str(), x0, y0, x0 + w, y0 + h);
}

static int run(int argc, char** argv) {
  std::vector<std::string> files; std::string folder; std::vector<int> extra;
  for (int i = 1; i < argc; i++) {
    const std::string s = argv[i];
    if (s == "--crops" && i + 1 < argc) folder = argv[++i];
    else if (s == "--grid" && i + 1 < argc) { extra.push_back(std::atoi(argv[++i])); if (extra.back() < 64 || extra.back() > kH * 2 / 3) throw std::runtime_error("--grid needs 64 to 1266"); }
    else if (s.starts_with("--")) throw std::runtime_error("unknown option " + s);
    else files.push_back(s);
  }
  if (files.size() != 2) { std::fprintf(stderr, "usage: quality REFERENCE OUTPUT [--crops NEW_FOLDER] [--grid N]...\nexit: 0 nothing found wrong, 1 a problem found, 2 cannot run, 3 inconclusive\n"); return 2; }
  if (!folder.empty() && std::filesystem::exists(folder)) throw std::runtime_error(folder + " already exists");
  const Image ref = load(files[0]), out = load(files[1]);
  const bool sized = ref.w == kRef && ref.h == kRef && out.w == kW && out.h == kH;
  std::printf("size         reference %dx%d (expected %dx%d), output %dx%d (expected %dx%d): %s\n", ref.w, ref.h, kRef, kRef, out.w, out.h, kW, kH, sized ? "ok" : "WRONG");
  if (!sized) { std::printf("RESULT       FAIL: wrong dimensions, nothing else compared\n"); return 1; }
  std::printf("             4:3 picture; one reference pixel is %.3f x %.3f output pixels\n", double(kW) / kRef, double(kH) / kRef);
  if (ref.lossy || out.lossy) std::printf("             WARNING: not a lossless format; compression hides upscaling and adds false detail\n");

  // Borders. Only what both pictures show is compared.
  const Area a = content(ref), b = content(out);
  const double fx = double(kW) / kRef, fy = double(kH) / kRef;
  if (a.x1 - a.x0 < 64 || a.y1 - a.y0 < 64 || b.x1 - b.x0 < 64 * fx || b.y1 - b.y0 < 64 * fy) { std::printf("RESULT       INCONCLUSIVE: a picture is black or nearly so\n"); return 3; }
  const double off[4] = {b.x0 / fx - a.x0, b.y0 / fy - a.y0, b.x1 / fx - a.x1, b.y1 / fy - a.y1};
  const bool framed = std::all_of(off, off + 4, [](double d) { return std::abs(d) <= 2; });
  std::printf("borders      black left/top/right/bottom, in reference pixels: reference %d/%d/%d/%d, output %.1f/%.1f/%.1f/%.1f%s\n", a.x0, a.y0, kRef - a.x1, kRef - a.y1,
              b.x0 / fx, b.y0 / fy, kRef - b.x1 / fx, kRef - b.y1 / fy, framed ? "" : "  DIFFERENT");
  const Area r{std::max(a.x0, int(std::ceil(b.x0 / fx))), std::max(a.y0, int(std::ceil(b.y0 / fy))), std::min(a.x1, int(b.x1 / fx)), std::min(a.y1, int(b.y1 / fy))};
  if (r.x1 - r.x0 < 64 || r.y1 - r.y0 < 64) { std::printf("RESULT       FAIL: the pictures have almost no area in common\n"); return 1; }

  const Image small = reduce(out, kRef, kRef);
  const Plane pa = blurred(ref, 1.5), pb = blurred(small, 1.5);
  const Match all = match(pa, pb, r);
  double tint[3]{};
  for (int y = r.y0; y < r.y1; y++) for (int x = r.x0; x < r.x1; x++) for (int c = 0; c < 3; c++) tint[c] += small.at(x, y)[c] - ref.at(x, y)[c];
  for (double& t : tint) t /= double(r.x1 - r.x0) * (r.y1 - r.y0);
  struct Spot { double score; int x, y; };
  std::vector<Spot> bad; int cells = 0;
  for (int y = 0; y < kRef; y += 32) for (int x = 0; x < kRef; x += 32) {
    const Area t{std::max(x, r.x0), std::max(y, r.y0), std::min(x + 32, r.x1), std::min(y + 32, r.y1)};
    if (t.x1 - t.x0 < 16 || t.y1 - t.y0 < 16) continue;
    const Match m = match(pa, pb, t); cells++;
    if (m.mae > 16 || (m.spread >= 6 && m.ncc < 0.7)) bad.push_back({m.mae + 20 * (1 - m.ncc), x + 16, y + 16});
  }
  std::sort(bad.begin(), bad.end(), [](const Spot& p, const Spot& q) { return p.score > q.score; });
  const bool plain = all.spread < 4;
  const Warp w = align(ref, small, r);
  double drift = 0; for (double s : {-1.0, 1.0}) drift = std::max({drift, std::abs(w.tx + s * (w.sx - 1) * 256), std::abs(w.ty + s * (w.sy - 1) * 256)});
  std::printf("composition  correlation %.4f, mean difference %.2f levels, colour offset %+.1f/%+.1f/%+.1f, %zu of %d places disagree\n", all.ncc, all.mae, tint[0], tint[1], tint[2], bad.size(), cells);
  if (w.ok) std::printf("alignment    output shifted by %+.2f, %+.2f reference pixels (%+.1f, %+.1f output pixels), scaled by %.4f, %.4f; at most %.2f off at an edge\n", w.tx, w.ty, w.tx * fx, w.ty * fy, w.sx, w.sy, drift);
  else std::printf("alignment    not found\n");
  const bool same = framed && w.ok && drift <= 1 && all.ncc >= 0.95 && double(bad.size()) <= 0.1 * cells;
  const bool nudged = same && drift > 0.25;

  const Image near = enlarge(ref, kW, kH, Nearest), smooth = enlarge(ref, kW, kH, Linear);
  const Area big{int(std::ceil(r.x0 * fx)), int(std::ceil(r.y0 * fy)), int(r.x1 * fx), int(r.y1 * fy)};
  std::printf("direct       output against the enlarged reference, dB:");
  double closest = 0, second = 0; int which = 0;
  for (int k = 0; k < kKernels; k++) {
    const Image own = k >= Cubic ? enlarge(ref, kW, kH, Kernel(k)) : Image{};
    const Image& e = k == Nearest ? near : k == Linear ? smooth : own;
    double s = 0; for (int y = big.y0; y < big.y1; y++) for (int x = big.x0; x < big.x1; x++) for (int c = 0; c < 3; c++) { const double d = double(e.at(x, y)[c]) - out.at(x, y)[c]; s += d * d; }
    const double db = 10 * std::log10(255 * 255 / std::max(1e-3, s / (3.0 * (big.x1 - big.x0) * (big.y1 - big.y0))));
    std::printf(" %s %.1f", kNames[k], db);
    if (db > closest) second = closest, closest = db, which = k; else second = std::max(second, db);
  }
  const bool copy = closest >= 48 && closest - second >= 6 && !plain;  // smooth pictures are close to every enlargement
  std::printf("%s\n", copy ? "  THE SAME PICTURE ENLARGED" : "");

  const Learned any = learn(ref, smooth, out, big);
  std::printf("any filter   the best linear filter of the reference leaves %.2f levels rms near edges, bilinear %.2f (%zu values)\n", any.rest, any.plain, any.count);

  Verdict v[2]; bool hard[2];
  for (int i = 0; i < 2; i++) {
    const Axis axis{i == 0, out, big}, base{i == 0, smooth, big};
    const Edges e = edges(axis), f = edges(base);
    hard[i] = f.count >= 200 && f.median <= 1.5 * axis.size() / kRef;  // the reference has steps that a finer rendering would sharpen
    std::vector<int> grids = i ? std::vector<int>{256, 448, 512, 1024} : std::vector<int>{512, 640, 1024};
    grids.insert(grids.end(), extra.begin(), extra.end());
    v[i] = judge(axis, grids, e);
    const Verdict& q = v[i];
    std::printf("%s   %d tiles with edges: %d fit only the %d-sample %s grid (%d only the shifted control), %d no finer than %d samples, %d with finer detail\n", i ? "vertical  " : "horizontal",
                q.tiles, q.locked, q.grid, kNames[q.kernel], q.control, q.soft, kRef, q.detail);
    std::printf("             %zu strong edges, median width %.2f px, %.0f%% narrower than half a reference pixel; bilinear enlargement: %.2f px, %.0f%%\n", e.count, e.median, 100 * e.sharp, f.median, 100 * f.sharp);
    switch (q.finding) {
      case Upscaled: std::printf("             UPSCALED from %d samples (%s)\n", q.grid, kNames[q.kernel]); break;
      case Coarse: std::printf("             NO DETAIL finer than %d samples; %s\n", kRef, hard[i] ? "the reference has hard steps that should be sharper here" : "the scene itself may be soft"); break;
      case Mixed: std::printf("             MIXED: part of the picture is enlarged from %d samples (%s)\n", q.grid, kNames[q.kernel]); break;
      case Detailed: std::printf("             FINER DETAIL than the four named filters can make from %d samples\n", kRef); break;
      case Unclear: std::printf("             UNCLEAR: too few edges, edges softer than native ones, or evidence that disagrees\n"); break;
    }
  }

  if (!folder.empty()) {
    if (!std::filesystem::create_directories(folder)) throw std::runtime_error("cannot create " + folder);
    std::printf("crops        left: reference, nearest; middle: reference, bilinear; right: output; enlarged twice\n");
    for (size_t i = 0; i < std::min<size_t>(3, bad.size()); i++) crop(near, smooth, out, int(bad[i].x * fx), int(bad[i].y * fy), folder + "/disagrees-" + std::to_string(i + 1) + ".png");
    for (int i = 0; i < 2; i++) {
      int detail = -1, locked = -1;
      for (int t = 0; t < int(v[i].n.size()); t++) {
        if (v[i].n[t] < 64) continue;
        if (!v[i].lockedAt[t] && v[i].rest[t] >= kDetail && (detail < 0 || v[i].rest[t] > v[i].rest[detail])) detail = t;
        if (v[i].lockedAt[t] && (locked < 0 || v[i].n[t] > v[i].n[locked])) locked = t;
      }
      auto show = [&](int t, const char* what) {
        const int along = t % v[i].across * kTile + kTile / 2, line = t / v[i].across * kTile + kTile / 2;
        crop(near, smooth, out, i ? line : along, i ? along : line, folder + "/" + what + (i ? "-vertical.png" : "-horizontal.png"));
      };
      if (detail >= 0) show(detail, "finest");
      if (locked >= 0 && (v[i].finding == Upscaled || v[i].finding == Mixed)) show(locked, "enlarged");
    }
  }

  // Synthetic scenes with hard steps left at most 1.6 levels when enlarged and at least 8.6 when drawn natively. A soft scene leaves little either way.
  const bool enough = any.count >= 50000, filtered = enough && any.rest <= 2.5 && (hard[0] || hard[1]), doubtful = !enough || any.rest < 5;
  if (filtered) std::printf("note         one linear filter turns the reference into the output although the reference has hard steps: ENLARGED, perhaps sharpened\n");
  else if (doubtful) std::printf("note         the output is too close to a filtered reference, or has too few edges, to call it finer\n");
  bool enlarged = copy || filtered;
  for (int i = 0; i < 2; i++) enlarged |= v[i].finding == Upscaled || v[i].finding == Mixed || (v[i].finding == Coarse && hard[i]);
  const bool fine = v[0].finding == Detailed && v[1].finding == Detailed && !doubtful;
  if (copy) std::printf("note         the output is this reference enlarged (%s)\n", kNames[which]);
  if (nudged) std::printf("note         a shift of more than a quarter of a reference pixel suggests a wrong sampling phase or field offset\n");
  std::printf("limits       Finer detail does not prove native rendering: sharpening, learned upscaling or noise can add it. Agreement does not\n"
              "             prove correct drawing. Captures of different moments disagree without a fault. Thresholds were set on synthetic pictures only.\n");
  if (plain) { std::printf("RESULT       INCONCLUSIVE: the reference is too plain to compare\n"); return enlarged ? 1 : 3; }
  std::printf("RESULT       %s: composition %s; %s\n", !same || enlarged ? "FAIL" : fine && !nudged ? "PASS" : "INCONCLUSIVE", !same ? "differs" : nudged ? "agrees, slightly shifted" : "agrees",
              enlarged ? "enlarged content found" : fine ? "detail beyond the reference in both directions" : "resolution not settled");
  return !same || enlarged ? 1 : fine && !nudged ? 0 : 3;
}
int main(int argc, char** argv) {
  try { return run(argc, argv); } catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 2; }
}
