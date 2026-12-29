// Metal renderer for GS command streams. Compute shaders read and write a buffer laid out exactly like GS local memory, so render
// targets, depth, textures and feedback effects share storage as on the console.
// Primitives are collected into batches. A batch is one dispatch over screen tiles: every pixel walks the primitives of its tile
// in drawing order, so the result is that of drawing them one after another. A batch ends when the target changes or when a
// primitive reads what the batch writes, or the reverse. Uploads go to a mirror on the processor's side and reach the buffer as
// whole pages in drawing order, so the processor waits only to read what the GPU has drawn.
// High resolution (`resolution`) adds samples without touching any of that. Next to local memory lies a second memory with samplesX_ by
// samplesY_ samples for every pixel of it, in the same layout, and every batch that draws to a full-size target is rasterized a second time
// at those sample positions, before the ordinary pass. That is a render pass: the hardware finds the samples a primitive covers, tile
// memory holds the raw colour and depth words, and a fragment shader that reads them back in drawing order does what the console does.
// Coverage, depth, texture coordinates, masks, blending and feedback are worked out per sample. Pages without samples of their own
// (uploads, small effect buffers) are read from local memory instead.
// Not modelled: antialiasing, colour rounding of the fixed-point interpolators, automatic mip addresses, local-to-host transfers.
#pragma once
#import <Metal/Metal.h>

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <functional>
#include <list>
#include <set>
#include <vector>

#include "gif.hpp"

// One declaration for both languages: only 32-bit scalars, so the layouts agree.
#define SHARED(...) __VA_ARGS__ static NSString* const kShared = @#__VA_ARGS__;
SHARED(
struct Prim {
  int x[3]; int y[3]; uint z[3]; float s[3]; float t[3]; float q[3]; int u[3]; int v[3]; uint c[3]; uint f[3];
  uint type; uint tme; uint iip; uint abe; uint fge; uint fst;
  int x0; int x1; int y0; int y1; uint skip;
  uint fbp; uint fbw; uint fpsm; uint fbmsk; uint zbp; uint zpsm; uint zmsk; uint test;
  uint ba; uint bb; uint bc; uint bd; uint fix; uint pabe; uint fba; uint clampColor; uint dither; uint dimx[2];
  uint tbp[7]; uint tbw[7]; uint tpsm; uint tw; uint th; uint tcc; uint tfx; uint mag; uint min; uint lcm; uint mxl; uint l; int k;
  uint wms; uint wmt; uint minu; uint maxu; uint minv; uint maxv; uint ta0; uint ta1; uint aem; uint fog; uint clut;
  int hx0; int hx1; int hy0; int hy1; int lift; uint reread; int tu0; int tu1; int tv0; int tv1; uint inside; float bu; float bv;
};
struct Tile { uint x; uint y; uint first; uint count; };
struct Circuits {
  uint on[2]; uint bp[2]; uint bw[2]; uint psm[2]; uint bx[2]; uint by[2]; uint dx[2]; uint dy[2]; uint cw[2]; uint ch[2];
  uint x; uint y; uint w; uint h; uint constant_; uint alpha; uint background; uint plain; uint lower; uint interlaced;
};
)

static NSString* const kShader = @R"(
#define address gsAddress  // `address` and `half` are taken in this language
#define half narrow
uint block32(uint x, uint y) { return (x & 1) | (y & 1) << 1 | (x & 2) << 1 | (y & 2) << 2 | (x & 4) << 2; }
uint block16(uint x, uint y) { return (y & 1) | (x & 1) << 1 | (y & 2) << 1 | (x & 2) << 2 | (y & 4) << 2; }
uint block16s(uint x, uint y) { return (y & 1) | (x & 1) << 1 | (y & 4) | (y & 2) << 2 | (x & 2) << 3; }
uint address(uint psm, uint bp, uint bw, uint x, uint y) {
  switch (psm) {
    case 2: case 10: case 50: case 58: {
      uint b = ((psm & 8) ? block16s(x >> 4 & 3, y >> 3 & 7) : block16(x >> 4 & 3, y >> 3 & 7)) ^ (psm >= 48 ? 24 : 0);
      uint base = bp + ((y >> 6) * bw + (x >> 6)) * 32 + b;
      return (base * 128 + ((y & 7) >> 1) * 32 + (y & 1) * 4 + (x & 1) * 2 + (x >> 1 & 3) * 8 + (x >> 3 & 1)) & 0x1FFFFF;
    }
    case 19: {
      uint base = bp + ((y >> 6) * (bw >> 1) + (x >> 7)) * 32 + block32(x >> 4 & 7, y >> 4 & 3);
      uint c = y >> 2 & 3, r = y & 3, s = x ^ ((r >> 1 ^ (c & 1)) << 2);
      return (base * 256 + c * 64 + (r & 1) * 8 + (r >> 1) + (x & 1) * 4 + (s >> 1 & 3) * 16 + (x >> 3 & 1) * 2) & 0x3FFFFF;
    }
    case 20: {
      uint base = bp + ((y >> 7) * (bw >> 1) + (x >> 7)) * 32 + block16(x >> 5 & 3, y >> 4 & 7);
      uint c = y >> 2 & 3, r = y & 3, s = x ^ ((r >> 1 ^ (c & 1)) << 2);
      return (base * 512 + c * 128 + (r & 1) * 16 + (r >> 1) + (x & 1) * 8 + (s >> 1 & 3) * 32 + (x >> 3 & 1) * 2 + (x >> 4 & 1) * 4) & (bp >> 14 ? 0xFFFFFF : 0x7FFFFF);  // copies of glyphs lie beyond local memory
    }
  }
  uint b = block32(x >> 3 & 7, y >> 3 & 3) ^ (psm >= 48 ? 24 : 0);
  uint base = bp + ((y >> 5) * bw + (x >> 6)) * 32 + b;
  return (base * 64 + ((y & 7) >> 1) * 16 + (y & 1) * 2 + (x & 1) + (x >> 1 & 3) * 4) & 0xFFFFF;
}
kernel void addresses(constant uint* p [[buffer(0)]], device uint* out [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
  out[g.y * 256 + g.x] = address(p[0], p[1], p[2], g.x, g.y);
}
bool is16(uint psm) { return (psm & 7) == 2; }
uint wide(uint v, uint a) { return (v & 31) << 3 | (v >> 5 & 31) << 11 | (v >> 10 & 31) << 19 | a << 24; }
uint4 split(uint v) { return uint4(v & 255, v >> 8 & 255, v >> 16 & 255, v >> 24); }

struct Mem { device uint* w; device ushort* h; device uchar* b; device const uint* pal; texture2d<uint, access::read> indices; };
// 0 general, 1 untextured, 2 indexed triangles, 3 sprites, 4 and 5 sprites of 32 and 16 bits. High resolution only: 6 and 7 the same
// when all they read was drawn before, 8 and 9 when nothing was; both never wrap around.
constant uint path [[function_constant(1)]];
constant bool countPixels [[function_constant(0)]];
template <class P> uint4 texel(P at, Mem m, uint level, int x, int y) {
  int2 size = max(int2(1), int2(1 << at->tw, 1 << at->th) >> int(level));
  int4 lim = int4(at->minu, at->maxu, at->minv, at->maxv);
  if (at->wms == 0) x &= size.x - 1; else if (at->wms == 1) x = clamp(x, 0, size.x - 1); else if (at->wms == 2) x = clamp(x, lim.x >> level, lim.y >> level); else x = (x & lim.x) | lim.y;
  if (at->wmt == 0) y &= size.y - 1; else if (at->wmt == 1) y = clamp(y, 0, size.y - 1); else if (at->wmt == 2) y = clamp(y, lim.z >> level, lim.w >> level); else y = (y & lim.z) | lim.w;
  uint format = path == 4 ? 0 : path == 5 ? 2 : path == 2 ? (at->tpsm == 19 ? 19 : 20) : at->tpsm;
  uint a = address(format, at->tbp[level], at->tbw[level], uint(x), uint(y));
  device const uint* pal = m.pal + at->clut;
  switch (format) {
    case 0: case 48: return split(m.w[a]);
    case 1: case 49: { uint v = m.w[a] & 0xFFFFFF; return split(v | (at->aem && !v ? 0 : at->ta0) << 24); }
    case 2: case 10: case 50: case 58: { uint v = m.h[a]; return split(wide(v, v >> 15 ? at->ta1 : at->aem && !v ? 0 : at->ta0)); }
    case 19: return split(pal[m.indices.read(uint2(a & 2047, a >> 11)).r]);
    case 20: return split(pal[m.b[a >> 1] >> ((a & 1) * 4) & 15]);
    case 27: return split(pal[m.w[a] >> 24]);
    case 36: return split(pal[m.w[a] >> 24 & 15]);
    default: return split(pal[m.w[a] >> 28]);
  }
}
uint4 texel(device const Prim& p, Mem m, uint level, int x, int y) { return texel(&p, m, level, x, y); }
uint4 sampleAt(device const Prim& p, Mem m, uint level, float2 uv, bool linear) {
  uv /= float(1 << level);
  if (!linear) return texel(p, m, level, int(floor(uv.x)), int(floor(uv.y)));
  int2 f = int2(floor(uv * 16)) - 8, i = f >> 4;
  uint2 k = uint2(f & 15);
  uint4 a = texel(p, m, level, i.x, i.y), b = texel(p, m, level, i.x + 1, i.y), c = texel(p, m, level, i.x, i.y + 1), d = texel(p, m, level, i.x + 1, i.y + 1);
  return (a * (16 - k.x) * (16 - k.y) + b * k.x * (16 - k.y) + c * (16 - k.x) * k.y + d * k.x * k.y) >> 8;
}
long edge(device const Prim& p, int a, int b, int x, int y) {
  return long(p.x[b] - p.x[a]) * (y - p.y[a]) - long(p.y[b] - p.y[a]) * (x - p.x[a]);
}
bool inclusive(device const Prim& p, int a, int b) { int dx = p.x[b] - p.x[a], dy = p.y[b] - p.y[a]; return (dy == 0 && dx > 0) || dy < 0; }

bool pixel(device const Prim& p, Mem m, int px, int py, device uint* w, device ushort* h) {
  if (px < p.x0 || px > p.x1 || py < p.y0 || py > p.y1) return false;
  if (p.skip >= 2 && uint(py & 1) == (p.skip & 1)) return false;

  const uint fpsm = path == 1 || path == 2 ? 0 : p.fpsm, zpsm = path == 1 || path == 2 ? 49 : p.zpsm;
  const uint kind = path == 2 ? 2 : path >= 3 ? 3 : p.type;
  const int X = px * 16, Y = py * 16;
  float3 k = float3(0); uint z; int flat = 2;
  if (kind == 2) {
    long area = edge(p, 0, 1, p.x[2], p.y[2]), e0 = edge(p, 1, 2, X, Y), e1 = edge(p, 2, 0, X, Y), e2 = edge(p, 0, 1, X, Y);
    if (e0 < 0 || e1 < 0 || e2 < 0 || (e0 == 0 && !inclusive(p, 1, 2)) || (e1 == 0 && !inclusive(p, 2, 0)) || (e2 == 0 && !inclusive(p, 0, 1))) return false;
    k = float3(float(e0), float(e1), float(e2)) / float(area);
    z = uint(long(p.z[0]) + (e1 * (long(p.z[1]) - long(p.z[0])) + e2 * (long(p.z[2]) - long(p.z[0]))) / area);
  } else if (kind == 3) {
    flat = 1; z = p.z[1];
  } else if (kind == 1) {
    int dx = p.x[1] - p.x[0], dy = p.y[1] - p.y[0];
    float a = abs(dx) >= abs(dy) ? float(X - p.x[0]) / float(dx) : float(Y - p.y[0]) / float(dy);
    if (!(a >= 0 && a < 1)) return false;
    float o = abs(dx) >= abs(dy) ? (p.y[0] + a * dy) / 16 - py : (p.x[0] + a * dx) / 16 - px;
    if (!(o >= -0.5f && o < 0.5f)) return false;
    k = float3(1 - a, a, 0); flat = 1; z = uint(mix(float(p.z[0]), float(p.z[1]), a));
  } else { k = float3(1, 0, 0); flat = 0; z = p.z[0]; }

  // A failed depth comparison suppresses all writes. Keep the depth write itself
  // after the alpha tests, which can still mask it or discard the fragment.
  const uint za = address(zpsm, p.zbp, p.fbw, uint(px), uint(py)), zt = p.test >> 16 & 1 ? p.test >> 17 & 3 : 1;
  const uint zmax = is16(zpsm) ? 0xFFFF : (zpsm & 15) == 1 ? 0xFFFFFF : 0xFFFFFFFF;
  z = min(z, zmax);
  if (zt == 0) return false;
  if (zt >= 2) { uint d = is16(zpsm) ? uint(h[za]) : w[za] & zmax; if (zt == 2 ? z < d : z <= d) return false; }

  uint4 color = split(p.c[flat]); uint fog = p.f[flat];
  // Differences from the first vertex are zero when all are equal. The weights alone add up to slightly less than one, and an alpha
  // of 128 that comes out as 127 fails the usual test for 128.
  if (kind != 3 && p.iip) {
    const float4 c0 = float4(split(p.c[0]));
    color = uint4(c0 + (float4(split(p.c[1])) - c0) * k.y + (float4(split(p.c[2])) - c0) * k.z + 1.0f / 4096);
  }
  if (kind != 3) { const float f0 = float(p.f[0]); fog = uint(f0 + (float(p.f[1]) - f0) * k.y + (float(p.f[2]) - f0) * k.z + 1.0f / 4096); }
  if (path != 1 && (path == 2 || path >= 4 || p.tme)) {
    float2 uv; float q = 1;
    float2 at = kind == 3 ? float2(float(X - p.x[0]) / float(p.x[1] - p.x[0]), float(Y - p.y[0]) / float(p.y[1] - p.y[0])) : float2(0);
    if (path >= 4 || p.fst) {
      if (kind == 3) uv = float2(p.u[0], p.v[0]) + at * float2(p.u[1] - p.u[0], p.v[1] - p.v[0]);
      else uv = float2(p.u[0], p.v[0]) * k.x + float2(p.u[1], p.v[1]) * k.y + float2(p.u[2], p.v[2]) * k.z;
      uv /= 16;
    } else {
      float2 st;
      if (kind == 3) { st = float2(mix(p.s[0], p.s[1], at.x), mix(p.t[0], p.t[1], at.y)); q = p.q[1]; }
      else { st = float2(p.s[0], p.t[0]) * k.x + float2(p.s[1], p.t[1]) * k.y + float2(p.s[2], p.t[2]) * k.z; q = p.q[0] * k.x + p.q[1] * k.y + p.q[2] * k.z; }
      uv = (q != 0 ? st / q : st) * float2(1 << p.tw, 1 << p.th);
    }
    uv = floor(clamp(uv, -65536.0f, 65536.0f) * 16 + 1.0f / 32) / 16;  // sixteenths of a texel, without falling just short of one
    float lod = float(p.k) / 16 + (p.lcm || p.fst || q == 0 ? 0 : -log2(abs(q)) * float(1 << p.l));
    uint4 t;
    if (path >= 4) t = sampleAt(p, m, 0, uv, p.k <= 0 ? p.mag : (p.min == 1 || p.min >= 4));
    else if (lod <= 0) t = sampleAt(p, m, 0, uv, p.mag);
    else if (p.min < 2 || !p.mxl) t = sampleAt(p, m, 0, uv, p.min == 1 || p.min >= 4);
    else {
      bool lin = p.min >= 4; lod = min(lod, float(p.mxl));
      if (p.min & 1) {
        uint l = uint(floor(lod));
        t = uint4(mix(float4(sampleAt(p, m, l, uv, lin)), float4(sampleAt(p, m, min(l + 1, p.mxl), uv, lin)), fract(lod)));
      } else t = sampleAt(p, m, uint(lod + 0.5f), uv, lin);
    }
    uint4 c = color;
    if (p.tfx == 0) color.rgb = min(t.rgb * c.rgb >> 7, 255); else if (p.tfx == 1) color.rgb = t.rgb; else color.rgb = min((t.rgb * c.rgb >> 7) + c.a, 255);
    if (p.tcc) color.a = p.tfx == 0 ? min(t.a * c.a >> 7, 255u) : p.tfx == 2 ? min(t.a + c.a, 255u) : t.a;
  }
  if (p.fge) color.rgb = (color.rgb * fog + split(p.fog).rgb * (255 - fog)) >> 8;

  bool fbWrite = true, zWrite = !p.zmsk, keepAlpha = false;
  if (p.test & 1) {
    uint f = p.test >> 1 & 7, r = p.test >> 4 & 255, a = color.a; bool ok = true;
    switch (f) { case 0: ok = false; break; case 1: break; case 2: ok = a < r; break; case 3: ok = a <= r; break; case 4: ok = a == r; break; case 5: ok = a >= r; break; case 6: ok = a > r; break; case 7: ok = a != r; break; }
    if (!ok) switch (p.test >> 12 & 3) { case 0: return false; case 1: zWrite = false; break; case 2: fbWrite = false; break; case 3: zWrite = false; keepAlpha = true; break; }
  }
  const bool half = is16(fpsm), opaque = (fpsm & 15) == 1;
  const uint fa = address(fpsm, p.fbp, p.fbw, uint(px), uint(py));
  uint old = half ? uint(h[fa]) : w[fa];
  uint dst = half ? wide(old, old >> 15 ? 128 : 0) : old;
  if ((p.test >> 14 & 1) && !opaque && (dst >> 31) != (p.test >> 15 & 1)) return false;
  if (zWrite && (p.test >> 16 & 1)) { if (is16(zpsm)) h[za] = ushort(z); else w[za] = (w[za] & ~zmax) | z; }
  if (!fbWrite) return false;

  int3 c = int3(color.rgb);
  if (p.abe && !(p.pabe && color.a < 128)) {
    int3 pick[3] = {c, int3(split(dst).rgb), int3(0)};
    int f = p.bc == 0 ? int(color.a) : p.bc == 1 ? (opaque ? 128 : int(dst >> 24)) : int(p.fix);
    c = ((pick[p.ba] - pick[p.bb]) * f >> 7) + pick[p.bd];
  }
  if (p.dither && half) { int d = int(p.dimx[(py >> 1) & 1] >> ((py & 1) * 16 + (px & 3) * 4) & 7); c += d >= 4 ? d - 8 : d; }
  uint3 o = p.clampColor ? uint3(clamp(c, 0, 255)) : uint3(c & 255);
  uint v = o.r | o.g << 8 | o.b << 16 | (color.a | (p.fba ? 128 : 0)) << 24, mask = p.fbmsk | (keepAlpha ? 0xFF000000 : 0);
  if (opaque) mask |= 0xFF000000;
  v = (v & ~mask) | (dst & mask);
  if (half) h[fa] = ushort((v >> 3 & 31) | (v >> 11 & 31) << 5 | (v >> 19 & 31) << 10 | (v >> 31) << 15);
  else w[fa] = v;
  return true;
}
kernel void raster(device const Prim* prims [[buffer(0)]], device uint* w [[buffer(1)]], device ushort* h [[buffer(2)]], device uchar* b [[buffer(3)]],
                   device atomic_uint* drawn [[buffer(4)]], device const uint* pal [[buffer(5)]], device const Tile* tiles [[buffer(6)]], device const uint* list [[buffer(7)]],
                   texture2d<uint, access::read> indices [[texture(0)]], uint tile [[threadgroup_position_in_grid]], uint at [[thread_position_in_threadgroup]], device uint* dst [[buffer(8)]], device ushort* dst16 [[buffer(9)]]) {
  const Tile t = tiles[tile];
  const Mem m{w, h, b, pal, indices};
  uint n = 0;
  for (uint i = 0; i < t.count; i++) n += pixel(prims[list[t.first + i]], m, int(t.x + at % 16), int(t.y + at / 16), dst, dst16);
  if (countPixels && n) atomic_fetch_add_explicit(drawn, n, memory_order_relaxed);
}

// Preserve texture inputs while the same draw writes back to them.
kernel void snapshotPages(device const uint4* v [[buffer(0)]], device uint4* copy [[buffer(1)]], constant uint* pages [[buffer(2)]], uint g [[thread_position_in_grid]]) {
  const uint at = pages[g / 512] * 512 + g % 512;
  copy[at] = v[at];
}
// Puts uploaded pages of 2048 words in their places.
kernel void paste(device uint* w [[buffer(0)]], device const uint* from [[buffer(1)]], constant uint* pages [[buffer(2)]], uint g [[thread_position_in_grid]]) {
  w[pages[g / 2048] * 2048 + g % 2048] = from[g];
}

#ifndef SURFACE_RENDERER
// High resolution. A pixel of local memory has SX * SY samples; sample (i, j) of pixel (x, y) lies at (x + i / SX, y + j / SY), so the
// first one is where the console takes its only one. The samples of a 32-bit word follow each other, those of its halves likewise.
constant int SX [[function_constant(2)]];
constant int SY [[function_constant(3)]];
constant uint N = uint(SX * SY);
struct Fine { device uint* w; device ushort* h; constant uint* pages; };
bool fine(Fine f, uint page) { return f.pages[page >> 5] >> (page & 31) & 1; }
uint halfAt(uint a, uint s) { return ((a >> 1) * N + s) * 2 + (a & 1); }

// Texel of something that was drawn. `at` counts samples. `own` is the sample being drawn, for reads that reorder memory.
uint4 texelFine(constant Prim& p, Mem m, Fine f, uint level, int2 at, uint own) {
  const int2 S = int2(SX, SY), size = max(int2(1), int2(1 << p.tw, 1 << p.th) >> int(level));
  const int2 mode = int2(p.wms, p.wmt);
  const int2 lo = select(int2(0), int2(p.minu, p.minv) >> int(level), mode == 2), hi = select(size - 1, int2(p.maxu, p.maxv) >> int(level), mode == 2);
  int2 t = (at + S * 131072) / S - 131072, i = at - t * S;
  for (uint n = 0; n < 2; n++) {
    if (mode[n] == 0) t[n] &= size[n] - 1;
    else if (mode[n] == 3) t[n] = n ? (t.y & int(p.minv)) | int(p.maxv) : (t.x & int(p.minu)) | int(p.maxu);
    else if (t[n] < lo[n]) { t[n] = lo[n]; i[n] = 0; }
    else if (t[n] > hi[n]) { t[n] = hi[n]; i[n] = S[n] - 1; }
  }
  const uint a = address(p.tpsm, p.tbp[level], p.tbw[level], uint(t.x), uint(t.y)), s = uint(i.y * SX + i.x);
  device const uint* pal = m.pal + p.clut;
  if (p.tpsm == 19) return split(pal[fine(f, a >> 13) ? f.w[(a >> 2) * N + own] >> ((a & 3) * 8) & 255 : uint(m.b[a])]);
  if (p.tpsm == 20) return split(pal[(fine(f, a >> 14) ? f.w[(a >> 3) * N + own] >> ((a & 7) * 4) : uint(m.b[a >> 1]) >> ((a & 1) * 4)) & 15]);
  if (is16(p.tpsm)) { const uint v = fine(f, a >> 12) ? f.h[halfAt(a, s)] : m.h[a]; return split(wide(v, v >> 15 ? p.ta1 : p.aem && !v ? 0 : p.ta0)); }
  const uint v = fine(f, a >> 11) ? f.w[a * N + s] : m.w[a];
  switch (p.tpsm) {
    case 0: case 48: return split(v);
    case 1: case 49: { const uint c = v & 0xFFFFFF; return split(c | (p.aem && !c ? 0 : p.ta0) << 24); }
    case 27: return split(pal[v >> 24]);
    case 36: return split(pal[v >> 24 & 15]);
    default: return split(pal[v >> 28]);
  }
}
// Whether the memory a texture coordinate leads to has samples.
bool drawnAt(constant Prim& p, Fine f, uint level, float2 uv) {
  int2 t = int2(floor(uv)); const int2 size = max(int2(1), int2(1 << p.tw, 1 << p.th) >> int(level));
  t.x = p.wms == 0 ? t.x & (size.x - 1) : p.wms == 1 ? clamp(t.x, 0, size.x - 1) : p.wms == 2 ? clamp(t.x, int(p.minu >> level), int(p.maxu >> level)) : (t.x & int(p.minu)) | int(p.maxu);
  t.y = p.wmt == 0 ? t.y & (size.y - 1) : p.wmt == 1 ? clamp(t.y, 0, size.y - 1) : p.wmt == 2 ? clamp(t.y, int(p.minv >> level), int(p.maxv >> level)) : (t.y & int(p.minv)) | int(p.maxv);
  const uint a = address(p.tpsm, p.tbp[level], p.tbw[level], uint(t.x), uint(t.y));
  return fine(f, p.tpsm == 19 ? a >> 13 : p.tpsm == 20 ? a >> 14 : is16(p.tpsm) ? a >> 12 : a >> 11);
}
// The bits of an address come from either x or y in formats without a palette, so four neighbours need two of each.
uint across(bool low, uint psm, uint x) {
  if (low) return ((x >> 6) * 32 + (((psm & 8) ? (x >> 4 & 1) << 1 | (x >> 5 & 1) << 4 : (x >> 4 & 1) << 1 | (x >> 5 & 1) << 3))) * 128 + (x & 1) * 2 + (x >> 1 & 3) * 8 + (x >> 3 & 1);
  return ((x >> 6) * 32 + ((x >> 3 & 1) | (x >> 4 & 1) << 2 | (x >> 5 & 1) << 4)) * 64 + (x & 1) + (x >> 1 & 3) * 4;
}
uint down(bool low, uint psm, uint bw, uint y) {
  if (low) {
    const uint b = (psm & 8) ? (y >> 3 & 1) | (y >> 5 & 1) << 2 | (y >> 4 & 1) << 3 : (y >> 3 & 1) | (y >> 4 & 1) << 2 | (y >> 5 & 1) << 4;
    return ((y >> 6) * bw * 32 + b) * 128 + ((y & 7) >> 1) * 32 + (y & 1) * 4;
  }
  return ((y >> 5) * bw * 32 + ((y >> 3 & 1) << 1 | (y >> 4 & 1) << 3)) * 64 + ((y & 7) >> 1) * 16 + (y & 1) * 2;
}
ushort4 parts(uint v) { return ushort4(as_type<uchar4>(v)); }
// A sprite whose texels all lie within the texture, and were all drawn at high resolution or all uploaded. See `sampleFine` for the filters.
ushort4 sampleSprite(constant Prim& p, device const Prim& v, Mem m, Fine f, float2 uv, float2 anchor, bool linear) {
  const bool low = path == 7 || path == 9, sampled = path < 8; const int2 S = int2(SX, SY), lo = int2(v.tu0, v.tv0), hi = int2(v.tu1, v.tv1);
  int2 q = int2(0), at;
  if (!sampled) { uv += 1.0f / 512; if (linear) { q = int2(floor(uv * 256)) - 128; at = (q >> 8) * S; } else at = int2(floor(uv)) * S; }
  else if (linear) { q = int2(floor(anchor * 16 + 1.0f / 32)) - 8; at = (q >> 4) * S + int2(floor((uv - anchor) * float2(S) + 1.0f / 64)); }
  else at = int2(floor(uv * float2(S) + 1.0f / 64));
  const int2 t = (at + S * 4096) / S - 4096, i = at - t * S;
  const uint2 k = uint2(q & (sampled ? 15 : 255)), t0 = uint2(clamp(t, lo, hi)), t1 = uint2(clamp(t + 1, lo, hi));
  const uint psm = p.tpsm, own = uint(i.y * SX + i.x), flip = p.tbp[0] * (low ? 128 : 64), z = psm >= 48 ? 24 * (low ? 128 : 64) : 0;
  const uint x0 = across(low, psm, t0.x), y0 = down(low, psm, p.tbw[0], t0.y);
  auto read = [&](uint a) {
    a = (a ^ z) + flip;
    if (low) { const uint n = sampled ? f.h[halfAt(a & 0x1FFFFF, own)] : m.h[a & 0x1FFFFF]; return parts(wide(n, n >> 15 ? p.ta1 : p.aem && !n ? 0 : p.ta0)); }
    const uint n = sampled ? f.w[(a & 0xFFFFF) * N + own] : m.w[a & 0xFFFFF];
    if ((psm & 63) == 0 || psm == 48) return parts(n);
    if ((psm & 15) == 1) { const uint c = n & 0xFFFFFF; return parts(c | (p.aem && !c ? 0 : p.ta0) << 24); }
    return parts(m.pal[p.clut + (psm == 27 ? n >> 24 : psm == 36 ? n >> 24 & 15 : n >> 28)]);
  };
  ushort4 c = read(x0 + y0);
  if (!(k.x | k.y)) return c;
  const uint x1 = across(low, psm, t1.x), y1 = down(low, psm, p.tbw[0], t1.y);
  if (!sampled) return ushort4(mix(mix(float4(c), float4(read(x1 + y0)), k.x / 256.0f), mix(float4(read(x0 + y1)), float4(read(x1 + y1)), k.x / 256.0f), k.y / 256.0f) + 1.0f / 512);
  const ushort2 w = ushort2(k), n = 16 - w;
  c = c * ushort(n.x * n.y);
  if (w.x) c += read(x1 + y0) * ushort(w.x * n.y);
  if (w.y) c += read(x0 + y1) * ushort(n.x * w.y);
  if (w.x && w.y) c += read(x1 + y1) * ushort(w.x * w.y);
  return c >> 8;
}
int wrap(uint mode, int size, uint level, uint lo, uint hi, int x) {
  return mode == 0 ? x & (size - 1) : mode == 1 ? clamp(x, 0, size - 1) : mode == 2 ? clamp(x, int(lo >> level), int(hi >> level)) : (x & int(lo)) | int(hi);
}
// Four neighbours of an uploaded texture with a palette. Here y also flips one bit of what comes from x.
float4 blendIndexed(constant Prim& p, Mem m, uint level, int2 at, float2 k) {
  const bool wide8 = p.tpsm == 19; const uint unit = wide8 ? 256 : 512, bw = p.tbw[level] >> 1;
  const int2 size = max(int2(1), int2(1 << p.tw, 1 << p.th) >> int(level));
  auto column = [&](int i) {
    const uint x = uint(wrap(p.wms, size.x, level, p.minu, p.maxu, i));
    return wide8 ? ((x >> 7) * 32 + ((x >> 4 & 1) | (x >> 5 & 1) << 2 | (x >> 6 & 1) << 4)) * 256 + (x & 1) * 4 + (x >> 1 & 3) * 16 + (x >> 3 & 1) * 2
                 : ((x >> 7) * 32 + ((x >> 5 & 1) << 1 | (x >> 6 & 1) << 3)) * 512 + (x & 1) * 8 + (x >> 1 & 3) * 32 + (x >> 3 & 1) * 2 + (x >> 4 & 1) * 4;
  };
  auto line = [&](int i) {
    const uint y = uint(wrap(p.wmt, size.y, level, p.minv, p.maxv, i)), c = y >> 2 & 3;
    const uint block = wide8 ? (y >> 6) * bw * 32 + ((y >> 4 & 1) << 1 | (y >> 5 & 1) << 3) : (y >> 7) * bw * 32 + ((y >> 4 & 1) | (y >> 5 & 1) << 2 | (y >> 6 & 1) << 4);
    return uint2((p.tbp[level] + block) * unit + c * (unit / 4) + (y & 1) * (unit / 32) + (y >> 1 & 1), ((y >> 1 & 1) ^ (c & 1)) * (unit / 8));
  };
  device const uint* pal = m.pal + p.clut;
  auto read = [&](uint x, uint2 y) {
    const uint a = (x ^ y.y) + y.x;
    const uint i = wide8 ? m.indices.read(uint2(a & 2047, a >> 11 & 2047)).r : uint(m.b[(a & 0x7FFFFF) >> 1]) >> ((a & 1) * 4) & 15;
    return float4(as_type<uchar4>(pal[i]));
  };
  const uint x0 = column(at.x), x1 = column(at.x + 1); const uint2 y0 = line(at.y), y1 = line(at.y + 1);
  return mix(mix(read(x0, y0), read(x1, y0), k.x), mix(read(x0, y1), read(x1, y1), k.x), k.y);
}
// `uv` belongs to the sample, `anchor` to the first sample of its pixel.
uint4 sampleFine(constant Prim& p, device const Prim& v, Mem m, Fine f, uint level, float2 uv, float2 anchor, bool linear, uint own) {
  const float shrink = 1 / float(1 << level);
  uv *= shrink; anchor *= shrink;
  if (path != 2 && p.reread && drawnAt(p, f, level, anchor)) {
    // The filter keeps the width and the weights it has on the console, a whole number of pixels between its taps, so that a copy
    // stays a copy and a blur neither gets narrower nor wider. Only the place it is applied to moves with the sample.
    const float2 S = float2(SX, SY);
    if (!linear && (v.bu > 0 || v.bv > 0 || p.type == 3)) return texelFine(p, m, f, level, int2(floor(uv * S + 1.0f / 64)), own);
    const int2 q = int2(floor(anchor * 16 + 1.0f / 32)) - (linear ? 8 : 0), one = int2(SX, SY), at = (q >> 4) * one + int2(floor((uv - anchor) * S + 1.0f / 64));
    const uint2 k = linear ? uint2(q & 15) : uint2(0);
    uint4 c = texelFine(p, m, f, level, at, own) * (16 - k.x) * (16 - k.y);
    if (k.x) c += texelFine(p, m, f, level, at + int2(one.x, 0), own) * k.x * (16 - k.y);
    if (k.y) c += texelFine(p, m, f, level, at + int2(0, one.y), own) * (16 - k.x) * k.y;
    if (k.x && k.y) c += texelFine(p, m, f, level, at + one, own) * k.x * k.y;
    return c >> 8;
  }
  uv += 1.0f / 512;
  if (path == 2 && linear) {
    const int2 q = int2(floor(uv * 256)) - 128;
    return uint4(blendIndexed(p, m, level, q >> 8, float2(q & 255) / 256) + 1.0f / 512);
  }
  const int2 lo = int2(v.tu0, v.tv0) >> int(level), hi = int2(v.tu1, v.tv1) >> int(level);
  if (!linear) { const int2 i = clamp(int2(floor(uv)), lo, hi); return texel(&p, m, level, i.x, i.y); }
  const int2 q = int2(floor(uv * 256)) - 128, i = clamp(q >> 8, lo, hi), j = clamp((q >> 8) + 1, lo, hi);  // finer steps than the console's 16
  const float2 k = float2(q & 255) / 256;
  const float4 a = float4(texel(&p, m, level, i.x, i.y)), b = float4(texel(&p, m, level, j.x, i.y)), c = float4(texel(&p, m, level, i.x, j.y)), d = float4(texel(&p, m, level, j.x, j.y));
  return uint4(mix(mix(a, b, k.x), mix(c, d, k.x), k.y) + 1.0f / 512);
}

// What a fragment knows of its primitive. The hardware interpolates what needs no more than its precision: colour, fog and texture
// coordinates (in texels, times q). `k1` and `k2` are planes over (i, j), which counts samples from the corner of the box: of a sprite
// the texture coordinates, with the bias of unfiltered ones in the unused places, else the weights of the second and third vertex.
struct Covered {
  float4 at [[position]]; uint prim [[flat]]; int4 box [[flat]];
  float4 color [[center_no_perspective]]; float4 tex [[center_no_perspective]];  // tex.w: fog
  float3 k1 [[flat]]; float3 k2 [[flat]]; float3 zp [[flat]]; uint2 z [[flat]]; uint small [[flat]];  // small: depth fits in 32 bits all along
};
// Window coordinates in samples: the centre of (i, j) lies at (i, j) + 0.5. The size of the viewport keeps them exact.
float4 place(float2 at) { return float4(at.x / 8192 - 1, 1 - at.y / 8192, 0, 1); }
constant uint2 kCorner[6] = {uint2(0, 0), uint2(1, 0), uint2(0, 1), uint2(1, 0), uint2(1, 1), uint2(0, 1)};
vertex Covered cover(device const Prim* prims [[buffer(0)]], uint id [[vertex_id]]) {
  Covered o{}; device const Prim& p = prims[id / 6]; const uint n = id % 6;
  const int2 S = int2(SX, SY), origin = int2(p.hx0, p.hy0);
  o.prim = id / 6; o.box = int4(p.hx0 * S.x, p.hy0 * S.y, (p.hx1 + 1) * S.x - 1, (p.hy1 + 1) * S.y - 1);
  if (p.type != 2) {
    int2 lo = origin * S, hi = int2(p.hx1 + 1, p.hy1 + 1) * S;
    if (p.type == 3) {
      const int2 a = int2(min(p.x[0], p.x[1]), min(p.y[0], p.y[1]) + p.lift), b = int2(max(p.x[0], p.x[1]), max(p.y[0], p.y[1]) + p.lift);
      lo = max(lo, (a * S + 15) >> 4); hi = max(lo, min(hi, (b * S + 15) >> 4));
    }
    o.at = place(float2(select(lo, hi, bool2(kCorner[n]))));
    const uint last = p.type ? 1 : 0;
    o.color = float4(split(p.c[last])); o.tex = float4(0, 0, p.q[1], p.f[last]); o.z = uint2(p.z[last], 0);
    if (p.type == 3 && p.tme) {
      const float2 from = float2(p.x[0], p.y[0]), span = float2(p.x[1] - p.x[0], p.y[1] - p.y[0]), size = float2(1 << p.tw, 1 << p.th);
      float2 a, b;
      if (p.fst) { a = float2(p.u[0], p.v[0]) / 16; b = float2(p.u[1], p.v[1]) / 16; }
      else { const float2 by = p.q[1] != 0 ? size / p.q[1] : size; a = float2(p.s[0], p.t[0]) * by; b = float2(p.s[1], p.t[1]) * by; }
      const float2 slope = (b - a) / span, first = a + (float2(origin * 16) - float2(0, p.lift) - from) * slope;
      o.k1 = float3(first.x, slope.x * 16 / S.x, p.bu); o.k2 = float3(first.y, p.bv, slope.y * 16 / S.y);
    }
    return o;
  }
  const uint c = n < 3 ? n : 2;
  o.at = place(float2(p.x[c] * SX, (p.y[c] + p.lift) * SY) / 16 + 0.5f);
  o.color = float4(split(p.c[p.iip ? c : 2]));
  o.tex = p.fst ? float4(float2(p.u[c], p.v[c]) / 16, 1, p.f[c]) : float4(p.s[c] * float(1 << p.tw), p.t[c] * float(1 << p.th), p.q[c], p.f[c]);
  const int X = origin.x * 16, Y = origin.y * 16 - p.lift;
  const long area = edge(p, 0, 1, p.x[2], p.y[2]), e1 = edge(p, 2, 0, X, Y), e2 = edge(p, 0, 1, X, Y);
  const float2 unit = 16 / float2(S) / float(area);
  o.k1 = float3(float(e1) / float(area), float(p.y[2] - p.y[0]) * unit.x, float(p.x[0] - p.x[2]) * unit.y);
  o.k2 = float3(float(e2) / float(area), float(p.y[0] - p.y[1]) * unit.x, float(p.x[1] - p.x[0]) * unit.y);
  const long d1 = long(p.z[1]) - long(p.z[0]), d2 = long(p.z[2]) - long(p.z[0]), m = e1 * d1 + e2 * d2, whole = m / area, z = long(p.z[0]) + whole;
  o.zp = float3(float(m - whole * area) / float(area), float(d1) * o.k1.y + float(d2) * o.k2.y, float(d1) * o.k1.z + float(d2) * o.k2.z);
  o.z = uint2(uint(z), uint(z >> 32));
  o.small = max3(p.z[0], p.z[1], p.z[2]) < 1u << 28 && abs(z) < 1l << 29 && abs(o.zp.y) * 2560 + abs(o.zp.z) * 2048 < float(1 << 29);
  return o;
}
// Like `pixel` for one sample, with colour and depth kept outside of memory while the primitives of a batch are walked.
struct Texels { uint color; uint depth; };
float4 shades(uint v) { return float4(as_type<uchar4>(v)); }  // whole numbers up to 255: products of two are exact
void sample(constant Prim& p, device const Prim& v, thread const Covered& o, Mem m, Fine f, int2 s, uint fpsm, uint zpsm, thread Texels& now) {
  const uint kind = path == 2 ? 2 : path >= 3 ? 3 : p.type;
  const int2 at = s - o.box.xy;
  uint z = o.z.x;
  if (kind == 2) {
    const int more = int(floor(dot(o.zp, float3(1, float2(at)))));
    z = o.small ? uint(max(int(z) + more, 0)) : uint(clamp(long(ulong(o.z.y) << 32 | z) + long(more), 0l, 0xFFFFFFFFl));
  }
  const uint zt = p.test >> 16 & 1 ? p.test >> 17 & 3 : 1, zmax = is16(zpsm) ? 0xFFFF : (zpsm & 15) == 1 ? 0xFFFFFF : 0xFFFFFFFF;
  if (zt == 0) return;
  if (kind != 1) {
    z = min(z, zmax);
  }
  const int2 S = int2(SX, SY), px = s / S, sub = s - px * S;
  if (p.skip >= 2 && uint(px.y & 1) == (p.skip & 1)) return;

  // Interpolation may end up a trifle below the whole number it should give.
  float4 color = floor(o.color + 1.0f / 512); float fog = floor(o.tex.w + 1.0f / 512); float3 tex = o.tex.xyz;
  if (kind == 1) {
    const float X = float(px.x * 16) + float(sub.x * 16) / float(SX), Y = float(px.y * 16 - p.lift) + float(sub.y * 16) / float(SY);
    const int dx = v.x[1] - v.x[0], dy = v.y[1] - v.y[0];
    const float a = abs(dx) >= abs(dy) ? (X - v.x[0]) / float(dx) : (Y - v.y[0]) / float(dy);
    if (!(a >= 0 && a < 1)) return;
    const float off = abs(dx) >= abs(dy) ? (v.y[0] + a * dy - Y) / 16 : (v.x[0] + a * dx - X) / 16;
    if (!(off >= -0.5f && off < 0.5f)) return;  // one pixel of the console wide
    z = min(uint(mix(float(v.z[0]), float(v.z[1]), a)), zmax);
    if (zt >= 2) { const uint d = now.depth & zmax; if (zt == 2 ? z < d : z <= d) return; }
    if (p.iip) color = floor(mix(shades(v.c[0]), shades(v.c[1]), a) + 1.0f / 4096);
    fog = floor(mix(float(v.f[0]), float(v.f[1]), a) + 1.0f / 4096);
    tex = p.fst ? float3(mix(float2(v.u[0], v.v[0]), float2(v.u[1], v.v[1]), a) / 16, 1)
                : mix(float3(v.s[0], v.t[0], v.q[0]), float3(v.s[1], v.t[1], v.q[1]), a) * float3(1 << p.tw, 1 << p.th, 1);
  } else if (kind == 0) tex = p.fst ? float3(float2(v.u[0], v.v[0]) / 16, 1) : float3(v.s[0], v.t[0], v.q[0]) * float3(1 << p.tw, 1 << p.th, 1);

  if (path != 1 && (path == 2 || path >= 4 || p.tme)) {
    float2 uv, anchor; const float q = p.fst ? 1 : tex.z;
    if (kind == 3) {
      const float2 slope = float2(o.k1.y, o.k2.z);
      uv = float2(o.k1.x, o.k2.x) + float2(at) * slope; anchor = uv - float2(sub) * slope;
      uv -= float2(o.k1.z, o.k2.y);
    } else {
      uv = anchor = q != 0 ? tex.xy / q : tex.xy;
      if (path != 2 && p.reread && kind == 2) {
        const float3 i = float3(1, float2(at - sub)); const float b = dot(o.k1, i), c = dot(o.k2, i), a = 1 - b - c;
        if (p.fst) anchor = (float2(v.u[0], v.v[0]) * a + float2(v.u[1], v.v[1]) * b + float2(v.u[2], v.v[2]) * c) / 16;
        else {
          const float3 w = float3(v.s[0], v.t[0], v.q[0]) * a + float3(v.s[1], v.t[1], v.q[1]) * b + float3(v.s[2], v.t[2], v.q[2]) * c;
          anchor = (w.z != 0 ? w.xy / w.z : w.xy) * float2(1 << p.tw, 1 << p.th);
        }
      }
    }
    uv = clamp(uv, -65536.0f, 65536.0f); anchor = clamp(anchor, -65536.0f, 65536.0f);
    // Samples lie closer together than the console's pixels: the level that fits is finer by the same factor.
    float lod = float(p.k) / 16 + (p.lcm || p.fst || q == 0 ? 0 : -log2(abs(q)) * float(1 << p.l));
    const bool near = lod <= 0;
    if (!near && !p.lcm && !p.fst) lod = max(lod - log2(float(min(SX, SY))), 1.0f / 64);
    const uint own = uint(sub.y * SX + sub.x);
    float4 t;
    if (path >= 6) t = float4(sampleSprite(p, v, m, f, uv, anchor, p.k <= 0 ? p.mag : (p.min == 1 || p.min >= 4)));
    else if (path >= 4) t = float4(sampleFine(p, v, m, f, 0, uv, anchor, p.k <= 0 ? p.mag : (p.min == 1 || p.min >= 4), own));
    else if (near || p.min < 2 || !p.mxl) t = float4(sampleFine(p, v, m, f, 0, uv, anchor, near ? p.mag : p.min == 1 || p.min >= 4, own));
    else {
      const bool lin = p.min >= 4; lod = min(lod, float(p.mxl));
      if (p.min & 1) {
        const uint l = uint(floor(lod));
        t = floor(mix(float4(sampleFine(p, v, m, f, l, uv, anchor, lin, own)), float4(sampleFine(p, v, m, f, min(l + 1, p.mxl), uv, anchor, lin, own)), fract(lod)));
      } else t = float4(sampleFine(p, v, m, f, uint(lod + 0.5f), uv, anchor, lin, own));
    }
    const float4 c = color, by = floor(t * c / 128);
    color.rgb = p.tfx == 0 ? min(by.rgb, 255.0f) : p.tfx == 1 ? t.rgb : min(by.rgb + c.a, 255.0f);
    if (p.tcc) color.a = p.tfx == 0 ? min(by.a, 255.0f) : p.tfx == 2 ? min(t.a + c.a, 255.0f) : t.a;
  }
  if (p.fge) color.rgb = floor((color.rgb * fog + shades(p.fog).rgb * (255 - fog)) / 256);

  bool fbWrite = true, zWrite = !p.zmsk, keepAlpha = false;
  if (p.test & 1) {
    const uint r = p.test >> 4 & 255, a = uint(color.a); bool ok = true;
    switch (p.test >> 1 & 7) { case 0: ok = false; break; case 1: break; case 2: ok = a < r; break; case 3: ok = a <= r; break; case 4: ok = a == r; break; case 5: ok = a >= r; break; case 6: ok = a > r; break; case 7: ok = a != r; break; }
    if (!ok) switch (p.test >> 12 & 3) { case 0: return; case 1: zWrite = false; break; case 2: fbWrite = false; break; case 3: zWrite = false; keepAlpha = true; break; }
  }
  if (zt >= 2) { const uint d = now.depth & zmax; if (zt == 2 ? z < d : z <= d) return; }
  const bool low = is16(fpsm), opaque = (fpsm & 15) == 1;
  const uint old = now.color, dst = low ? wide(old, old >> 15 ? 128 : 0) : old;
  if ((p.test >> 14 & 1) && !opaque && (dst >> 31) != (p.test >> 15 & 1)) return;
  if (zWrite && (p.test >> 16 & 1)) now.depth = (now.depth & ~zmax) | z;
  if (!fbWrite) return;
  float3 c = color.rgb;
  if (p.abe && !(p.pabe && color.a < 128)) {
    const float4 d = shades(dst);
    const float3 a = p.ba == 0 ? c : p.ba == 1 ? d.rgb : float3(0), b = p.bb == 0 ? c : p.bb == 1 ? d.rgb : float3(0), e = p.bd == 0 ? c : p.bd == 1 ? d.rgb : float3(0);
    const float by = p.bc == 0 ? color.a : p.bc == 1 ? (opaque ? 128.0f : d.a) : float(p.fix);
    c = floor((a - b) * by / 128) + e;
  }
  if (p.dither && low) { const int d = int(p.dimx[(px.y >> 1) & 1] >> ((px.y & 1) * 16 + (px.x & 3) * 4) & 7); c += d >= 4 ? d - 8 : d; }
  const uint3 v3 = p.clampColor ? uint3(clamp(c, 0.0f, 255.0f)) : uint3(int3(c) & 255);
  uint out = v3.r | v3.g << 8 | v3.b << 16 | (uint(color.a) | (p.fba ? 128 : 0)) << 24, mask = p.fbmsk | (keepAlpha ? 0xFF000000 : 0);
  if (opaque) mask |= 0xFF000000;
  out = (out & ~mask) | (dst & mask);
  now.color = low ? (out >> 3 & 31) | (out >> 11 & 31) << 5 | (out >> 19 & 31) << 10 | (out >> 31) << 15 : out;
}
struct Words { uint color [[color(0)]]; uint depth [[color(1)]]; };
fragment Words shade(Covered v [[stage_in]], uint color [[color(0)]], uint depth [[color(1)]],
                     device const Prim* prims [[buffer(0)]], constant Prim& p [[buffer(6)]], device uint* w [[buffer(1)]], device ushort* h [[buffer(2)]], device uchar* b [[buffer(3)]],
                     device uint* fw [[buffer(4)]], device const uint* pal [[buffer(5)]], device ushort* fh [[buffer(8)]], constant uint* pages [[buffer(9)]],
                     texture2d<uint, access::read> indices [[texture(0)]]) {
  Texels now{color, depth};
  const int2 s = int2(v.at.xy);
  if (all(s >= v.box.xy) && all(s <= v.box.zw))
    sample(p, prims[v.prim], v, Mem{w, h, b, pal, indices}, Fine{fw, fh, pages}, s, path == 1 || path == 2 ? 0 : p.fpsm, path == 1 || path == 2 ? 49 : p.zpsm, now);
  return {now.color, now.depth};
}
// The samples of the tiles a pass draws to come into tile memory before it and go back after it.
struct Goal { uint fbp; uint fbw; uint fpsm; uint zbp; uint zpsm; uint reads; uint writes; };
struct Spot { float4 at [[position]]; };
vertex Spot tiles(device const uint2* at [[buffer(0)]], uint id [[vertex_id]], uint n [[instance_id]]) {
  return {place(float2((at[n] + kCorner[id] * 16) * uint2(uint(SX), uint(SY))))};
}
fragment Words fetchTile(Spot v [[stage_in]], constant Goal& g [[buffer(0)]], device const uint* fw [[buffer(4)]], device const ushort* fh [[buffer(8)]]) {
  const uint2 s = uint2(v.at.xy), S = uint2(uint(SX), uint(SY)), px = s / S, sub = s - px * S; const uint own = sub.y * S.x + sub.x;
  const uint fa = address(g.fpsm, g.fbp, g.fbw, px.x, px.y);
  Words o{0, 0};
  o.color = is16(g.fpsm) ? uint(fh[halfAt(fa, own)]) : fw[fa * N + own];
  if (!g.reads) return o;
  const uint za = address(g.zpsm, g.zbp, g.fbw, px.x, px.y);
  o.depth = is16(g.zpsm) ? uint(fh[halfAt(za, own)]) : fw[za * N + own];
  return o;
}
fragment void storeTile(Spot v [[stage_in]], uint color [[color(0)]], uint depth [[color(1)]], constant Goal& g [[buffer(0)]], device uint* fw [[buffer(4)]], device ushort* fh [[buffer(8)]]) {
  const uint2 s = uint2(v.at.xy), S = uint2(uint(SX), uint(SY)), px = s / S, sub = s - px * S; const uint own = sub.y * S.x + sub.x;
  const uint fa = address(g.fpsm, g.fbp, g.fbw, px.x, px.y);
  if (g.writes) { const uint za = address(g.zpsm, g.zbp, g.fbw, px.x, px.y); if (is16(g.zpsm)) fh[halfAt(za, own)] = ushort(depth); else fw[za * N + own] = depth; }
  if (is16(g.fpsm)) fh[halfAt(fa, own)] = ushort(color); else fw[fa * N + own] = color;
}
// Gives pages their samples: all those of a pixel start equal to it.
kernel void spread(device const uint* w [[buffer(0)]], device uint* fw [[buffer(1)]], constant uint* pages [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const uint a = pages[g.y / 2048] * 2048 + g.y % 2048;
  fw[a * N + g.x] = w[a];
}
// Clears and copies of whole blocks of 64 words, whose samples follow each other: `fill` writes ink.x and keeps the bits of ink.y.
kernel void fill(device uint4* fw [[buffer(0)]], device const uint2* blocks [[buffer(1)]], constant uint2& ink [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const uint a = blocks[g.y].x * 16 * N + g.x;
  fw[a] = ink.y ? (fw[a] & ink.y) | ink.x : uint4(ink.x);
}
kernel void carry(device uint4* fw [[buffer(0)]], device const uint2* blocks [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
  const uint2 b = blocks[g.y] * 16 * N + g.x;
  fw[b.x] = fw[b.y];
}
// `paste` for pages with samples. Bytes the upload changes are new for every sample; the others may be a picture next to it.
kernel void pasteFine(device uint* w [[buffer(0)]], device const uint* from [[buffer(1)]], constant uint* pages [[buffer(2)]], device uint* fw [[buffer(3)]],
                      uint g [[thread_position_in_grid]]) {
  const uint a = pages[g / 2048] * 2048 + g % 2048, v = from[g], d = v ^ w[a];
  if (!d) return;
  const uint mask = (d & 0xFF ? 0xFF : 0) | (d & 0xFF00 ? 0xFF00 : 0) | (d & 0xFF0000 ? 0xFF0000 : 0) | (d >> 24 ? 0xFF000000 : 0);
  for (uint i = 0; i < N; i++) fw[a * N + i] = (fw[a * N + i] & ~mask) | (v & mask);
  w[a] = v;
}

// The picture of one field, as the two display circuits merge it. Renderer::scanout does the same on the processor.
bool fetch(constant Circuits& c, uint i, device const uint* w, device const ushort* h, uint x, uint y, thread uint& v) {
  if (!c.on[i] || x < c.dx[i] || y < c.dy[i] || x >= c.dx[i] + c.cw[i] || y >= c.dy[i] + c.ch[i]) return false;
  const uint a = address(c.psm[i], c.bp[i], c.bw[i], (x - c.dx[i] + c.bx[i]) & 2047, (y - c.dy[i] + c.by[i]) & 2047);
  if (is16(c.psm[i])) { const uint s = h[a]; v = wide(s, (s >> 15) << 7); } else v = c.psm[i] & 1 ? w[a] & 0xFFFFFF : w[a];
  return true;
}
kernel void display(constant Circuits& c [[buffer(0)]], device const uint* w [[buffer(1)]], device const ushort* h [[buffer(2)]],
                    texture2d<float, access::write> out [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
  uint a = 0, b = 0;
  const bool ha = fetch(c, 0, w, h, g.x + c.x, g.y + c.y, a), hb = fetch(c, 1, w, h, g.x + c.x, g.y + c.y, b);
  if (c.background >> 31 || !hb) b = c.background & 0xFFFFFF;
  uint k = !ha ? 0 : min(255u, c.constant_ ? c.alpha : (a >> 24) * 2);
  if (ha && c.plain) k = 255;
  out.write(float4(float3((split(a).rgb * k + split(b).rgb * (255 - k)) / 255) / 255, 1), g);
}
// The same for samples.
bool fetchFine(constant Circuits& c, uint i, Fine f, device const uint* w, device const ushort* h, uint2 g, uint s, thread uint& v) {
  const uint x = g.x, y = g.y;
  if (!c.on[i] || x < c.dx[i] || y < c.dy[i] || x >= c.dx[i] + c.cw[i] || y >= c.dy[i] + c.ch[i]) return false;
  const uint a = address(c.psm[i], c.bp[i], c.bw[i], (x - c.dx[i] + c.bx[i]) & 2047, (y - c.dy[i] + c.by[i]) & 2047);
  if (is16(c.psm[i])) { const uint n = fine(f, a >> 12) ? f.h[halfAt(a, s)] : h[a]; v = wide(n, (n >> 15) << 7); return true; }
  v = fine(f, a >> 11) ? f.w[a * N + s] : w[a];
  if (c.psm[i] & 1) v &= 0xFFFFFF;
  return true;
}
kernel void displayFine(constant Circuits& c [[buffer(0)]], device const uint* w [[buffer(1)]], device const ushort* h [[buffer(2)]], device uint* fw [[buffer(3)]],
                        device ushort* fh [[buffer(4)]], constant uint* pages [[buffer(5)]], texture2d<float, access::write> out [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
  const Fine f{fw, fh, pages};
  const uint2 S = uint2(SX, SY), at = g / S + uint2(c.x, c.y);
  const uint s = g.y % S.y * S.x + g.x % S.x;
  uint a = 0, b = 0;
  const bool ha = fetchFine(c, 0, f, w, h, at, s, a), hb = fetchFine(c, 1, f, w, h, at, s, b);
  if (c.background >> 31 || !hb) b = c.background & 0xFFFFFF;
  uint k = !ha ? 0 : min(255u, c.constant_ ? c.alpha : (a >> 24) * 2);
  if (ha && c.plain) k = 255;
  out.write(float4(float3((split(a).rgb * k + split(b).rgb * (255 - k)) / 255) / 255, 1), g);
}
// Brings the samples of a field to the size of the screen. The offset puts everything where the ordinary picture has it, whose pixels
// stand for the area around their one sample, and whose lines lie half as far apart as those of a field.
kernel void fit(texture2d<float, access::sample> from [[texture(0)]], texture2d<float, access::write> out [[texture(1)]], uint2 g [[thread_position_in_grid]]) {
  constexpr sampler s(filter::linear, coord::pixel);  // clamps to the edge
  const float2 size = float2(from.get_width(), from.get_height()), ratio = size / float2(out.get_width(), out.get_height()), S = float2(SX, SY);
  const float2 at = (float2(g) + 0.5f) * ratio + 0.5f - S * float2(0.5f, 0.25f);
  if (max(ratio.x, ratio.y) > 1.5f) {  // much smaller: the mean of the area
    const int2 n = clamp(int2(ceil(ratio)), 1, 8);
    float3 sum = 0;
    for (int j = 0; j < n.y; j++) for (int i = 0; i < n.x; i++) sum += from.sample(s, at + (float2(i, j) + 0.5f - float2(n) / 2) * ratio / float2(n)).rgb;
    out.write(float4(sum / float(n.x * n.y), 1), g);
    return;
  }
  // Catmull-Rom over 4 by 4 samples in nine fetches.
  const float2 c = floor(at - 0.5f) + 0.5f, x = at - c;
  const float2 w0 = x * (-0.5f + x * (1 - 0.5f * x)), w1 = 1 + x * x * (-2.5f + 1.5f * x), w2 = x * (0.5f + x * (2 - 1.5f * x)), w3 = x * x * (-0.5f + 0.5f * x);
  const float2 mid = w1 + w2, p[3] = {c - 1, c + w2 / mid, c + 2}, k[3] = {w0, mid, w3};
  float3 sum = 0;
  for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) sum += from.sample(s, float2(p[i].x, p[j].y)).rgb * k[i].x * k[j].y;
  out.write(float4(saturate(sum), 1), g);
}
// Two fields make a full picture, half a line apart. Where nothing moved, the lines of the previous field fill the gaps; elsewhere
// they are interpolated, since they show another moment. f[0] is the newest field.
kernel void weave(constant Circuits& c [[buffer(0)]], array<texture2d<float>, 4> f [[texture(0)]], texture2d<float, access::write> out [[texture(4)]],
                  uint2 g [[thread_position_in_grid]]) {
  const uint r = g.y / 2, end = f[0].get_height() - 1;
  if (!c.interlaced || (g.y & 1) == c.lower) { out.write(f[0].read(uint2(g.x, r)), g); return; }
  const uint2 u = uint2(g.x, c.lower && r ? r - 1 : r), d = uint2(g.x, c.lower ? r : min(r + 1, end)), at = uint2(g.x, r);
  const float3 up = f[0].read(u).rgb, down = f[0].read(d).rgb, before = f[1].read(at).rgb;
  const float3 change = max(max(abs(up - f[2].read(u).rgb), abs(down - f[2].read(d).rgb)), abs(before - f[3].read(at).rgb));
  const float moved = saturate(max(change.r, max(change.g, change.b)) * 16 - 0.5f);
  out.write(float4(mix(before, (up + down) / 2, moved), 1), g);
}
#endif
)";

using ee::u8; using ee::u32; using ee::u64;
static void need(id o, NSError* e, const char* what) {
  if (!o) throw std::runtime_error(std::string(what) + ": " + (e ? e.localizedDescription.UTF8String : "unavailable"));
}

struct Image { u32 w = 0, h = 0; std::vector<uint8_t> px; };

#include <memory>
#include "gs_hires.hpp"

class Renderer {
  struct Vertex { int x, y; uint z; float s, t, q; int u, v; uint c, f; };
  using Pages = std::bitset<512>;  // of 8 KB
  static constexpr u32 kPrims = 16384, kPalettes = 2048, kList = 1u << 19, kSide = 128;  // tiles of 16 pixels cover 2048
  static constexpr u32 kPage = 8192, kUploads = 2048;
  static constexpr u32 kGlyph = 512, kGlyphs = 2048;  // bytes of a copy, copies for each pool
  int samplesX_ = 5, samplesY_ = 8;  // samples per pixel at high resolution: 2560 by 2048 for a field of 512 by 256
  // The buffers behind one command buffer, and the memory pages its work reads and writes.
  struct Pool { id<MTLBuffer> prims, palettes, tiles, list, uploads, fineTiles; id<MTLCommandBuffer> cb; Pages reads, writes; };
  id<MTLDevice> dev_;
  id<MTLCommandQueue> queue_;
  id<MTLLibrary> lib_;
  id<MTLComputePipelineState> raster_, addresses_, display_, weave_, paste_;
  id<MTLBuffer> vram_, drawn_, feedback_;
  id<MTLTexture> feedbackIndices_;
  id<MTLComputePipelineState> snapshot_;
  bool feedbackQueued_ = false;
  id<MTLComputePipelineState> solid_, indexed_, sprites_, rgbaSprites_, rgb16Sprites_;
  enum : u32 { Solid = 1, Indexed = 2, Sprites = 4, RgbaSprites = 8, Rgb16Sprites = 16, AllPaths = Solid | Indexed | Sprites | RgbaSprites | Rgb16Sprites };
  u32 paths_ = AllPaths;
  bool open_ = false;                       // a command buffer is being filled
  id<MTLComputeCommandEncoder> enc_ = nil;  // its compute pass, if one is under way
  // Ordinary passes held back so that high-resolution ones, which come before them anyway, need not alternate with them.
  struct Held { id<MTLComputePipelineState> pass; u32 tile, count; Pages feedback; };
  std::vector<Held> held_;
  Pages heldUsed_, heldWritten_;
  Pool pool_[3];
  u32 at_ = 0, nPrim_ = 0, nPalette_ = 0, nTile_ = 0, nList_ = 0, nUpload_ = 0, nGlyph_ = 0;
  bool glyphs_ = false;  // the batch being collected reads copies of glyphs
  // The batch being collected: its first primitive, target, touched pages and how many list entries it needs.
  u32 first_ = 0, need_ = 0;
  u64 target_[2]{};
  Pages textures_, written_, used_;
  Pages colorWritten_, depthWritten_;  // written_ by kind
  // Pages the mirror holds as they are at this point of the stream, and those of them the buffer has yet to receive.
  std::vector<uint8_t> mirror_ = std::vector<uint8_t>(gs::kVram);
  Pages fresh_, dirty_;
  struct Box { u8 x0, y0, x1, y1; };
  std::vector<Box> boxes_;
  struct Hit { uint16_t primitive, tile; };
  std::vector<Hit> hits_;
  std::vector<u32> slot_ = std::vector<u32>(kSide * kSide), touched_;
  u64 texKey_[5] = {~0ull}, paletteKey_ = ~0ull;
  Pages texPages_, transferPages_;
  gs::Transfer transfer_;
  std::vector<Vertex> q_;
  uint16_t clut_[512]{};
  u32 cbp_[2]{};
  id<MTLTexture> indices_;
  id<MTLTexture> field_[4];
  u32 seen_ = 0;
  // High resolution: the memory of samples, the pages that have some, and when each was last drawn to.
  bool fine_ = false, sharp_ = false;  // `sharp_`: the batch being collected draws to a target with samples
  u32 outW_ = 0, outH_ = 0, nFineTile_ = 0;
  id<MTLBuffer> samples_;
  id<MTLRenderPipelineState> finePass_[10], fetchTile_, storeTile_;
  id<MTLTexture> fineColor_, fineDepth_;  // tile memory only
  id<MTLComputePipelineState> spread_, pasteFine_, displayFine_, fit_, fill_, carry_;
  // A batch of nothing but clears and copies: its steps in drawing order, their blocks (target, source), and the pages replaced entirely.
  struct Step { u32 ink, keep; u64 from; u32 first, count; };  // `from`: the source and its distance, none for a clear
  struct Block { u32 to, from; };
  std::vector<Step> steps_;
  std::vector<Block> blocks_;
  Pages whole_;
  id<MTLTexture> fineField_;
  Pages finePages_;
  u64 fineDrawn_[512]{};
  Pages loaded_[3], arrived_[3];  // uploaded since they were last drawn to, by the bits concerned; the same on the way to `settle`
  u32 inked_ = 0;                 // the bits the batch may change
  std::vector<Box> fineBoxes_;

  struct Surface { u32 page; bool depth; id<MTLTexture> image; Pages pages, older; };
  static constexpr u32 kWide = 8, kRows = 8;  // pages of 64x32
  std::unique_ptr<HiRes> hr_;
  std::list<Surface> surfaces_;
  bool batchHr_ = false;
  Surface *color_ = nullptr, *depth_ = nullptr;
  std::set<Surface*> sources_;

  Surface* find(u32 page, bool depth) { for (Surface& s : surfaces_) if (s.page == page && s.depth == depth) return &s; return nullptr; }
  Surface* surface(u32 page, bool depth) {
    if (Surface* s = find(page, depth)) return s;
    Surface s{page, depth, hr_->surface(), {}, {}};
    for (u32 i = 0; i < kWide * kRows; i++) s.pages.set((page + i) & 511);
    s.older = s.pages;
    surfaces_.push_back(s);
    return &surfaces_.back();
  }
  static std::vector<HiRes::Scissor> rects(const Surface& s, const Pages& pages) {
    std::vector<HiRes::Scissor> o;
    for (int y = 0; y < int(kRows); y++) for (int x = 0; x < int(kWide); x++) {
      if (!pages[(s.page + u32(y) * kWide + u32(x)) & 511]) continue;
      int e = x; while (e + 1 < int(kWide) && pages[(s.page + u32(y) * kWide + u32(e) + 1) & 511]) e++;
      auto above = std::find_if(o.begin(), o.end(), [&](const HiRes::Scissor& r) { return r.x0 == x * 64 && r.x1 == e * 64 + 63 && r.y1 == y * 32 - 1; });
      if (above != o.end()) above->y1 += 32; else o.push_back({x * 64, e * 64 + 63, y * 32, y * 32 + 31});
      x = e;
    }
    return o;
  }
  void changed(const Pages& pages, const Surface* a = nullptr, const Surface* b = nullptr) {
    for (Surface& s : surfaces_) if (&s != a && &s != b) { s.older |= s.pages & pages; }
    if (hr_) hr_->changed(pages);
  }
  bool wants(const Prim& p) const {
    return hr_ && p.type >= 1 && p.type <= 3 && p.fbw == kWide && (p.fpsm == gs::C32 || p.fpsm == gs::C24) && p.zpsm == gs::Z24 && p.fbp != p.zbp && p.y1 < int(kRows) * 32 && p.x1 < int(kWide) * 64;
  }
  // The batch at high resolution, in a render pass of its own.
  void encodeHr() {
    Pool& p = pool_[at_];
    rest();
    HiResMap m{color_->page * 32, kWide, gs::C32, depth_->page * 32, gs::Z24, 0, 0, kWide * 64, kRows * 32};
    for (Surface* s : sources_) if (s->older.any()) {  // sources first, in a pass without primitives of its own
      p.reads |= s->older;
      hr_->fetch(p.cb, vram_, s->image, {s->page * 32, kWide, gs::C32, 0, gs::Z24, 0, 0, 0, 0}, rects(*s, s->older));
      s->older.reset();
    }
    p.reads |= color_->older | depth_->older;
    if (depth_->older.any()) {
      hr_->fetch(p.cb, vram_, depth_->image, {depth_->page * 32, kWide, gs::Z24, 0, gs::Z24, 0, 0, 0, 0}, rects(*depth_, depth_->older));
      depth_->older.reset();
    }
    HiRes::Stale stale{m, rects(*color_, color_->older), rects(*depth_, depth_->older)};
    hr_->target(color_->image, depth_->image);
    if (!hr_->empty()) { hr_->encode(p.cb, vram_, indices_, p.palettes, 0, 0, &stale); color_->older.reset(); depth_->older.reset(); fineBatches++; }
  }
  // Whether all texels the primitive reads lie within a surface, which ends after kRows pages even if the texture goes on.
  static bool holds(const Prim& p) {
    const int n = p.type == 3 ? 2 : 3;
    auto axis = [&](const int* texel, const float* st, u32 log, u32 mode, u32 low, u32 high, float limit) {
      const float size = float(1u << log);
      if (mode != 2 && size <= limit) return true;
      float lo = INFINITY, hi = -INFINITY;
      for (int i = 0; i < n; i++) {
        const float q = p.q[p.type == 3 ? 1 : i];
        if (!p.fst && !(q > 0)) return false;
        const float at = p.fst ? float(texel[i]) / 16 : st[i] / q * size;
        if (!std::isfinite(at)) return false;
        lo = std::min(lo, at); hi = std::max(hi, at);
      }
      if (mode == 2) return std::max(std::min(hi, float(high + 1)), float(low)) <= limit;
      return hi <= limit && (mode == 1 || lo >= 0);
    };
    return axis(p.u, p.s, p.tw, p.wms, p.minu, p.maxu, kWide * 64) && axis(p.v, p.t, p.th, p.wmt, p.minv, p.maxv, kRows * 32);
  }
  void addHr(const Prim& p, u64 sc, bool flat) {
    const HiRes::Scissor clip{int(sc & 0x7FF), int(sc >> 16 & 0x7FF), int(sc >> 32 & 0x7FF), int(sc >> 48 & 0x7FF)};
    Surface* source = p.tme && p.tbw[0] == kWide && !(p.tbp[0] & 31) && !p.mxl ? find(p.tbp[0] / 32, false) : nullptr;
    // Surfaces hold 32-bit words, so 16-bit textures at the same address have to come from GS memory.
    if (source == color_ || !source || !HiRes::supported(p, true) || gs::bits(p.tpsm) == 16 || !holds(p)) source = nullptr;
    if (source) { sources_.insert(source); flat = false; }  // a surface is read at the columns it was drawn in
    if (p.type != 1) { hr_->add(p, clip, source != nullptr, source ? source->image : nil, flat); return; }
    // A line as a band one native pixel wide across its minor direction.
    const bool flatX = std::abs(p.x[1] - p.x[0]) >= std::abs(p.y[1] - p.y[0]);
    for (int half = 0; half < 2; half++) {
      static constexpr int end[2][3] = {{0, 1, 1}, {0, 1, 0}}, side[2][3] = {{-8, -8, 8}, {-8, 8, 8}};
      Prim t = p; t.type = 2;
      auto set = [&](int k, int e, int d) {
        t.x[k] = p.x[e] + (flatX ? 0 : d); t.y[k] = p.y[e] + (flatX ? d : 0); t.z[k] = p.z[e]; t.s[k] = p.s[e]; t.t[k] = p.t[e]; t.q[k] = p.q[e]; t.u[k] = p.u[e]; t.v[k] = p.v[e];
        t.c[k] = p.c[p.iip ? e : 1]; t.f[k] = p.f[e];
      };
      for (int k = 0; k < 3; k++) set(k, end[half][k], side[half][k]);
      if (int64_t(t.x[1] - t.x[0]) * (t.y[2] - t.y[0]) < int64_t(t.y[1] - t.y[0]) * (t.x[2] - t.x[0])) { set(0, end[half][1], side[half][1]); set(1, end[half][0], side[half][0]); }
      hr_->add(t, clip, source != nullptr, source ? source->image : nil, flat);
    }
  }

  uint8_t* mem() { flush(); if (hr_) changed(~Pages()); fresh_.reset(); return static_cast<uint8_t*>(vram_.contents); }  // the caller may write
  id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString* name) {
    NSError* err = nil;
    auto p = [dev_ newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
    need(p, err, "compute pipeline");
    return p;
  }

  void finePipelines() {
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    const bool count = false;
    [values setConstantValue:&count type:MTLDataTypeBool atIndex:0];
    [values setConstantValue:&samplesX_ type:MTLDataTypeInt atIndex:2]; [values setConstantValue:&samplesY_ type:MTLDataTypeInt atIndex:3];
    auto make = [&](NSString* name, u32 kind, u32 threads) {
      [values setConstantValue:&kind type:MTLDataTypeUInt atIndex:1];
      NSError* error = nil;
      id<MTLFunction> fn = [lib_ newFunctionWithName:name constantValues:values error:&error]; need(fn, error, "high resolution function");
      auto pipe = [dev_ newComputePipelineStateWithFunction:fn error:&error]; need(pipe, error, "high resolution pipeline");
      if (pipe.maxTotalThreadsPerThreadgroup < threads) need(nil, nil, "threadgroup for high resolution");
      return pipe;
    };
    auto draw = [&](NSString* vertex, NSString* fragment, u32 kind, bool writes) {
      [values setConstantValue:&kind type:MTLDataTypeUInt atIndex:1];
      NSError* error = nil;
      MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = [lib_ newFunctionWithName:vertex constantValues:values error:&error]; need(d.vertexFunction, error, "high resolution function");
      d.fragmentFunction = [lib_ newFunctionWithName:fragment constantValues:values error:&error]; need(d.fragmentFunction, error, "high resolution function");
      for (u32 i = 0; i < 2; i++) { d.colorAttachments[i].pixelFormat = MTLPixelFormatR32Uint; d.colorAttachments[i].writeMask = writes ? MTLColorWriteMaskAll : MTLColorWriteMaskNone; }
      auto pipe = [dev_ newRenderPipelineStateWithDescriptor:d error:&error]; need(pipe, error, "high resolution pipeline");
      return pipe;
    };
    for (u32 i = 0; i < 10; i++) finePass_[i] = draw(@"cover", @"shade", i, true);
    fetchTile_ = draw(@"tiles", @"fetchTile", 0, true); storeTile_ = draw(@"tiles", @"storeTile", 0, false);
    spread_ = make(@"spread", 0, 320); pasteFine_ = make(@"pasteFine", 0, 256); displayFine_ = make(@"displayFine", 0, 320); fit_ = make(@"fit", 0, 256);
    fill_ = make(@"fill", 0, 256); carry_ = make(@"carry", 0, 256);
  }

  static void addPages(Pages& s, u32 psm, u32 bp, u32 bw, u32 x0, u32 y0, u32 x1, u32 y1) {
    const u32 b = psm == gs::T8 || psm == gs::T4 ? gs::bits(psm) : gs::bits(psm) == 16 ? 16 : 32;
    const u32 xs = b < 16 ? 7 : 6, ys = b == 32 ? 5 : b == 4 ? 7 : 6, w = b < 16 ? bw >> 1 : bw;
    for (u32 y = y0 >> ys; y <= y1 >> ys; y++) for (u32 x = x0 >> xs; x <= x1 >> xs; x++) {
      const u32 i = (bp >> 5) + y * w + x;
      s.set(i & 511); if (bp & 31) s.set((i + 1) & 511);
    }
  }
  // The same for transfers and palette loads, where a page too many can mean a needless wait: exact to the 256-byte block.
  // From an unaligned base the blocks of one page-sized rectangle fall in two pages, and a small rectangle may touch only one.
  static void addBlocks(Pages& s, u32 psm, u32 bp, u32 bw, u32 x0, u32 y0, u32 x1, u32 y1) {
    if (!(bp & 31)) { addPages(s, psm, bp, bw, x0, y0, x1, y1); return; }
    const u32 b = psm == gs::T8 || psm == gs::T4 ? gs::bits(psm) : gs::bits(psm) == 16 ? 16 : 32;
    const u32 xs = b < 16 ? 7 : 6, ys = b == 32 ? 5 : b == 4 ? 7 : 6;     // page size
    const u32 bxs = b == 32 ? 3 : b == 4 ? 5 : 4, bys = b < 16 ? 4 : 3;  // block size
    const u32 unit = b == 32 ? 11 : b == 16 ? 12 : b == 8 ? 13 : 14;     // address units in a page
    for (u32 y = y0 >> ys; y <= y1 >> ys; y++) for (u32 x = x0 >> xs; x <= x1 >> xs; x++) {
      const u32 l = x << xs, t = y << ys, r = l + (1u << xs) - 1, d = t + (1u << ys) - 1;
      if (x0 <= l && x1 >= r && y0 <= t && y1 >= d) { addPages(s, psm, bp, bw, l, t, r, d); continue; }  // all 32 blocks
      for (u32 j = std::max(y0, t) >> bys; j <= std::min(y1, d) >> bys; j++)
        for (u32 i = std::max(x0, l) >> bxs; i <= std::min(x1, r) >> bxs; i++) s.set(gs::address(psm, bp, bw, i << bxs, j << bys) >> unit);
    }
  }
  template <class F> static void each(const Pages& pages, F f) { for (u32 i = 0; i < 512; i++) if (pages[i]) f(i); }
  // The mirror, holding the current state of these pages. Waits only when the GPU still has to draw some of them.
  uint8_t* mirror(const Pages& pages) {
    const Pages missing = pages & ~fresh_;
    if (missing.none()) return mirror_.data();
    if (open_ && (pool_[at_].writes & missing).any()) commit();
    for (Pool& p : pool_) if (p.cb && !(open_ && &p == &pool_[at_]) && (p.writes & missing).any()) wait(p);
    each(missing, [&](u32 i) { std::memcpy(&mirror_[i * kPage], static_cast<uint8_t*>(vram_.contents) + i * kPage, kPage); });
    fresh_ |= missing;
    return mirror_.data();
  }
  // Brings uploads into the buffer: directly where the GPU has no business, otherwise as a step between the drawing before and after.
  void settle() {
    if (dirty_.none()) return;
    if (hr_) {
      if ((used_ & dirty_).any()) endBatch();
      changed(dirty_);
    }
    Pages busy;
    for (Pool& p : pool_) {
      if (p.cb && p.cb.status == MTLCommandBufferStatusCompleted) wait(p);
      busy |= p.reads | p.writes;
    }
    each(dirty_ & ~(fine_ ? busy | finePages_ : busy), [&](u32 i) { std::memcpy(static_cast<uint8_t*>(vram_.contents) + i * kPage, &mirror_[i * kPage], kPage); });
    Pages late = dirty_ & busy;
    if (fine_) {  // samples are out of the processor's reach
      const Pages sampled = dirty_ & finePages_;
      late |= sampled;
      if ((used_ & sampled).any()) endBatch();
      each(sampled, [&](u32 i) { if (fields - fineDrawn_[i] > 8) finePages_.reset(i); });  // an old picture makes room for data
    }
    dirty_.reset();
    if (fine_ && late.any() && open_ && (used_ & late).any()) endBatch();
    for (u32 i = 0; i < 3; i++) { loaded_[i] |= arrived_[i]; arrived_[i].reset(); }
    if (late.none()) return;
    if (open_ && nUpload_ + late.count() > kUploads) commit();
    open();
    if ((used_ & late).any()) endBatch();  // else it may as well come before the batch
    if ((heldUsed_ & late).any()) release();
    compute();
    Pool& p = pool_[at_];
    auto paste = [&](const Pages& pages, bool sampled) {
      u32 list[512], n = 0;
      each(pages, [&](u32 i) { std::memcpy(static_cast<uint8_t*>(p.uploads.contents) + (nUpload_ + n) * kPage, &mirror_[i * kPage], kPage); list[n++] = i; });
      if (!n) return;
      [enc_ setComputePipelineState:sampled ? pasteFine_ : paste_];
      [enc_ setBuffer:vram_ offset:0 atIndex:0]; [enc_ setBuffer:p.uploads offset:nUpload_ * kPage atIndex:1]; [enc_ setBytes:list length:n * 4 atIndex:2];
      if (sampled) [enc_ setBuffer:samples_ offset:0 atIndex:3];
      [enc_ dispatchThreads:MTLSizeMake(n * (kPage / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      nUpload_ += n;
    };
    paste(fine_ ? late & ~finePages_ : late, false);
    if (fine_) paste(late & finePages_, true);
    p.writes |= late; pastes++;
  }
  void wait(Pool& p) {
    if (!p.cb) return;
    waits += p.cb.status != MTLCommandBufferStatusCompleted;
    [p.cb waitUntilCompleted];
    if (p.cb.status != MTLCommandBufferStatusCompleted) need(nil, p.cb.error, "command buffer");
    p.cb = nil; p.reads.reset(); p.writes.reset();
  }
  void open() {
    if (open_) return;
    Pool& p = pool_[at_];
    wait(p);
    p.cb = [queue_ commandBuffer]; open_ = true;
    if (hr_) hr_->begin(at_, static_cast<const u32*>(p.palettes.contents));
    nPrim_ = nPalette_ = nTile_ = nList_ = nUpload_ = nGlyph_ = first_ = nFineTile_ = 0; paletteKey_ = ~0ull;
  }
  void compute() { if (!enc_) enc_ = [pool_[at_].cb computeCommandEncoder]; }  // serial: dispatches take effect in order
  void rest() { [enc_ endEncoding]; enc_ = nil; }
  void commit() {
    if (!open_) return;
    endBatch(); release(); rest();
    if (onCommit) onCommit(pool_[at_].cb);
    [pool_[at_].cb commit];
    open_ = false; at_ = (at_ + 1) % 3;
  }
  // The greatest edge value on a tile occurs at a corner. A negative
  // maximum proves that every sample is outside, even on shared edges.
  static bool outside(const Prim& p, int x, int y, int lift = 0, int last = 240) {
    for (int a = 0; a < 3; a++) {
      const int b = (a + 1) % 3, dx = p.x[b] - p.x[a], dy = p.y[b] - p.y[a];
      const int X = x * 256 + (dy < 0 ? last : 0), Y = y * 256 - lift + (dx > 0 ? last : 0);
      if (int64_t(dx) * (Y - p.y[a]) < int64_t(dy) * (X - p.x[a])) return true;
    }
    return false;
  }
  // Whether two primitives differ in their vertices only.
  static bool sameState(const Prim& a, const Prim& b) {
    auto same = [&](const auto& from, const auto& to, const auto& other) { return !std::memcmp(&from, &other, size_t(reinterpret_cast<const char*>(&to) - reinterpret_cast<const char*>(&from))); };
    return same(a.type, a.x0, b.type) && same(a.skip, a.hx0, b.skip) && a.lift == b.lift && a.reread == b.reread && a.inside == b.inside;
  }
  // Whether the batch only clears whole blocks or copies them sample by sample, in which case steps_ says how. Everything `sample` could
  // do beyond that rules it out, and the texture coordinates must lead every single sample to its counterpart.
  bool plan(const Prim* prims) {
    steps_.clear(); blocks_.clear(); whole_.reset();
    if ((textures_ & written_).any()) return false;
    const int S[2] = {samplesX_, samplesY_};
    Pages frame, depth; u32 replaced[512]{}; bool shared = false;
    for (u32 i = first_; i < nPrim_; i++) {
      if (fineBoxes_[i - first_].x1 < fineBoxes_[i - first_].x0) continue;
      const Prim& q = prims[i];
      const bool z = q.test >> 16 & 1, deep = z && !q.zmsk;
      if (q.type != 3 || q.fpsm != gs::C32 || q.abe || q.fge || q.fba || q.skip >= 2 || ((q.test & 1) && (q.test >> 1 & 7) != 1) || (q.test >> 14 & 1) ||
          (z && (q.test >> 17 & 3) != 1) || (deep && q.zpsm != gs::Z24)) return false;
      const int lo[2] = {q.hx0, q.hy0}, hi[2] = {q.hx1 + 1, q.hy1 + 1}, *at[2] = {q.x, q.y}, *uv[2] = {q.u, q.v}, lift[2] = {0, q.lift};
      const int first[2] = {q.tu0, q.tv0}, last[2] = {q.tu1, q.tv1}; const float bias[2] = {q.bu, q.bv};
      int by[2]{};
      if (q.tme && (!q.inside || !q.reread || !q.fst || q.tfx != 1 || !q.tcc || q.tpsm != gs::C32 || q.fbmsk || (q.k <= 0 ? q.mag : q.min == 1 || q.min >= 4))) return false;
      for (u32 n = 0; n < 2; n++) {
        const int a = at[n][0] + lift[n], b = at[n][1] + lift[n];
        if (((lo[n] | hi[n]) & 7) || std::min(a, b) > lo[n] * 16 || std::max(a, b) < hi[n] * 16) return false;
        if (!q.tme) continue;
        // The place of the first sample and how far the last one strays from it, in samples, as `cover` and `sampleSprite` have them.
        const double slope = double(uv[n][1] - uv[n][0]) / 16 / (b - a), from = double(uv[n][0]) / 16 + (lo[n] * 16 - a) * slope - bias[n];
        by[n] = int(std::lround(from)) - lo[n];
        const double start = (from - lo[n] - by[n]) * S[n] + 1.0 / 64, end = start + ((hi[n] - lo[n]) * S[n] - 1) * (slope * 16 - 1), margin = 1.0 / 128;
        if (std::min(start, end) < margin || std::max(start, end) > 1 - margin || (by[n] & 7) || lo[n] + by[n] < first[n] || hi[n] - 1 + by[n] > last[n]) return false;
      }
      const u32 rows = u32(hi[1] + 31) >> 5;
      if (u32(hi[0]) > q.fbw * 64 || (q.fbp >> 5) + rows * q.fbw > 512 || (deep && (q.zbp >> 5) + rows * q.fbw > 512)) return false;
      if (u32(hi[0] - lo[0]) * u32(hi[1] - lo[1]) / 64 * 2 + blocks_.size() > kSide * kSide) return false;
      auto step = [&](u32 psm, u32 bp, u32 ink, u32 keep, u64 from, Pages& pages) {
        if (steps_.empty() || steps_.back().ink != ink || steps_.back().keep != keep || steps_.back().from != from) steps_.push_back({ink, keep, from, u32(blocks_.size()), 0});
        for (int y = lo[1]; y < hi[1]; y += 8) for (int x = lo[0]; x < hi[0]; x += 8) {
          const u32 to = gs::address(psm, bp, q.fbw, u32(x), u32(y)) >> 6;
          blocks_.push_back({to, from ? gs::address(gs::C32, q.tbp[0], q.tbw[0], u32(x + by[0]), u32(y + by[1])) >> 6 : 0}); steps_.back().count++;
          pages.set(to >> 5);
          if (!keep) replaced[to >> 5] |= 1u << (to & 31);
        }
      };
      const u32 ink = q.c[1], far = std::min(q.z[1], 0xFFFFFFu);
      // Colour and depth of the same whole pages: every word gets both, and when they agree the colour is what remains in either order.
      const bool both = deep && q.fbp == q.zbp && !q.tme && !q.fbmsk && (ink & 0xFFFFFF) == far && !((lo[0] | hi[0]) & 63) && !((lo[1] | hi[1]) & 31);
      shared |= both;
      if (q.fbmsk != ~0u) step(gs::C32, q.fbp, q.tme ? 0 : ink & ~q.fbmsk, q.tme ? 0 : q.fbmsk, q.tme ? 1ull << 63 | q.tbp[0] | u64(q.tbw[0]) << 14 | u64(by[0] & 0xFFFF) << 20 | u64(by[1] & 0xFFFF) << 36 : 0, frame);
      if (deep && !both) step(gs::Z24, q.zbp, far, 0xFF000000, 0, depth);
    }
    if ((frame & depth).any() || (shared && nPrim_ - first_ != 1)) return false;
    for (u32 i = 0; i < 512; i++) whole_[i] = replaced[i] == ~0u;
    return true;
  }
  // The batch at high resolution. Comes before the ordinary pass, which changes what an untouched pixel or a texture looks like.
  void endFineBatch(Pool& p) {
    for (u32 i = 0; i < 3; i++) if (inked_ >> i & 1) loaded_[i] &= ~written_;
    inked_ = 0;
    if (!sharp_) { finePages_ &= ~written_; fineBoxes_.clear(); return; }  // small effect buffers are read as the console has them
    // What the pass needs of local memory itself must be there: textures without samples, and pages about to get some.
    if (((textures_ | written_) & ~finePages_ & heldWritten_).any()) release();
    const Prim* prims = static_cast<const Prim*>(p.prims.contents);
    const bool planned = plan(prims);
    u32 pages[512], n = 0;
    each(written_, [&](u32 i) { if (!finePages_[i] && !(planned && whole_[i])) pages[n++] = i; fineDrawn_[i] = fields; });
    if (n) {
      compute();
      [enc_ setComputePipelineState:spread_];
      [enc_ setBuffer:vram_ offset:0 atIndex:0]; [enc_ setBuffer:samples_ offset:0 atIndex:1]; [enc_ setBytes:pages length:n * 4 atIndex:2];
      [enc_ dispatchThreads:MTLSizeMake(samplesX_ * samplesY_, n * (kPage / 4), 1) threadsPerThreadgroup:MTLSizeMake(samplesX_ * samplesY_, 8, 1)];
    }
    finePages_ |= written_;
    u32* tiles = static_cast<u32*>(p.fineTiles.contents) + nFineTile_ * 2;
    if (planned) {
      fineBoxes_.clear();
      if (blocks_.empty()) return;
      std::memcpy(tiles, blocks_.data(), blocks_.size() * sizeof(Block));
      compute();
      [enc_ setBuffer:samples_ offset:0 atIndex:0];
      for (const Step& s : steps_) {
        const u32 ink[2] = {s.ink, s.keep};
        [enc_ setComputePipelineState:s.from ? carry_ : fill_];
        [enc_ setBuffer:p.fineTiles offset:(nFineTile_ + s.first) * sizeof(Block) atIndex:1]; [enc_ setBytes:ink length:sizeof ink atIndex:2];
        [enc_ dispatchThreads:MTLSizeMake(16 * samplesX_ * samplesY_, s.count, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
      }
      nFineTile_ += u32(blocks_.size()); fineBatches++; directBatches++;
      return;
    }
    struct Goal { u32 fbp, fbw, fpsm, zbp, zpsm, reads, writes; } goal{};
    struct Run { u32 kind, first, count; };
    std::vector<Run> runs;
    touched_.clear();
    int w = 0, h = 0;
    for (u32 i = first_; i < nPrim_; i++) {
      const Box b = fineBoxes_[i - first_]; const Prim& q = prims[i];
      if (b.x1 < b.x0) continue;
      const bool clip = (b.x1 - b.x0 + 1) * (b.y1 - b.y0 + 1) >= 4 && q.type == 2;
      for (u32 y = b.y0; y <= b.y1; y++) for (u32 x = b.x0; x <= b.x1; x++) {
        const u32 t = y * kSide + x;
        if (slot_[t] || (clip && outside(q, int(x), int(y), q.lift, 256))) continue;
        slot_[t] = 1; touched_.push_back(t);
        w = std::max(w, int(x + 1) * 16); h = std::max(h, int(y + 1) * 16);
      }
      const u32 fit = narrow(AllPaths, q) & (q.reread ? ~u32(Indexed) : ~0u);
      const u32 kind = q.inside ? (q.reread ? 6 : 8) + (gs::bits(q.tpsm) == 16) : (fit & Solid) ? 1 : (fit & Indexed) ? 2 : (fit & RgbaSprites) ? 4 : (fit & Rgb16Sprites) ? 5 : (fit & Sprites) ? 3 : 0;
      if (runs.empty() || runs.back().kind != kind || runs.back().first + runs.back().count != i || !sameState(prims[i - 1], q)) runs.push_back({kind, i, 0});
      runs.back().count++;
      goal.fbp = q.fbp; goal.fbw = q.fbw; goal.fpsm = q.fpsm; goal.zbp = q.zbp; goal.zpsm = q.zpsm;
      if (q.test >> 16 & 1) { goal.writes |= !q.zmsk; goal.reads |= !q.zmsk || (q.test >> 17 & 3) >= 2; }
    }
    fineBoxes_.clear();
    for (u32 k = 0; k < touched_.size(); k++) { const u32 t = touched_[k]; tiles[k * 2] = t % kSide * 16; tiles[k * 2 + 1] = t / kSide * 16; slot_[t] = 0; }
    if (touched_.empty()) return;
    w *= samplesX_; h *= samplesY_;
    if (!fineColor_ || int(fineColor_.width) < w || int(fineColor_.height) < h) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:std::max(w, int(fineColor_.width)) height:std::max(h, int(fineColor_.height)) mipmapped:NO];
      d.storageMode = MTLStorageModeMemoryless; d.usage = MTLTextureUsageRenderTarget;
      fineColor_ = [dev_ newTextureWithDescriptor:d]; fineDepth_ = [dev_ newTextureWithDescriptor:d]; need(fineColor_, nil, "tile memory"); need(fineDepth_, nil, "tile memory");
    }
    u32 sampled[16]{};
    each(finePages_, [&](u32 i) { sampled[i >> 5] |= 1u << (i & 31); });
    rest();
    MTLRenderPassDescriptor* d = [MTLRenderPassDescriptor renderPassDescriptor];
    d.colorAttachments[0].texture = fineColor_; d.colorAttachments[1].texture = fineDepth_;
    for (u32 i = 0; i < 2; i++) { d.colorAttachments[i].loadAction = MTLLoadActionDontCare; d.colorAttachments[i].storeAction = MTLStoreActionDontCare; }
    d.renderTargetWidth = NSUInteger(w); d.renderTargetHeight = NSUInteger(h);
    id<MTLRenderCommandEncoder> e = [p.cb renderCommandEncoderWithDescriptor:d];
    [e setViewport:{0, 0, 16384, 16384, 0, 1}];
    [e setScissorRect:{0, 0, NSUInteger(w), NSUInteger(h)}];
    [e setFragmentBuffer:samples_ offset:0 atIndex:4]; [e setFragmentBuffer:samples_ offset:0 atIndex:8];
    auto move = [&](id<MTLRenderPipelineState> pass) {
      [e setRenderPipelineState:pass];
      [e setVertexBuffer:p.fineTiles offset:nFineTile_ * 8 atIndex:0]; [e setFragmentBytes:&goal length:sizeof goal atIndex:0];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:touched_.size()];
    };
    move(fetchTile_);
    [e setVertexBuffer:p.prims offset:0 atIndex:0]; [e setFragmentBuffer:p.prims offset:0 atIndex:0];
    for (NSUInteger i = 1; i <= 3; i++) [e setFragmentBuffer:vram_ offset:0 atIndex:i];
    [e setFragmentBuffer:p.palettes offset:0 atIndex:5]; [e setFragmentBytes:sampled length:sizeof sampled atIndex:9]; [e setFragmentTexture:indices_ atIndex:0];
    for (const Run& run : runs) {
      if (&run == &runs[0] || run.kind != (&run - 1)->kind) [e setRenderPipelineState:finePass_[run.kind]];
      [e setFragmentBytes:&prims[run.first] length:sizeof(Prim) atIndex:6];
      [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:run.first * 6 vertexCount:run.count * 6];
    }
    move(storeTile_);
    [e endEncoding];
    nFineTile_ += u32(touched_.size()); fineBatches++;
  }
  // Encodes the ordinary passes held back.
  void release() {
    if (held_.empty()) return;
    compute();
    Pool& p = pool_[at_];
    [enc_ setBuffer:vram_ offset:0 atIndex:8]; [enc_ setBuffer:vram_ offset:0 atIndex:9];
    [enc_ setBuffer:drawn_ offset:0 atIndex:4]; [enc_ setBuffer:p.palettes offset:0 atIndex:5]; [enc_ setBuffer:p.list offset:0 atIndex:7];
    for (const Held& h : held_) {
      const bool copy = h.feedback.any();
      if (copy) {
        u32 pages[512], n = 0;
        each(h.feedback, [&](u32 i) { pages[n++] = i; });
        [enc_ setComputePipelineState:snapshot_];
        [enc_ setBuffer:vram_ offset:0 atIndex:0]; [enc_ setBuffer:feedback_ offset:0 atIndex:1];
        [enc_ setBytes:pages length:n * 4 atIndex:2];
        [enc_ dispatchThreads:MTLSizeMake(n * 512, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [enc_ setBuffer:p.prims offset:0 atIndex:0];
      for (NSUInteger i = 1; i <= 3; i++) [enc_ setBuffer:copy ? feedback_ : vram_ offset:0 atIndex:i];
      [enc_ setTexture:copy ? feedbackIndices_ : indices_ atIndex:0];
      [enc_ setComputePipelineState:h.pass]; [enc_ setBuffer:p.tiles offset:h.tile * sizeof(Tile) atIndex:6];
      [enc_ dispatchThreadgroups:MTLSizeMake(h.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    held_.clear(); heldUsed_.reset(); heldWritten_.reset();
  }
  // Sorts the primitives of the batch into tiles and dispatches the tiles that have any.
  void endBatch() {
    if (nPrim_ == first_) return;
    Pool& p = pool_[at_];
    if (hr_) {
      if (batchHr_) {
        encodeHr(); changed(written_, color_, depth_);
        // The two targets may share pages; what went to one is news to the other.
        color_->older |= color_->pages & depthWritten_; depth_->older |= depth_->pages & colorWritten_;
      } else changed(written_);
      batchHr_ = false; sources_.clear(); colorWritten_.reset(); depthWritten_.reset();
    }
    if (fine_) endFineBatch(p);
    Tile* tiles = static_cast<Tile*>(p.tiles.contents) + nTile_; u32* list = static_cast<u32*>(p.list.contents);
    const Prim* prims = static_cast<const Prim*>(p.prims.contents);
    touched_.clear(); hits_.clear();
    for (u32 i = first_; i < nPrim_; i++) {
      const Box b = boxes_[i - first_];
      if (b.x1 < b.x0) continue;  // reaches samples only
      const bool clip = (b.x1 - b.x0 + 1) * (b.y1 - b.y0 + 1) >= 16 && prims[i].type == 2;
      for (u32 y = b.y0; y <= b.y1; y++) for (u32 x = b.x0; x <= b.x1; x++) {
        if (clip && outside(prims[i], x, y)) continue;
        const u32 t = y * kSide + x;
        if (!slot_[t]++) touched_.push_back(t);
        hits_.push_back({uint16_t(i), uint16_t(t)});
      }
    }
    for (u32 n = 0; n < touched_.size(); n++) {
      const u32 t = touched_[n], count = slot_[t];
      tiles[n] = {t % kSide * 16, t / kSide * 16, nList_, 0}; nList_ += count; slot_[t] = n;
    }
    for (Hit h : hits_) {
      Tile& o = tiles[slot_[h.tile]];
      list[o.first + o.count++] = h.primitive;
    }
    for (u32 t : touched_) slot_[t] = 0;
    first_ = nPrim_; need_ = 0;
    const Pages feedback = feedbackQueued_ ? textures_ : Pages{}; feedbackQueued_ = false;
    heldUsed_ |= used_; heldWritten_ |= written_;
    boxes_.clear(); textures_.reset(); written_.reset(); used_.reset(); glyphs_ = false;
    // Keep the original draw order. A batch specializes only when every draw qualifies.
    auto pass = (paths_ & Solid) ? solid_ : (paths_ & Indexed) ? indexed_ :
                (paths_ & RgbaSprites) ? rgbaSprites_ : (paths_ & Rgb16Sprites) ? rgb16Sprites_ : (paths_ & Sprites) ? sprites_ : raster_;
    paths_ = AllPaths;

    if (touched_.empty()) return;
    held_.push_back({pass, nTile_, u32(touched_.size()), feedback});
    nTile_ += u32(touched_.size()); batches++;
    if (!fine_) release();
  }

  void loadClut(u64 t) {
    const u32 cld = t >> 61 & 7, cbp = t >> 37 & 0x3FFF, cpsm = t >> 51 & 15, csa = t >> 56 & 31, psm = t >> 20 & 63;
    if (!gs::known(psm) || gs::bits(psm) > 8 || !cld || cld > 5) return;
    if (cpsm != gs::C32 && cpsm != gs::C24 && cpsm != gs::C16 && cpsm != gs::C16S) return;  // draw() reports primitives that would use it
    if ((cld == 4 && cbp_[0] == cbp) || (cld == 5 && cbp_[1] == cbp)) return;
    if (cld == 2 || cld == 4) cbp_[0] = cbp;
    if (cld == 3 || cld == 5) cbp_[1] = cbp;
    const bool line = t >> 55 & 1;
    const u32 n = gs::bits(psm) == 8 ? 256 : 16, lx = u32(r[0x1C] >> 6 & 63) * 16, ly = r[0x1C] >> 12 & 0x3FF, lw = r[0x1C] & 63;
    Pages pages;
    if (line) addBlocks(pages, cpsm, cbp, lw, lx, ly, lx + n - 1, ly);
    else if (n == 16) pages.set(cbp >> 5);  // 8x2 fits entirely in the first 256-byte block
    else addBlocks(pages, cpsm, cbp, 1, 0, 0, 15, 15);
    const uint8_t* m = mirror(pages);
    for (u32 i = 0; i < n; i++) {
      u32 x, y, bw = 1;
      if (line) { x = lx + i; y = ly; bw = lw; }
      else if (n == 256) { u32 j = (i & ~24u) | (i & 8) << 1 | (i & 16) >> 1; x = j & 15; y = j >> 4; }
      else { x = i & 7; y = i >> 3; }
      u32 v = gs::read(m, cpsm, cbp, bw, x, y), at = csa * 16 + i;
      if (cpsm < 2) { clut_[at & 255] = uint16_t(v); clut_[(at & 255) + 256] = uint16_t(v >> 16); } else clut_[at & 511] = uint16_t(v);
    }
    paletteKey_ = ~0ull;
  }

  void draw(const Vertex* v, u32 n, u32 type) {
    const u64 prim = r[0x1A] & 1 ? r[0] : (r[0x1B] & ~7ull) | (r[0] & 7);
    const u32 c = prim >> 9 & 1;
    Prim p{};
    for (u32 i = 0; i < 3; i++) {
      const Vertex& a = v[std::min(i, n - 1)];
      p.x[i] = a.x; p.y[i] = a.y; p.z[i] = a.z; p.s[i] = a.s; p.t[i] = a.t; p.q[i] = a.q; p.u[i] = a.u; p.v[i] = a.v; p.c[i] = a.c; p.f[i] = a.f;
    }
    p.type = type; p.iip = prim >> 3 & 1; p.tme = prim >> 4 & 1; p.fge = prim >> 5 & 1; p.abe = prim >> 6 & 1; p.fst = prim >> 8 & 1;
    const u64 sc = r[0x40 + c], fr = r[0x4C + c], zb = r[0x4E + c], al = r[0x42 + c], of = r[0x18 + c];
    p.skip = r[0x22] & 3;
    p.fbp = u32(fr & 0x1FF) * 32; p.fbw = fr >> 16 & 63; p.fpsm = fr >> 24 & 63; p.fbmsk = u32(fr >> 32);
    p.zbp = u32(zb & 0x1FF) * 32; p.zpsm = (zb >> 24 & 15) | 48; p.zmsk = zb >> 32 & 1; p.test = u32(r[0x47 + c]);
    p.ba = std::min<u32>(al & 3, 2); p.bb = std::min<u32>(al >> 2 & 3, 2); p.bc = std::min<u32>(al >> 4 & 3, 2); p.bd = std::min<u32>(al >> 6 & 3, 2); p.fix = al >> 32 & 255;
    p.pabe = r[0x49] & 1; p.fba = r[0x4A + c] & 1; p.clampColor = r[0x46] & 1; p.dither = r[0x45] & 1; p.dimx[0] = u32(r[0x44]); p.dimx[1] = u32(r[0x44] >> 32);
    const u32 tpsm = r[6 + c] >> 20 & 63;
    if (p.tme && !gs::known(tpsm)) { undefined[{"texture", tpsm}]++; return; }  // no such format: nothing defines what the hardware would show
    const u32 cpsm = r[6 + c] >> 51 & 15;
    if (p.tme && gs::bits(tpsm) <= 8 && cpsm > 2 && cpsm != gs::C16S) { undefined[{"palette", cpsm}]++; return; }
    if (!gs::known(p.fpsm)) { undefined[{"frame", p.fpsm}]++; return; }
    if (gs::bits(p.fpsm) < 16) throw std::runtime_error("unsupported frame buffer format");
    if (p.tme) texture(p, c);

    // Triangles are wound so that their area is positive.
    if (type == 2) {
      long long area = (long long)(p.x[1] - p.x[0]) * (p.y[2] - p.y[0]) - (long long)(p.y[1] - p.y[0]) * (p.x[2] - p.x[0]);
      if (!area) { empty++; return; }
      if (area < 0) {
        auto sw = [](auto* a) { std::swap(a[0], a[1]); };
        sw(p.x); sw(p.y); sw(p.z); sw(p.s); sw(p.t); sw(p.q); sw(p.u); sw(p.v); sw(p.c); sw(p.f);
      }
    }
    int x0 = p.x[0], x1 = x0, y0 = p.y[0], y1 = y0;
    for (u32 i = 1; i < n; i++) { x0 = std::min(x0, p.x[i]); x1 = std::max(x1, p.x[i]); y0 = std::min(y0, p.y[i]); y1 = std::max(y1, p.y[i]); }
    auto up = [](int a) { return (a + 15) >> 4; };
    int gx0 = up(x0), gx1 = up(x1) - 1, gy0 = up(y0), gy1 = up(y1) - 1;  // the right and bottom edges are exclusive
    if (type < 2) { gx0--; gy0--; gx1 += 2; gy1 += 2; }
    if (type == 0) { gx0 = gx1 = (x0 + 8) >> 4; gy0 = gy1 = (y0 + 8) >> 4; }
    p.x0 = std::max(gx0, int(sc & 0x7FF)); p.x1 = std::min(gx1, int(sc >> 16 & 0x7FF)); p.y0 = std::max(gy0, int(sc >> 32 & 0x7FF)); p.y1 = std::min(gy1, int(sc >> 48 & 0x7FF));
    prims[type]++; textured += p.tme; blended += p.abe;
    const bool seen = p.x1 >= p.x0 && p.y1 >= p.y0;
    empty += !seen;
    if (!drawing) return;
    if (fine_ && finer(p, sc, u32(of >> 32), x0, x1, y0, y1)) addFine(p, c, seen);
    else if (seen) add(p, c, {p.x0, p.y0, p.x1, p.y1});
    else if (hr_ && type == 2) {
      p.x0 = std::max(x0 >> 4, int(sc & 0x7FF)); p.x1 = std::min(x1 >> 4, int(sc >> 16 & 0x7FF)); p.y0 = std::max(y0 >> 4, int(sc >> 32 & 0x7FF)); p.y1 = std::min(y1 >> 4, int(sc >> 48 & 0x7FF));
      if (p.x1 < p.x0 || p.y1 < p.y0 || !wants(p)) return;
      add(p, c, {p.x0, p.y0, p.x1, p.y1}, false);
    }
  }
  // What the primitive covers at high resolution. False when it covers nothing or its target is one of the small effect buffers.
  bool finer(Prim& p, u64 sc, u32 of, int x0, int x1, int y0, int y1) const {
    if (p.fbw <= 4) return false;
    // The game moves everything it draws in one field of two up by half a line, to where the lines of that field are. With samples in
    // between that is not needed: without it both fields show the same thing at the same place, and none has to be put together.
    p.lift = (of & 15) == 8 ? 8 : 0;
    y0 += p.lift; y1 += p.lift;
    p.hx0 = x0 >> 4; p.hx1 = ((x1 + 15) >> 4) - 1; p.hy0 = y0 >> 4; p.hy1 = ((y1 + 15) >> 4) - 1;
    if (p.type == 1) { p.hx0--; p.hy0--; p.hx1 += 2; p.hy1 += 2; }
    if (p.type == 0) { p.hx0 = p.hx1 = (x0 + 8) >> 4; p.hy0 = p.hy1 = (y0 + 8) >> 4; }
    p.hx0 = std::max(p.hx0, int(sc & 0x7FF)); p.hx1 = std::min(p.hx1, int(sc >> 16 & 0x7FF)); p.hy0 = std::max(p.hy0, int(sc >> 32 & 0x7FF)); p.hy1 = std::min(p.hy1, int(sc >> 48 & 0x7FF));
    if (p.hx1 < p.hx0 || p.hy1 < p.hy0) return false;
    p.tu0 = p.tv0 = -(1 << 20); p.tu1 = p.tv1 = 1 << 20;
    if (p.tme && p.type == 3) {
      // Samples beyond the last pixel of a sprite would reach into whatever lies next to its picture. They stay within the texels
      // the pixels use, and without filtering a texel covers whole pixels from the first one on.
      const bool linear = p.k <= 0 ? p.mag : p.min == 1 || p.min >= 4;
      auto axis = [&](int a, int b, float from, float to, int& lo, int& hi, float& bias) {
        const float step = (to - from) / float(b - a);
        const int first = (std::min(a, b) + 15) >> 4, last = ((std::max(a, b) + 15) >> 4) - 1;
        if (a == b || last < first) return;
        float l = from + float(first * 16 - a) * step, h = from + float(last * 16 - a) * step;
        if (!std::isfinite(l) || !std::isfinite(h) || std::abs(l) > 60000 || std::abs(h) > 60000) return;
        if (!linear) bias = l - std::floor(l + 1.0f / 512);
        if (l > h) std::swap(l, h);
        const float half = linear ? 0.5f : 0;
        lo = int(std::floor(l - half + 1.0f / 512)); hi = linear ? int(std::ceil(h - half - 1.0f / 512)) : int(std::floor(h + 1.0f / 512));
      };
      const float q = p.q[1] != 0 ? p.q[1] : 1, tw = float(1 << p.tw) / q, th = float(1 << p.th) / q;
      if (p.fst) { axis(p.x[0], p.x[1], float(p.u[0]) / 16, float(p.u[1]) / 16, p.tu0, p.tu1, p.bu); axis(p.y[0] + p.lift, p.y[1] + p.lift, float(p.v[0]) / 16, float(p.v[1]) / 16, p.tv0, p.tv1, p.bv); }
      else { axis(p.x[0], p.x[1], p.s[0] * tw, p.s[1] * tw, p.tu0, p.tu1, p.bu); axis(p.y[0] + p.lift, p.y[1] + p.lift, p.t[0] * th, p.t[1] * th, p.tv0, p.tv1, p.bv); }
    }
    return true;
  }
  static u32 narrow(u32 paths, const Prim& p) {  // the specialized passes that can still draw a batch when `p` joins it
    const bool standard = p.fpsm == gs::C32 && p.zpsm == gs::Z24;
    if (!standard || p.tme) paths &= ~Solid;
    if (!standard || !p.tme || p.type != 2 || (p.tpsm != gs::T8 && p.tpsm != gs::T4)) paths &= ~Indexed;
    if (p.type != 3) paths &= ~Sprites;
    if (p.type != 3 || !p.tme || !p.fst || p.mxl) paths &= ~(RgbaSprites | Rgb16Sprites);
    else {
      if (p.tpsm != gs::C32) paths &= ~RgbaSprites;
      if (p.tpsm != gs::C16) paths &= ~Rgb16Sprites;
    }
    return paths;
  }
  // Bits of a 32-bit word a format uses, in the order of loaded_: colour, lower and upper half of alpha.
  static u32 planes(u32 psm) { return psm == gs::T8H ? 6 : psm == gs::T4HL ? 2 : psm == gs::T4HH ? 4 : psm == gs::C24 || psm == gs::Z24 ? 1 : 7; }
  // Pages that hold what was uploaded for such a texture, even if they have samples from earlier drawing or next to it.
  Pages uploaded(u32 psm) const {
    Pages all = Pages().set(); const u32 of = planes(psm);
    for (u32 i = 0; i < 3; i++) if (of >> i & 1) all &= loaded_[i];
    return all;
  }
  // Whether a sprite reads only samples, or none, without wrapping around. Clamping then only narrows the range of its texels.
  bool inside(Prim& p) const {
    if (p.type != 3 || p.tpsm == gs::T8 || p.tpsm == gs::T4 || (p.min >= 2 && p.mxl)) return false;
    if (!p.fst && !p.lcm && bool(p.mag) != (p.min == 1 || p.min >= 4)) return false;  // the level decides on the filter
    int range[4] = {p.tu0, p.tu1, p.tv0, p.tv1};
    auto axis = [](u32 mode, int size, u32 from, u32 to, int* at) {
      if (mode == 1 || mode == 2) {
        const int lo = mode == 2 ? int(from) : 0, hi = mode == 2 ? int(to) : size - 1;
        if (lo > hi) return false;
        at[0] = std::clamp(at[0], lo, hi); at[1] = std::clamp(at[1], lo, hi);
        return true;
      }
      return !mode && at[0] >= 0 && at[1] < size;
    };
    if (!axis(p.wms, 1 << p.tw, p.minu, p.maxu, range) || !axis(p.wmt, 1 << p.th, p.minv, p.maxv, range + 2)) return false;
    Pages at; addPages(at, p.tpsm, p.tbp[0], p.tbw[0], u32(range[0]), u32(range[2]), u32(range[1]), u32(range[3]));
    if (p.reread && (at & (finePages_ & ~uploaded(p.tpsm))).none()) p.reread = 0;
    if (p.reread && (at & ~finePages_).any()) return false;
    p.tu0 = range[0]; p.tu1 = range[1]; p.tv0 = range[2]; p.tv1 = range[3];
    return true;
  }
  struct Area { int x0, y0, x1, y1; };
  void addFine(Prim& p, u32 c, bool seen) {
    Area a{p.hx0, p.hy0, p.hx1, p.hy1};
    if (seen) a = {std::min(a.x0, p.x0), std::min(a.y0, p.y0), std::max(a.x1, p.x1), std::max(a.y1, p.y1)};
    add(p, c, a, seen, true);
  }
  // The game ends the world and its effects with a clear of the whole depth buffer, drawn as if it were a picture, and puts what lies
  // flat on the screen on top: gauges, text, menus, fades. That lasts until it draws to another picture or the field ends.
  u32 worldFrame_ = ~0u, worldDepth_ = ~0u; bool overlay_ = false; u64 overlayField_ = ~0ull;
  // True for what must keep 4:3 proportions in a wide picture: the textured and the smaller parts of that overlay, and uploaded
  // pictures put straight on the display (films). Plain strips of the full height, eight side by side, are fades and cover the wide picture.
  // Follows the order of drawing, so it has to see every primitive.
  bool flat(const Prim& p) {
    if (overlayField_ != fields) { overlayField_ = fields; overlay_ = false; }
    const int n = p.type == 3 ? 2 : 3;
    const auto [xa, xb] = std::minmax_element(p.x, p.x + n); const auto [ya, yb] = std::minmax_element(p.y, p.y + n);
    const bool tall = p.type == 3 && *ya <= 0 && *yb >= 223 * 16, whole = tall && *xa <= 0 && *xb >= int(kWide) * 1024;
    if (whole && !p.tme && !p.zmsk && p.fbp != p.zbp && p.fbp != worldDepth_ && p.fbw == kWide && !overlay_) { worldFrame_ = p.fbp; worldDepth_ = p.zbp; }  // clears both
    if (whole && !p.tme && !p.abe && !p.zmsk && (p.test >> 16 & 7) == 3 && p.fbp == worldDepth_) overlay_ = true;
    else if (p.fbp != worldFrame_ && p.fbp != worldDepth_) overlay_ = false;
    // The black bars of a cutscene are such strips too, but only along the upper and the lower edge.
    const bool column = *xa >= 0 && *xa % 1024 == 0 && *xb - *xa == 1024 && *xb <= int(kWide) * 1024;
    const bool black = !p.tme && std::all_of(p.c, p.c + n, [](u32 c) { return !(c & 0xFFFFFF); });
    const bool bar = column && black && (*ya <= 0 || *yb >= 223 * 16);
    if (overlay_) return p.fbp == worldFrame_ && (p.tme || !(tall || bar));
    // Copies of what was drawn are not depth-tested against anything, and read a surface.
    return whole && p.tme && !p.abe && p.fbp != worldFrame_ && p.fbp != worldDepth_ && (p.test >> 16 & 7) == 7 && !find(p.tbp[0] / 32, false);
  }
  // The game writes the letters of its subtitles one after another to the same place and draws each at once. A copy of its own for every
  // letter lets one batch draw them all, where the upload of the next would otherwise end it. Up to 32 by 32 texels of 4 bits are two
  // blocks in a row. Only for what was just uploaded, so that the mirror has it.
  bool glyph(const Prim& p, const Pages& writes) const {
    if (!p.tme || p.type != 3 || p.tpsm != gs::T4 || p.tw > 5 || p.th > 5 || p.wms > 1 || p.wmt > 1 || (p.min >= 2 && p.mxl)) return false;
    Pages at; at.set(p.tbp[0] >> 5); at.set(((p.tbp[0] + 1) & 0x3FFF) >> 5);
    return (at & dirty_).any() && (at & ~fresh_).none() && (at & (finePages_ | writes)).none();
  }
  u32 copyGlyph(u32 bp) {
    uint8_t now[kGlyph], *to = static_cast<uint8_t*>(vram_.contents) + gs::kVram + size_t(at_ * kGlyphs) * kGlyph;
    for (u32 i = 0; i < 2; i++) std::memcpy(now + i * 256, &mirror_[((bp + i) & 0x3FFF) * 256], 256);
    if (!nGlyph_ || std::memcmp(to + (nGlyph_ - 1) * kGlyph, now, kGlyph)) std::memcpy(to + nGlyph_++ * kGlyph, now, kGlyph);
    return 0x4000 + (at_ * kGlyphs + nGlyph_ - 1) * 2;
  }
  // `area` is what the primitive may touch, `seen` whether it covers any pixel, `fine` whether it covers samples.
  void add(Prim& p, u32 c, const Area& area, bool seen = true, bool fine = false) {
    const Box b = seen ? Box{u8(p.x0 >> 4), u8(p.y0 >> 4), u8(p.x1 >> 4), u8(p.y1 >> 4)} : Box{1, 1, 0, 0};
    const u32 entries = seen ? u32(b.x1 - b.x0 + 1) * u32(b.y1 - b.y0 + 1) : 0;
    const Box fb = fine ? Box{u8(p.hx0 >> 4), u8(p.hy0 >> 4), u8(p.hx1 >> 4), u8(p.hy1 >> 4)} : Box{1, 1, 0, 0};
    Pages frame, depth;
    addPages(frame, p.fpsm, p.fbp, p.fbw, u32(area.x0), u32(area.y0), u32(area.x1), u32(area.y1));
    const bool usesDepth = p.test >> 16 & 1 && ((p.test >> 17 & 3) >= 2 || !p.zmsk);
    if (usesDepth) addPages(depth, p.zpsm, p.zbp, p.fbw, u32(area.x0), u32(area.y0), u32(area.x1), u32(area.y1));
    const Pages writes = p.zmsk ? frame : frame | depth;
    const bool copied = glyph(p, writes);
    const Pages texels = p.tme && !copied ? texPages_ : Pages{}, uses = frame | depth | texels;
    if ((uses & dirty_).any()) settle();
    const bool high = wants(p) && !(usesDepth && (frame & depth).any());
    const bool keep = hr_ && flat(p);
    // The menu samples an earlier image while replacing part of its alpha. Neighbouring tiles must see the same input.
    const bool feedback = p.fbp == p.tbp[0] && (texels & writes).any();
    if (open_ && ((hr_ && hr_->room() < 2) || nPrim_ == kPrims || (copied && nGlyph_ == kGlyphs) || nPalette_ == kPalettes || nList_ + need_ + entries > kList || nTile_ + need_ + entries > kList ||
                 (fine && nFineTile_ + kSide * kSide > kList))) commit();
    open();
    const u64 target[2] = {p.fbp | u64(p.fbw) << 16 | u64(p.fpsm) << 24, p.zbp | u64(p.zpsm) << 24};
    if (nPrim_ != first_ && (high != batchHr_ || target[0] != target_[0] || target[1] != target_[1] || (writes & textures_).any() || (texels & written_).any() || (frame & depth).any() ||
                             (feedback && glyphs_) || (copied && feedbackQueued_) ||  // the image read then holds local memory only
                             (high && ((frame & depthWritten_) | (depth & colorWritten_)).any()))) endBatch();
    if (feedback) feedbackQueued_ = true;
    if (copied) { p.tbp[0] = copyGlyph(p.tbp[0]); glyphs_ = true; }
    target_[0] = target[0]; target_[1] = target[1];
    if (fine_) {
      sharp_ = p.fbw > 4;
      p.reread = p.tme && (texels & ((finePages_ & ~uploaded(p.tpsm)) | writes)).any();
      p.inside = fine && p.tme && inside(p);
      if (p.reread && (texels & writes).any()) rereads++;
      fineBoxes_.push_back(fb);
      const u32 ink = p.fpsm == gs::C32 || p.fpsm == gs::C24 ? ~p.fbmsk & (p.fpsm == gs::C24 ? 0xFFFFFF : ~0u) : ~0u;
      inked_ |= (ink & 0xFFFFFF ? 1 : 0) | (ink & 0x0F000000 ? 2 : 0) | (ink & 0xF0000000 ? 4 : 0);
      if (usesDepth && !p.zmsk) inked_ |= planes(p.zpsm);
    }
    if (p.tme && gs::bits(p.tpsm) <= 8) p.clut = palette(p, c);
    Pool& pool = pool_[at_];
    static_cast<Prim*>(pool.prims.contents)[nPrim_++] = p;
    if (seen) paths_ = narrow(paths_, p);
    boxes_.push_back(b); need_ += entries;
    written_ |= writes; used_ |= uses; pool.writes |= writes; pool.reads |= uses; fresh_ &= ~writes;
    textures_ |= texels;
    if (high) {
      colorWritten_ |= frame; if (!p.zmsk) depthWritten_ |= depth;
      if (!batchHr_) { batchHr_ = true; color_ = surface(p.fbp / 32, false); depth_ = surface(p.zbp / 32, true); }
      addHr(p, r[0x40 + c], keep);
    }
  }
  void texture(Prim& p, u32 c) {
    const u64 t = r[6 + c], t1 = r[0x14 + c], cl = r[8 + c], ta = r[0x3B], m1 = r[0x34 + c], m2 = r[0x36 + c];
    p.tbp[0] = t & 0x3FFF; p.tbw[0] = t >> 14 & 63; p.tpsm = t >> 20 & 63; p.tw = std::min<u32>(t >> 26 & 15, 10); p.th = std::min<u32>(t >> 30 & 15, 10); p.tcc = t >> 34 & 1; p.tfx = t >> 35 & 3;
    for (u32 i = 0; i < 3; i++) {
      p.tbp[1 + i] = m1 >> (20 * i) & 0x3FFF; p.tbw[1 + i] = m1 >> (20 * i + 14) & 63;
      p.tbp[4 + i] = m2 >> (20 * i) & 0x3FFF; p.tbw[4 + i] = m2 >> (20 * i + 14) & 63;
    }
    p.lcm = t1 & 1; p.mxl = std::min<u32>(t1 >> 2 & 7, 6); p.mag = t1 >> 5 & 1; p.min = t1 >> 6 & 7; p.l = t1 >> 19 & 3; p.k = int(u32(t1 >> 32) << 20) >> 20;
    if ((t1 >> 9 & 1) && p.mxl) { p.mxl = 0; autoMip++; }
    p.wms = cl & 3; p.wmt = cl >> 2 & 3; p.minu = cl >> 4 & 0x3FF; p.maxu = cl >> 14 & 0x3FF; p.minv = cl >> 24 & 0x3FF; p.maxv = cl >> 34 & 0x3FF;
    p.ta0 = ta & 255; p.aem = ta >> 15 & 1; p.ta1 = ta >> 32 & 255; p.fog = u32(r[0x3D]) & 0xFFFFFF;
    const u64 key[5] = {t, t1, cl, m1, m2};
    if (!std::memcmp(key, texKey_, sizeof key)) return;
    std::memcpy(texKey_, key, sizeof key);
    formats.insert(p.tpsm);
    texPages_.reset();
    auto span = [](u32 mode, u32 lo, u32 hi, u32 size) { return mode == 2 ? std::max(lo, hi) : mode == 3 ? lo | hi : size - 1; };
    for (u32 l = 0; l <= (p.min >= 2 ? p.mxl : 0); l++)
      addPages(texPages_, p.tpsm, p.tbp[l], p.tbw[l], 0, 0, span(p.wms, p.minu, p.maxu, 1u << p.tw), span(p.wmt, p.minv, p.maxv, 1u << p.th));
  }
  // Index of the first entry of the current palette, expanded to 32 bits, in the buffer of the open pool.
  u32 palette(const Prim& p, u32 c) {
    const u64 t = r[6 + c];
    const u32 n = gs::bits(p.tpsm) == 8 ? 256 : 16, cpsm = t >> 51 & 15, csa = t >> 56 & 31;
    const u64 key = n | cpsm << 12 | csa << 16 | u64(p.ta0) << 32 | u64(p.ta1) << 40 | u64(p.aem) << 48;
    if (key == paletteKey_) return (nPalette_ - 1) * 256;
    paletteKey_ = key;
    u32* o = static_cast<u32*>(pool_[at_].palettes.contents) + nPalette_ * 256;
    for (u32 i = 0; i < n; i++) {
      const u32 at = csa * 16 + i;
      if (cpsm < 2) {
        u32 v = clut_[at & 255] | u32(clut_[(at & 255) + 256]) << 16;
        o[i] = cpsm ? (v & 0xFFFFFF) | (p.aem && !(v & 0xFFFFFF) ? 0 : p.ta0) << 24 : v;
      } else {
        u32 v = clut_[at & 511], a = v >> 15 ? p.ta1 : p.aem && !v ? 0 : p.ta0;
        o[i] = (v & 31) << 3 | (v >> 5 & 31) << 11 | (v >> 10 & 31) << 19 | a << 24;
      }
    }
    return nPalette_++ * 256;
  }
  void vertex(u64 v, bool fogged, bool kick) {
    const u64 prim = r[0x1A] & 1 ? r[0] : r[0x1B]; const u32 c = prim >> 9 & 1;
    const u64 of = r[0x18 + c];
    auto f = [](u64 b) { u32 x = u32(b); return ee::fin(x); };
    q_.push_back({int(v & 0xFFFF) - int(of & 0xFFFF), int(v >> 16 & 0xFFFF) - int(of >> 32 & 0xFFFF), fogged ? u32(v >> 32 & 0xFFFFFF) : u32(v >> 32),
                  f(r[2]), f(r[2] >> 32), f(r[1] >> 32), int(r[3] & 0x3FFF), int(r[3] >> 16 & 0x3FFF), u32(r[1]), fogged ? u32(v >> 56) : u32(r[10] >> 56)});
    const u32 type = r[0] & 7;
    static constexpr u32 count[] = {1, 2, 2, 3, 3, 3, 2, 0}, shape[] = {0, 1, 1, 2, 2, 2, 3, 0};
    if (!count[type]) { q_.clear(); return; }
    if (q_.size() < count[type]) return;
    if (kick) draw(q_.data(), count[type], shape[type]);
    if (type == 2 || type == 4) q_.erase(q_.begin());
    else if (type == 5) q_.erase(q_.begin() + 1);
    else q_.clear();
  }
  // The display circuits as their registers describe them, and the rectangle they cover. False when both are off.
  bool circuits(Circuits& c) const {
    c = {};
    const u64 pm = display[0];
    u32 x0 = ~0u, y0 = ~0u, x1 = 0, y1 = 0;
    for (u32 i = 0; i < 2; i++) {
      const u64 f = display[7 + i * 2], d = display[8 + i * 2];
      const u32 mh = (d >> 23 & 15) + 1, mv = (d >> 27 & 3) + 1;
      c.bp[i] = u32(f & 0x1FF) * 32; c.bw[i] = f >> 9 & 63; c.psm[i] = f >> 15 & 31; c.bx[i] = f >> 32 & 0x7FF; c.by[i] = f >> 43 & 0x7FF;
      c.dx[i] = u32(d & 0xFFF) / mh; c.dy[i] = u32(d >> 12 & 0x7FF) / mv; c.cw[i] = (u32(d >> 32 & 0xFFF) + 1) / mh; c.ch[i] = (u32(d >> 44 & 0x7FF) + 1) / mv;
      c.on[i] = (pm >> i & 1) && c.bw[i];
      if ((display[2] & 3) == 3) { c.ch[i] /= 2; c.dy[i] /= 2; }  // interlaced frame mode shows every buffer line in each field
      if (c.on[i]) { x0 = std::min(x0, c.dx[i]); y0 = std::min(y0, c.dy[i]); x1 = std::max(x1, c.dx[i] + c.cw[i]); y1 = std::max(y1, c.dy[i] + c.ch[i]); }
    }
    if (!c.on[0] && !c.on[1]) return false;
    c.x = x0; c.y = y0; c.w = x1 - x0; c.h = y1 - y0;
    c.constant_ = pm >> 5 & 1; c.alpha = pm >> 8 & 255; c.background = (u32(display[14]) & 0xFFFFFF) | u32(pm >> 7 & 1) << 31;
    c.plain = !c.on[1] && !(pm >> 7 & 1);  // a single circuit without a background colour is shown as is
    c.interlaced = (display[2] & 3) == 3;
    return c.w && c.h;
  }

 public:
  u64 r[128]{}, display[16]{};
  u64 fineBatches = 0, rereads = 0;  // of them primitives that read the target they draw to
  u64 directBatches = 0;             // those that took no render pass
  u64 prims[4]{}, textured = 0, blended = 0, empty = 0, autoMip = 0, fields = 0, batches = 0, pastes = 0, waits = 0;
  std::set<u32> formats;
  std::map<std::pair<std::string, u32>, u64> undefined;  // primitives not drawn because they name a format that does not exist
  bool drawing = true;
  std::function<void(id<MTLCommandBuffer>)> onCommit;  // for measurements: sees every command buffer just before it is submitted

  explicit Renderer(bool diagnostics = false) {
    dev_ = MTLCreateSystemDefaultDevice(); need(dev_, nil, "Metal device");
    NSError* err = nil;
    NSString* src = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n%@\n%@", kShared, kShader];
    id<MTLLibrary> lib = lib_ = [dev_ newLibraryWithSource:src options:nil error:&err]; need(lib, err, "shader library");
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    [values setConstantValue:&diagnostics type:MTLDataTypeBool atIndex:0];
    auto raster = [&](u32 kind) {
      [values setConstantValue:&kind type:MTLDataTypeUInt atIndex:1];
      NSError* error = nil;
      id<MTLFunction> fn = [lib newFunctionWithName:@"raster" constantValues:values error:&error];
      need(fn, error, "raster function");
      auto pipe = [dev_ newComputePipelineStateWithFunction:fn error:&error];
      need(pipe, error, "raster pipeline");
      if (pipe.maxTotalThreadsPerThreadgroup < 256) need(nil, nil, "threadgroup of 256");
      return pipe;
    };
    raster_ = raster(0); solid_ = raster(1); indexed_ = raster(2); sprites_ = raster(3);
    rgbaSprites_ = raster(4); rgb16Sprites_ = raster(5);
    addresses_ = pipeline(lib, @"addresses"); display_ = pipeline(lib, @"display"); weave_ = pipeline(lib, @"weave"); paste_ = pipeline(lib, @"paste");
    queue_ = [dev_ newCommandQueue];
    auto buffer = [&](size_t n) { id<MTLBuffer> b = [dev_ newBufferWithLength:n options:MTLResourceStorageModeShared]; need(b, nil, "buffer"); return b; };
    vram_ = buffer(gs::kVram + 3 * kGlyphs * kGlyph); drawn_ = buffer(4);
    // View the same 4 MiB as unsigned bytes. PS2 addressing, palette lookup and
    // filtering stay in the shader, so uploads and render-to-texture need no cache copies.
    auto indexDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Uint width:2048 height:2048 mipmapped:NO];
    indexDesc.usage = MTLTextureUsageShaderRead;
    indexDesc.storageMode = MTLStorageModeShared;
    feedback_ = buffer(gs::kVram);
    feedbackIndices_ = [feedback_ newTextureWithDescriptor:indexDesc offset:0 bytesPerRow:2048]; need(feedbackIndices_, nil, "feedback index texture");
    snapshot_ = pipeline(lib_, @"snapshotPages");
    indices_ = [vram_ newTextureWithDescriptor:indexDesc offset:0 bytesPerRow:2048];
    need(indices_, nil, "index texture");
    for (Pool& p : pool_) { p.prims = buffer(kPrims * sizeof(Prim)); p.palettes = buffer(kPalettes * 1024); p.tiles = buffer(kList * sizeof(Tile)); p.list = buffer(kList * 4); p.uploads = buffer(size_t(kUploads) * kPage); }
    r[0x1A] = 1;
  }
  ~Renderer() { commit(); for (Pool& p : pool_) if (p.cb) [p.cb waitUntilCompleted]; }
  // High resolution for pictures of `w` by `h` pixels or less, or the ordinary one. To be called between fields. The picture is the
  // largest one of exactly 4:3 that fits. With `wide`, surfaces have the requested size itself, reduced in proportion if a side
  // exceeds 4096; the same view then fills that shape, so only a camera made for it looks right.
  void resolution(bool fine, u32 w = 0, u32 h = 0, bool balanced = false, bool surfaces = false, bool wide = false) {
    const u32 prevW = outW_, prevH = outH_;
    if (surfaces && wide) {
      const u64 longest = std::max({w, h, 4096u});
      outW_ = std::max(u32(u64(w) * 4096 / longest), kWide * 64); outH_ = std::max(u32(u64(h) * 4096 / longest), kRows * 32);
    } else {
      const u32 k = surfaces ? std::clamp(std::min(w / 4, h / 3), 128u, 1024u) : std::min(w / 4, h / 3);
      outW_ = std::max(k, 80u) * 4; outH_ = std::max(k, 80u) * 3;
    }
    if (surfaces && hr_ && prevW == outW_ && prevH == outH_) return;
    if (hr_ || surfaces) {
      flush();
      surfaces_.clear(); color_ = depth_ = nullptr; hr_.reset(); seen_ = 0;
      if (surfaces) {
        hr_ = std::make_unique<HiRes>(dev_, outW_, outH_, kWide * 64, kRows * 32);
        fine = false;
      }
    }
    const int sx = balanced ? 3 : 5, sy = balanced ? 4 : 8;
    const bool changed = fine && (sx != samplesX_ || sy != samplesY_);
    if (fine == fine_ && !changed) return;
    commit();
    if (changed) {
      samplesX_ = sx; samplesY_ = sy;
      samples_ = nil; fineField_ = nil; fineColor_ = nil; fineDepth_ = nil;
    }
    if (fine && (changed || !finePass_[0])) finePipelines();
    if (fine && !samples_) {
      samples_ = [dev_ newBufferWithLength:size_t(gs::kVram) * samplesX_ * samplesY_ options:MTLResourceStorageModePrivate]; need(samples_, nil, "sample memory");
      for (Pool& p : pool_) {
        p.fineTiles = [dev_ newBufferWithLength:kList * 8 options:MTLResourceStorageModeShared]; need(p.fineTiles, nil, "buffer");
      }
    }
    if (!fine) { samples_ = nil; fineField_ = nil; for (Pool& p : pool_) p.fineTiles = nil; }  // command buffers keep what they use
    fine_ = fine; finePages_.reset(); for (u32 i = 0; i < 3; i++) { loaded_[i].reset(); arrived_[i].reset(); } seen_ = 0;
  }
  bool fine() const { return fine_ || hr_; }
  id<MTLTexture> sampledField() const { return fineField_; }  // all samples of the field shown last
  id<MTLDevice> device() const { return dev_; }
  id<MTLCommandQueue> queue() const { return queue_; }
  const char* name() const { return dev_.name.UTF8String; }
  void flush() { settle(); commit(); for (Pool& p : pool_) wait(p); }
  u32 drawn() { flush(); return *static_cast<u32*>(drawn_.contents); }
  void load(const uint8_t* vram, const u64* regs) { std::memcpy(mem(), vram, gs::kVram); finePages_.reset(); std::memcpy(r, regs, sizeof r); q_.clear(); }
  uint8_t* memory() { return mem(); }

  void reg(u32 n, u64 v) {
    if (n >= 128) return;
    if (n == 0x16 || n == 0x17) {  // TEX2 replaces the format and palette fields of TEX0
      constexpr u64 keep = ~(0x3Full << 20 | ~0ull << 37);
      n -= 0x10; v = (r[n] & keep) | (v & ~keep);
    }
    r[n] = v;
    switch (n) {
      case 0x00: q_.clear(); break;
      case 0x04: vertex(v, true, true); break;
      case 0x05: vertex(v, false, true); break;
      case 0x0C: vertex(v, true, false); break;
      case 0x0D: vertex(v, false, false); break;
      case 0x06: case 0x07: loadClut(v); break;
      case 0x50: case 0x51: case 0x52: transfer_.reg(nullptr, n, v); break;
      case 0x53: {
        const u64 b = r[0x50], at = r[0x51], size = r[0x52];
        const u32 psm = b >> 56 & 63, x = at >> 32 & 0x7FF, y = at >> 48 & 0x7FF, w = size & 0xFFF, h = size >> 32 & 0xFFF;
        transfer_.reg((v & 3) == 2 ? mem() : nullptr, n, v);
        if (fine_ && (v & 3) == 2) {  // a copy within local memory carries no samples along
          Pages to; const u32 dw = b >> 48 & 63;
          if (x + w > 2048 || y + h > 2048 || !w || !h || !gs::known(psm)) to.set(); else addPages(to, psm, b >> 32 & 0x3FFF, dw, x, y, x + w - 1, y + h - 1);
          finePages_ &= ~to;
        }
        transferPages_.reset();
        if ((v & 3) == 0 && gs::known(psm) && w && h) {
          if (x + w > 2048 || y + h > 2048) transferPages_.set();  // wraps around
          // Treating every unaligned base as two pages can wrap onto the active framebuffer.
          else addBlocks(transferPages_, psm, b >> 32 & 0x3FFF, b >> 48 & 63, x, y, x + w - 1, y + h - 1);
        }
        break;
      }
    }
  }

 private:
  void arrive() {
    dirty_ |= transferPages_;
    if (fine_) for (u32 i = 0; i < 3; i++) if (planes(transfer_.buf >> 56 & 63) >> i & 1) arrived_[i] |= transferPages_;
  }
  // Aligned index maps and palettes arrive in linear order. Retain both the original
  // bytes (for exact comparisons) and the GS page layout (for direct reuse).
  struct Upload {
    u32 format, width;
    std::vector<uint8_t> source, pages;
  };
  std::list<Upload> uploads_;
  size_t cachedBytes_ = 0;
  std::vector<uint8_t> incoming_;

  size_t cacheImage(const u64* p, size_t words) {
    auto& t = transfer_;
    const u32 format = t.buf >> 56 & 63, bp = t.buf >> 32 & 0x3FFF, bw = t.buf >> 48 & 63;
    const u32 w = t.size & 0xFFF, h = t.size >> 32 & 0xFFF;
    if (t.dir || t.x || t.y || t.have || (t.pos >> 32 & 0x7FF) || (t.pos >> 48 & 0x7FF)) return 0;
    const bool palette = format == gs::C32 && w == 16 && h == 16 && !(bp & 3);
    if (!palette && ((format != gs::T8 && format != gs::T4) || (bp & 31) ||
        !w || !h || w != bw * 64 || w > 2048 || h > 2048 || w % 128 || h % (format == gs::T8 ? 64 : 128))) return 0;
    const size_t bytes = size_t(w) * h * gs::bits(format) / 8, start = bp * 256;
    const size_t page = start / kPage, count = (bytes + kPage - 1) / kPage;
    if (start + bytes > gs::kVram || transferPages_.count() != count) return 0;
    for (size_t j = 0; j < count; j++) if (!transferPages_[page + j]) return 0;
    if (incoming_.size() < bytes) incoming_.resize(bytes);
    // Consume only complete, uninterrupted image records. A split transfer
    // follows the ordinary streaming path without touching the cache.
    size_t i = 0;
    for (size_t at = 0; at < bytes;) {
      if (i + 2 > words || p[i] != gs::kImage || !p[i + 1]) return 0;
      if (p[i + 1] > (words - i - 2) / 2 || p[i + 1] > (bytes - at) / 16) return 0;
      const size_t n = p[i + 1] * 16;
      std::memcpy(incoming_.data() + at, p + i + 2, n);
      at += n; i += 2 + n / 8;
    }
    auto hit = std::find_if(uploads_.begin(), uploads_.end(), [&](const Upload& u) {
      return u.format == format && u.width == w && u.source.size() == bytes && !std::memcmp(u.source.data(), incoming_.data(), bytes);
    });
    // A 16x16 C32 palette occupies four adjacent blocks inside one page.
    // Preserve the rest of that page even on a hit.
    auto* dst = (palette ? mirror(transferPages_) : mirror_.data()) + start;
    if (hit == uploads_.end()) {
      for (size_t at = 0; at < bytes; at += 16) t.data(mirror_.data(), incoming_.data() + at, 16);
      constexpr size_t budget = 8 * 1024 * 1024;
      // Bound both storage and the exact-match search for small palettes.
      while (uploads_.size() >= 64 || cachedBytes_ + 2 * bytes > budget) {
        cachedBytes_ -= 2 * uploads_.back().pages.size();
        uploads_.pop_back();
      }
      uploads_.push_front({format, w, {incoming_.data(), incoming_.data() + bytes}, {dst, dst + bytes}});
      cachedBytes_ += 2 * bytes;
    } else {
      uploads_.splice(uploads_.begin(), uploads_, hit);
      t.pixels += w * h; t.x = 0; t.y = h; t.dir = 3;
      const auto* src = hit->pages.data();
      if ((transferPages_ & ~fresh_).none() && !std::memcmp(dst, src, bytes)) return i;
      std::memcpy(dst, src, bytes);
    }
    fresh_ |= transferPages_;
    arrive();
    return i;
  }
  // Only discard a stale page if the stream contains its entire replacement
  // before any intervening register, draw or field boundary. GIF often emits one quadword at a time.
  bool replacesPage(const u64* p, size_t words) const {
    const auto& t = transfer_;
    if (t.dir || t.x || t.y || t.have || (t.buf >> 56 & 63) != gs::C32 || (t.buf >> 32 & 31) ||
        (t.pos >> 32 & 0x7FF) || (t.pos >> 48 & 0x7FF) || (t.size & 0xFFF) != 64 || (t.size >> 32 & 0xFFF) != 32) return false;
    if (transferPages_.count() != 1 || !transferPages_[(t.buf >> 37) & 511]) return false;
    size_t left = kPage / 16;
    while (words >= 2 && p[0] == gs::kImage && p[1] <= (words - 2) / 2) {
      if (p[1] >= left) return true;
      left -= p[1];
      const size_t step = 2 + p[1] * 2;
      words -= step; p += step;
    }
    return false;
  }
 public:
  void image(const u64* qw, size_t n) {
    transfer_.data(mirror(transferPages_), reinterpret_cast<const uint8_t*>(qw), n * 16);
    arrive();
  }
  // `field(v)` is called at the end of every display field with the value recorded there.
  void records(const u64* p, size_t words, const std::function<void(u64)>& field) {
    for (size_t i = 0; i + 1 < words; i += 2) {
      const u64 kind = p[i], v = p[i + 1];
      if (kind == gs::kImage) {
        if (v > (words - i - 2) / 2) throw std::runtime_error("truncated stream");
        if (!transfer_.x && !transfer_.y) {
          if (size_t used = cacheImage(p + i, words - i)) { i += used - 2; continue; }
          if ((transferPages_ & ~fresh_).any() && replacesPage(p + i, words - i)) fresh_ |= transferPages_;
        }
        image(p + i + 2, v); i += v * 2;
      } else if (kind == gs::kField) { fields++; if (field) field(v); }
      else if (kind >= gs::kDisplay) display[(kind - gs::kDisplay) & 15] = v;
      else reg(u32(kind), v);
    }
  }
  bool presentFine(const Circuits& c, const Pages& shown, id<MTLTexture> out, void (^done)()) {
    if (!out) { commit(); return false; }
    const u32 w = c.w * samplesX_, h = c.h * samplesY_;
    if (!fineField_ || fineField_.width != w || fineField_.height != h) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
      d.storageMode = MTLStorageModePrivate; d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      fineField_ = [dev_ newTextureWithDescriptor:d]; need(fineField_, nil, "field texture");
    }
    pool_[at_].reads |= shown; seen_ = 0;
    u32 sampled[16]{};
    each(finePages_, [&](u32 i) { sampled[i >> 5] |= 1u << (i & 31); });
    [enc_ setComputePipelineState:displayFine_]; [enc_ setBytes:&c length:sizeof c atIndex:0];
    [enc_ setBuffer:vram_ offset:0 atIndex:1]; [enc_ setBuffer:vram_ offset:0 atIndex:2]; [enc_ setBuffer:samples_ offset:0 atIndex:3]; [enc_ setBuffer:samples_ offset:0 atIndex:4];
    [enc_ setBytes:sampled length:sizeof sampled atIndex:5]; [enc_ setTexture:fineField_ atIndex:0];
    [enc_ dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(20, 16, 1)];
    [enc_ setComputePipelineState:fit_]; [enc_ setTexture:fineField_ atIndex:0]; [enc_ setTexture:out atIndex:1];
    [enc_ dispatchThreads:MTLSizeMake(out.width, out.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [pool_[at_].cb addCompletedHandler:^(id<MTLCommandBuffer>) { done(); }];
    commit();
    return true;
  }
  // Puts the current field, joined with the previous ones, into the texture `target` returns for a size. `done` runs when the GPU
  // has finished with it. False when the display is off; the drawing so far is submitted in any case.
  bool present(bool lower, id<MTLTexture> (^target)(u32 w, u32 h), void (^done)()) {
    settle();
    Circuits c;
    if (hr_ && circuits(c) && !(c.on[0] && c.on[1])) {
      const u32 i = c.on[1] ? 1 : 0;
      if (gs::bits(c.psm[i]) != 16 && c.bw[i] == kWide && !c.bx[i] && !c.by[i] && c.w == kWide * 64 && c.h == kRows * 32) {
        if (Surface* s = find(c.bp[i] / 32, false)) {
          id<MTLTexture> out = target(outW_, outH_);
          if (!out) { commit(); return false; }
          open(); endBatch(); rest();
          Pool& pool = pool_[at_];
          if (s->older.any()) {
            pool.reads |= s->older;
            hr_->fetch(pool.cb, vram_, s->image, {s->page * 32, kWide, gs::C32, 0, gs::Z24, 0, 0, 0, 0}, rects(*s, s->older));
            s->older.reset();
          }
          hr_->show(pool.cb, s->image, out);
          [pool.cb addCompletedHandler:^(id<MTLCommandBuffer>) { done(); }];
          commit();
          return true;
        }
      }
    }
    if (fine_ && circuits(c)) {
      open(); endBatch(); release(); compute();
      Pages shown;
      for (u32 i = 0; i < 2; i++) if (c.on[i]) addPages(shown, c.psm[i], c.bp[i], c.bw[i], c.bx[i], c.by[i], c.bx[i] + c.cw[i] - 1, c.by[i] + c.ch[i] - 1);
      if ((shown & finePages_).any()) return presentFine(c, shown, target(outW_, outH_), done);
    }
    id<MTLTexture> out = circuits(c) ? target(c.w, c.h * 2) : nil;
    if (!out) { commit(); return false; }
    c.lower = lower;
    if (!field_[0] || field_[0].width != c.w || field_[0].height != c.h) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:c.w height:c.h mipmapped:NO];
      d.storageMode = MTLStorageModePrivate; d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      for (auto& f : field_) { f = [dev_ newTextureWithDescriptor:d]; need(f, nil, "field texture"); }
      seen_ = 0;
    }
    open(); endBatch(); release(); compute();
    for (u32 i = 0; i < 2; i++) if (c.on[i]) addPages(pool_[at_].reads, c.psm[i], c.bp[i], c.bw[i], c.bx[i], c.by[i], c.bx[i] + c.cw[i] - 1, c.by[i] + c.ch[i] - 1);
    std::rotate(field_, field_ + 3, field_ + 4);
    seen_ = std::min(seen_ + 1, 4u);
    [enc_ setBytes:&c length:sizeof c atIndex:0]; [enc_ setBuffer:vram_ offset:0 atIndex:1]; [enc_ setBuffer:vram_ offset:0 atIndex:2];
    [enc_ setComputePipelineState:display_]; [enc_ setTexture:field_[0] atIndex:0];
    [enc_ dispatchThreads:MTLSizeMake(c.w, c.h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc_ setComputePipelineState:weave_];
    for (u32 i = 0; i < 4; i++) [enc_ setTexture:field_[std::min(i, seen_ - 1)] atIndex:i];
    [enc_ setTexture:out atIndex:4];
    [enc_ dispatchThreads:MTLSizeMake(c.w, c.h * 2, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [pool_[at_].cb addCompletedHandler:^(id<MTLCommandBuffer>) { done(); }];
    commit();
    return true;
  }
  // What the display circuits show in one field, at frame-buffer resolution. The two circuits are merged as PMODE asks.
  Image scanout() {
    Image o; Circuits c;
    if (!circuits(c)) return o;
    const uint8_t* m = mem();
    o.w = c.w; o.h = c.h; o.px.resize(size_t(o.w) * o.h * 4);
    auto fetch = [&](u32 i, u32 x, u32 y, u32& v) {
      if (!c.on[i] || x < c.dx[i] || y < c.dy[i] || x >= c.dx[i] + c.cw[i] || y >= c.dy[i] + c.ch[i]) return false;
      v = gs::read(m, c.psm[i], c.bp[i], c.bw[i], (x - c.dx[i] + c.bx[i]) & 2047, (y - c.dy[i] + c.by[i]) & 2047);
      if (gs::bits(c.psm[i]) == 16) v = (v & 31) << 3 | (v >> 5 & 31) << 11 | (v >> 10 & 31) << 19 | (v >> 15) << 31;
      return true;
    };
    for (u32 y = 0; y < o.h; y++) for (u32 x = 0; x < o.w; x++) {
      u32 a = 0, b = 0;
      bool ha = fetch(0, x + c.x, y + c.y, a), hb = fetch(1, x + c.x, y + c.y, b);
      if (c.background >> 31 || !hb) b = c.background & 0xFFFFFF;
      u32 w = !ha ? 0 : c.plain ? 255 : std::min<u32>(255, c.constant_ ? c.alpha : (a >> 24) * 2);
      uint8_t* q = &o.px[(size_t(y) * o.w + x) * 4];
      for (u32 i = 0; i < 3; i++) q[i] = uint8_t(((a >> (8 * i) & 255) * w + (b >> (8 * i) & 255) * (255 - w)) / 255);
      q[3] = 255;
    }
    return o;
  }
  bool addressesMatch() {
    bool ok = true;
    for (u32 psm : {0, 1, 2, 10, 19, 20, 27, 36, 44, 48, 49, 50, 58}) {
      const u32 in[3] = {psm, 0x1234, 10};
      id<MTLBuffer> out = [dev_ newBufferWithLength:256 * 256 * 4 options:MTLResourceStorageModeShared];
      id<MTLCommandBuffer> cb = [queue_ commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:addresses_]; [e setBytes:in length:sizeof in atIndex:0]; [e setBuffer:out offset:0 atIndex:1];
      [e dispatchThreads:MTLSizeMake(256, 256, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      const u32* g = static_cast<const u32*>(out.contents);
      std::set<u32> seen;
      for (u32 y = 0; y < 256; y++) for (u32 x = 0; x < 256; x++) { u32 a = gs::address(psm, in[1], in[2], x, y); ok &= a == g[y * 256 + x]; seen.insert(a); }
      ok &= seen.size() == 256 * 256;  // no two pixels share storage
    }
    return ok;
  }
};
