// Hardware rasteriser for GS triangles and sprites at a high resolution, used next to Renderer (gs_renderer.hpp).
// Colour and depth are two R32Uint textures. The fragment function reads both through framebuffer fetch in one raster order group,
// so tests and blending are the integer operations of `pixel` and overlapping primitives take effect in drawing order.
//
// Sampling: the GS samples pixel px at coordinate px * 16. A native picture enlarged by the window's linear sampler shows native
// position (i + 0.5) * nativeWidth / width - 0.5 in column i, rows alike, so that is where triangles and filtered sprites are sampled.
// Scissors, sprite outlines and unfiltered sprites follow the cells native pixels fill, i * nativeWidth / width, which are centred on
// the same positions. `centred = false` uses the latter for everything: at whole multiples n every n-th pixel is then a native sample,
// but shapes lie (width / nativeWidth - 1) / 2 pixels too far left, and too far up likewise.
//
// Not covered: points and lines, frame and depth buffers that overlap each other, region-repeat reads of a snapshot.
#pragma once


#include <map>
#include <numeric>

#define HIRES_SHARED(...) __VA_ARGS__ static NSString* const kHiResShared = @#__VA_ARGS__;
HIRES_SHARED(
struct HiResFrame { uint width; uint height; int numX; int denX; int numY; int denY; float scaleX; float scaleY; float shiftU; float shiftV; int offX; int offY; int left; };
struct HiResSetup { long e1[3]; long e2[3]; long z[3]; long area; int box[4]; };
struct HiResMap { uint fbp; uint fbw; uint fpsm; uint zbp; uint zpsm; uint x0; uint y0; uint w; uint h; };
)

static NSString* const kHiResShader = @R"(
// An indexed texture in its final colours. Smaller ones fill the slice by repetition, so one repeating sampler suits every size.
kernel void decodeIndexed(constant Prim& p [[buffer(0)]], device const uchar* bytes [[buffer(1)]], device const uint* pal [[buffer(2)]],
                          constant uint& slice [[buffer(3)]], texture2d_array<uint, access::write> dst [[texture(0)]], uint2 g [[thread_position_in_grid]]) {
  const uint a = address(p.tpsm, p.tbp[0], p.tbw[0], g.x & ((1u << p.tw) - 1), g.y & ((1u << p.th) - 1));
  const uint i = p.tpsm == 19 ? uint(bytes[a]) : (uint(bytes[a >> 1]) >> ((a & 1) * 4)) & 15;
  dst.write(uint4(pal[p.clut + i]), g, slice);
}
constant bool predecoded = path == 7;
constant bool fromTarget [[function_constant(2)]];
// State the pipeline is made for; HiRes::state packs it.
constant uint state [[function_constant(3)]];
constant bool sprite = (state & 1) != 0, smooth = (state >> 1 & 1) != 0, fogged = (state >> 2 & 1) != 0, blended = (state >> 3 & 1) != 0, texels = (state >> 4 & 1) != 0,
              alphaTest = (state >> 5 & 1) != 0, destTest = (state >> 6 & 1) != 0, skipping = (state >> 7 & 1) != 0, perPixel = (state >> 8 & 1) != 0, masked = (state >> 9 & 1) != 0,
              clamped = (state >> 10 & 1) != 0, mips = (state >> 11 & 1) != 0, oneFilter = (state >> 12 & 1) != 0, linearFilter = (state >> 13 & 1) != 0, keepDepth = (state >> 16 & 1) != 0,
              textureAlpha = (state >> 17 & 1) != 0, dithered = (state >> 20 & 1) != 0, narrowFrame = (state >> 21 & 1) != 0, opaque = (state >> 22 & 1) != 0, testing = (state >> 23 & 1) != 0;
constant uint depthTest = state >> 14 & 3, function = state >> 18 & 3, depthMax = (state >> 24 & 3) == 0 ? 0xFFFFFFFF : (state >> 24 & 3) == 1 ? 0xFFFFFF : 0xFFFF;
struct HiResVertex { float4 position [[position]]; uint prim [[flat]]; };
struct HiResTarget { uint c [[color(0), raster_order_group(0)]]; uint z [[color(1), raster_order_group(0)]]; };

// The viewport is 4096 pixels square whatever the target, which keeps this conversion free of rounding.
vertex HiResVertex hiresVertex(uint id [[vertex_id]], device const Prim* prims [[buffer(0)]], device const HiResSetup* setups [[buffer(1)]],
                               constant HiResFrame& f [[buffer(2)]]) {
  const uint n = id >> 2, k = id & 3;
  float2 at;
  if (prims[n].type == 3) at = float2(setups[n].box[k & 1], setups[n].box[2 + (k >> 1)]);
  else {
    // The outermost samples lie up to half a native pixel outside the screen, where a linear sampler repeats the border. Corners on
    // the border move out to them, or a screen-filling triangle would miss the first columns and rows.
    const float2 first = float2(f.offX, f.offY) / float2(f.denX, f.denY), v = float2(prims[n].x[k], prims[n].y[k]);
    at = (select(v, first, v <= 0 && v > first) - first) * float2(f.scaleX, f.scaleY) + 0.5f;
  }
  at.x += f.left;
  return {float4(at.x / 2048 - 1, 1 - at.y / 2048, 0, 1), n};
}

uint4 snapTexel(device const Prim& p, texture2d<uint, access::read> snap, device const uint* pal, int2 at) {
  const uint v = snap.read(uint2(clamp(at, int2(0), int2(snap.get_width(), snap.get_height()) - 1))).r;
  if (p.tpsm == 27) return split(pal[p.clut + (v >> 24)]);
  uint4 t = split(v);
  if (is16(p.tpsm)) t.a = v >> 31 ? p.ta1 : p.aem && !(v & 0xFFFFFF) ? 0 : p.ta0;
  else if ((p.tpsm & 15) == 1) t.a = p.aem && !(v & 0xFFFFFF) ? 0 : p.ta0;
  return t;
}
uint4 snapSample(device const Prim& p, constant HiResFrame& f, texture2d<uint, access::read> snap, device const uint* pal, float2 uv, bool linear, bool centred) {
  const float2 size = float2(1 << p.tw, 1 << p.th), scale = float2(f.scaleX, f.scaleY) * 16;
  uv.x = p.wms == 0 ? uv.x - floor(uv.x / size.x) * size.x : p.wms == 1 ? clamp(uv.x, 0.0f, size.x) : clamp(uv.x, float(p.minu), float(p.maxu + 1));
  uv.y = p.wmt == 0 ? uv.y - floor(uv.y / size.y) * size.y : p.wmt == 1 ? clamp(uv.y, 0.0f, size.y) : clamp(uv.y, float(p.minv), float(p.maxv + 1));
  const float2 first = centred ? float2(f.offX, f.offY) / float2(f.numX, f.numY) : float2(0);  // to columns, the reverse of the sampling rule
  // An unscaled copy that addresses texel centres reads the pixel it stands on, not one half a native pixel further.
  const float2 shift = p.type == 3 && p.fst ? select(float2(0), float2(0.5f), (int2(p.u[0] - p.x[0], p.v[0] - p.y[0]) & 15) == 8) : float2(f.shiftU, f.shiftV);
  if (!linear) return snapTexel(p, snap, pal, int2(floor((uv - shift) * scale - first + 1.0f / 16)));
  const int2 at = int2(floor(((uv - 0.5f) * scale - first) * 16 + 0.5f)), i = at >> 4;
  const uint2 k = uint2(at & 15);
  const uint4 a = snapTexel(p, snap, pal, i), b = snapTexel(p, snap, pal, i + int2(1, 0)), c = snapTexel(p, snap, pal, i + int2(0, 1)), d = snapTexel(p, snap, pal, i + 1);
  return (a * (16 - k.x) * (16 - k.y) + b * k.x * (16 - k.y) + c * (16 - k.x) * k.y + d * k.x * k.y) >> 8;
}

// Triangles with a palette texture: HiRes::add packs 1 | T8 << 1 | wms << 2 | wmt << 4, or 0 for everything else.
constant uint indexedMode [[function_constant(4)]];
constant bool indexed8 = (indexedMode >> 1 & 1) != 0;
constant uint wrapU = indexedMode >> 2 & 3, wrapV = indexedMode >> 4 & 3;
template <class T> T wrapped(uint mode, T at, int size, int lo, int hi) {
  return mode == 0 ? at & (size - 1) : mode == 1 ? clamp(at, T(0), T(size - 1)) : mode == 2 ? clamp(at, T(lo), T(hi)) : (at & lo) | hi;
}
// `address` for 8 and 4 bits, split into what comes from x and what comes from y. Bits 1 and 2 of y also flip one bit of the x part.
template <class T> T indexedColumn(T x) {
  return indexed8 ? (x & 1) << 2 | (x & 6) << 3 | (x & 8) >> 2 | (x & 16) << 4 | (x & 32) << 5 | (x & ~63u) << 6
                  : (x & 1) << 3 | (x & 6) << 4 | (x & 24) >> 2 | (x & 32) << 5 | (x & 64) << 6 | (x & ~127u) << 7;
}
template <class T> T indexedLine(T y, uint bp, uint bw) {
  return indexed8 ? bp * 256 + (y >> 6) * ((bw >> 1) * 8192) + ((y & 1) << 3 | (y & 2) >> 1 | (y & 12) << 4 | (y & 16) << 5 | (y & 32) << 6)
                  : bp * 512 + (y >> 7) * ((bw >> 1) * 16384) + ((y & 1) << 4 | (y & 2) >> 1 | (y & 12) << 5 | (y & 16) << 5 | (y & 32) << 6 | (y & 64) << 7);
}
template <class T> T indexedFlip(T y) { return indexed8 ? (y << 4 ^ y << 3) & 32 : (y << 5 ^ y << 4) & 64; }
// sampleAt for those triangles, with the same integer weights. Their sum is 256, so 16 bits hold every total.
uint4 sampleIndexed(device const Prim& p, Mem m, uint level, float2 uv, bool linear) {
  uv /= float(1 << level);
  const int2 size = max(int2(1), int2(1 << p.tw, 1 << p.th) >> int(level));
  const uint down = wrapU == 2 ? level : 0, across = wrapV == 2 ? level : 0;
  const int2 lo = int2(p.minu >> down, p.minv >> across), hi = int2(p.maxu >> down, p.maxv >> across);
  const uint bp = p.tbp[level], bw = p.tbw[level];
  device const uint* pal = m.pal + p.clut;
  auto read = [&](uint a) {
    if (indexed8) { a &= 0x3FFFFF; return ushort4(as_type<uchar4>(pal[m.indices.read(uint2(a & 2047, a >> 11)).r])); }
    a &= 0x7FFFFF; return ushort4(as_type<uchar4>(pal[uint(m.b[a >> 1]) >> ((a & 1) * 4) & 15]));
  };
  if (!linear) {
    const int2 i = int2(floor(uv));
    const uint x = uint(wrapped(wrapU, i.x, size.x, lo.x, hi.x)), y = uint(wrapped(wrapV, i.y, size.y, lo.y, hi.y));
    return uint4(read((indexedColumn(x) ^ indexedFlip(y)) + indexedLine(y, bp, bw)));
  }
  const int2 f = int2(floor(uv * 16)) - 8, i = f >> 4;
  const ushort2 k = ushort2(f & 15), n = 16 - k;
  const uint2 x = indexedColumn(uint2(wrapped(wrapU, int2(i.x, i.x + 1), size.x, lo.x, hi.x)));
  const uint2 y = uint2(wrapped(wrapV, int2(i.y, i.y + 1), size.y, lo.y, hi.y)), line = indexedLine(y, bp, bw), flip = indexedFlip(y);
  const uint2 a = (x ^ flip.x) + line.x, b = (x ^ flip.y) + line.y;
  return uint4(((read(a.x) * n.x + read(a.y) * k.x) * n.y +(read(b.x) * n.x + read(b.y) * k.x) * k.y) >> 8);
}
uint4 sampleTexture(device const Prim& p, Mem m, uint level, float2 uv, bool linear) {
  if (indexedMode) return sampleIndexed(p, m, level, uv, linear);
  return sampleAt(p, m, level, uv, linear);
}

// The steps of `pixel`, in the same order, with the two attachments in place of GS memory. A 16-bit frame is held expanded to 32
// bits but keeps only the values 16 bits can hold.
fragment HiResTarget hiresFragment(HiResVertex in [[stage_in]], uint oldC [[color(0), raster_order_group(0)]], uint oldZ [[color(1), raster_order_group(0)]],
                                   device const Prim* prims [[buffer(0)]], device uint* w [[buffer(1)]], device ushort* h [[buffer(2)]], device uchar* b [[buffer(3)]],
                                   device const uint* pal [[buffer(5)]], constant HiResFrame& f [[buffer(6)]], device const HiResSetup* setups [[buffer(7)]],
                                   texture2d<uint, access::read> indices [[texture(0)]], texture2d<uint, access::read> snap [[texture(1), function_constant(fromTarget)]],
                                   texture2d_array<uint> decoded [[texture(2), function_constant(predecoded)]]) {
  device const Prim& p = prims[in.prim];
  device const HiResSetup& s = setups[in.prim];
  const HiResTarget keep = {oldC, oldZ};
  const int i = int(in.position.x) - ((state >> 28 & 1) != 0 ? f.left : 0), j = int(in.position.y);
  const int px = i * f.numX / (f.denX * 16), py = j * f.numY / (f.denY * 16);
  if (skipping && uint(py & 1) == (p.skip & 1)) return keep;

  uint z = p.z[1];
  if (!sprite && (state & (1u << 26)) == 0) {
    // Thirty fraction bits; the sum may wrap on the way but the result fits. Rounds towards the first vertex like the division in `pixel`.
    const long d = s.z[0] * i + s.z[1] * j + s.z[2], bias = 1 << 13;
    const long t = d >= 0 ? (d + bias) >> 30 : -((bias - d) >> 30);
    const long at = long(p.z[0]) + t, low = long(min(p.z[0], min(p.z[1], p.z[2]))), high = long(max(p.z[0], max(p.z[1], p.z[2])));
    z = uint(at < low ? low : at > high ? high : at);
  }
  const uint zt = depthTest, zmax = depthMax;
  z = min(z, zmax);
  if (zt == 0) return keep;
  if (zt >= 2) { const uint d = oldZ & zmax; if (zt == 2 ? z < d : z <= d) return keep; }

  float3 k = float3(0);
  if (!sprite && (smooth || fogged || (path != 1 && (path != 0 || p.tme)))) {
    const long e1 = s.e1[0] * i + s.e1[1] * j + s.e1[2], e2 = s.e2[0] * i + s.e2[1] * j + s.e2[2];
    k = float3(float(s.area - e1 - e2), float(e1), float(e2)) / float(s.area);
  }
  uint4 color = split(p.c[sprite ? 1 : 2]); uint fog = p.f[sprite ? 1 : 2];
  if (!sprite) {
    if (smooth) {
      const float4 c0 = float4(split(p.c[0]));
      color = uint4(clamp(c0 + (float4(split(p.c[1])) - c0) * k.y + (float4(split(p.c[2])) - c0) * k.z + 1.0f / 4096, 0.0f, 255.0f));
    }
    const float f0 = float(p.f[0]);
    if (fogged) fog = uint(clamp(f0 + (float(p.f[1]) - f0) * k.y + (float(p.f[2]) - f0) * k.z + 1.0f / 4096, 0.0f, 255.0f));
  }
  if (path != 1 && (path != 0 || p.tme)) {
    const Mem m{w, h, b, pal, indices};
    float2 uv; float q = 1;
    const bool minLinear = p.min == 1 || p.min >= 4;
    const float spriteLod = oneFilter ? 0 : float(p.k) / 16 + (p.lcm || texels || p.q[1] == 0 ? 0 : -log2(abs(p.q[1])) * float(1 << p.l));
    const bool centred = !sprite || (oneFilter ? linearFilter : spriteLod <= 0 ? p.mag != 0 : minLinear);
    int2 pos = int2(i * f.numX, j * f.numY) + (centred ? int2(f.offX, f.offY) : int2(0));  // sixteenths times the denominators
    const int2 den = int2(f.denX, f.denY);
    // A centred sample can hit a console sample only if each offset is divisible by the grid step's gcd.
    const bool2 onNative = !sprite && (state & (1u << 27)) ? bool2(false) : pos % (den * 16) == 0;
    float2 at = float2(0);
    if (sprite) {
      const int2 a = int2(p.x[0], p.y[0]), c = int2(p.x[1], p.y[1]);
      if (centred && !fromTarget) {  // between the first and last native samples, so filtering reaches no further than it did
        const int2 low = (min(a, c) + 15) & ~15, high = max(low, ((max(a, c) + 15) & ~15) - 16);
        pos = clamp(pos, low * den, high * den);
      }
      at = float2(pos - a * den) / float2((c - a) * den);
    }
    if (texels) {
      if (sprite) uv = float2(p.u[0], p.v[0]) + at * float2(p.u[1] - p.u[0], p.v[1] - p.v[0]);
      else uv = float2(p.u[0], p.v[0]) * k.x + float2(p.u[1], p.v[1]) * k.y + float2(p.u[2], p.v[2]) * k.z;
      uv /= 16;
    } else {
      float2 st;
      if (sprite) { st = float2(mix(p.s[0], p.s[1], at.x), mix(p.t[0], p.t[1], at.y)); q = p.q[1]; }
      else { st = float2(p.s[0], p.t[0]) * k.x + float2(p.s[1], p.t[1]) * k.y + float2(p.s[2], p.t[2]) * k.z; q = p.q[0] * k.x + p.q[1] * k.y + p.q[2] * k.z; }
      uv = (q != 0 ? st / q : st) * float2(1 << p.tw, 1 << p.th);
    }
    const float lod = oneFilter ? 0 : float(p.k) / 16 + (p.lcm || texels || q == 0 ? 0 : -log2(abs(q)) * float(1 << p.l));
    uint4 t;
    if (fromTarget) t = snapSample(p, f, snap, pal, clamp(uv, -65536.0f, 65536.0f), oneFilter ? linearFilter : lod <= 0 ? p.mag != 0 : minLinear, centred);
    else {
      // The allowance of `pixel` on native samples. Between them it would exceed the distance to the next texel, so it is smaller.
      const bool2 same = sprite ? onNative : bool2(all(onNative));
      uv = floor(clamp(uv, -65536.0f, 65536.0f) * 16 + select(float2(1.0f / 256), float2(1.0f / 32), same)) / 16;
      if (path == 7) {
        // Outside the limits both neighbours are the border texel, which is the same as giving it the whole weight.
        const int2 f = int2(uv * 16) - 8, lo = int2(p.minu, p.minv), hi = int2(p.maxu, p.maxv), i = f >> 4, at = clamp(i, lo, hi);
        const ushort2 k = select(ushort2(f & 15), ushort2(0), i < lo || i >= hi), n = 16 - k;
        // The corner the four texels share is exact in this coordinate.
        constexpr sampler repeating(coord::normalized, s_address::repeat, t_address::repeat, filter::nearest);
        const uint4 g = decoded.gather(repeating, float2((at & 255) + 1) / 256, p.clut);
        auto tap = [](uint v) { return ushort4(as_type<uchar4>(v)); };
        t = uint4(((tap(g.w) * n.x + tap(g.z) * k.x) * n.y + (tap(g.x) * n.x + tap(g.y) * k.x) * k.y) >> 8);
      } else if (oneFilter) t = sampleTexture(p, m, 0, uv, linearFilter);
      else if (lod <= 0) t = sampleTexture(p, m, 0, uv, p.mag);
      else if (!mips) t = sampleTexture(p, m, 0, uv, minLinear);
      else {
        const bool lin = p.min >= 4; const float level = min(lod, float(p.mxl));
        if (p.min & 1) {
          const uint l = uint(floor(level));
          t = uint4(mix(float4(sampleTexture(p, m, l, uv, lin)), float4(sampleTexture(p, m, min(l + 1, p.mxl), uv, lin)), fract(level)));
        } else t = sampleTexture(p, m, uint(level + 0.5f), uv, lin);
      }
    }
    const uint4 c = color;
    if (function == 0) color.rgb = min(t.rgb * c.rgb >> 7, 255); else if (function == 1) color.rgb = t.rgb; else color.rgb = min((t.rgb * c.rgb >> 7) + c.a, 255);
    if (textureAlpha) color.a = function == 0 ? min(t.a * c.a >> 7, 255u) : function == 2 ? min(t.a + c.a, 255u) : t.a;
  }
  if (fogged) color.rgb = (color.rgb * fog + split(p.fog).rgb * (255 - fog)) >> 8;

  bool fbWrite = true, zWrite = !keepDepth, keepAlpha = false;
  if (alphaTest) {
    const uint r = p.test >> 4 & 255, a = color.a; bool ok = true;
    switch (p.test >> 1 & 7) { case 0: ok = false; break; case 1: break; case 2: ok = a < r; break; case 3: ok = a <= r; break; case 4: ok = a == r; break; case 5: ok = a >= r; break; case 6: ok = a > r; break; case 7: ok = a != r; break; }
    if (!ok) switch (p.test >> 12 & 3) { case 0: return keep; case 1: zWrite = false; break; case 2: fbWrite = false; break; case 3: zWrite = false; keepAlpha = true; break; }
  }
  const uint dst = oldC;
  if (destTest && !opaque && (dst >> 31) != (p.test >> 15 & 1)) return keep;
  HiResTarget o = keep;
  if (zWrite && testing) o.z = (oldZ & ~zmax) | z;
  if (!fbWrite) return o;

  int3 c = int3(color.rgb);
  if (blended && !(perPixel && color.a < 128)) {
    const int3 pick[3] = {c, int3(split(dst).rgb), int3(0)};
    const int a = p.bc == 0 ? int(color.a) : p.bc == 1 ? (opaque ? 128 : int(dst >> 24)) : int(p.fix);
    c = ((pick[p.ba] - pick[p.bb]) * a >> 7) + pick[p.bd];
  }
  if (dithered && narrowFrame) { const int d = int(p.dimx[(py >> 1) & 1] >> ((py & 1) * 16 + (px & 3) * 4) & 7); c += d >= 4 ? d - 8 : d; }
  const uint3 r = clamped ? uint3(clamp(c, 0, 255)) : uint3(c & 255);
  uint v = r.r | r.g << 8 | r.b << 16 | (color.a | (p.fba ? 128 : 0)) << 24;
  const uint mask = (masked ? p.fbmsk : 0) | (keepAlpha || opaque ? 0xFF000000 : 0);
  v = (v & ~mask) | (dst & mask);
  o.c = narrowFrame ? v & 0x80F8F8F8 : v;
  return o;
}

// GS memory to the high-resolution pair, repeating native pixels.
struct HiResSeed { uint c [[color(0)]]; uint z [[color(1)]]; };
vertex float4 hiresCover(uint id [[vertex_id]]) { return float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1); }
fragment HiResSeed hiresSeed(float4 at [[position]], constant HiResFrame& f [[buffer(0)]], constant HiResMap& m [[buffer(1)]], device const uint* w [[buffer(2)]],
                             device const ushort* h [[buffer(3)]]) {
  const uint x = uint(int(at.x) * f.numX / (f.denX * 16)), y = uint(int(at.y) * f.numY / (f.denY * 16));
  const uint ca = address(m.fpsm, m.fbp, m.fbw, x, y), za = address(m.zpsm, m.zbp, m.fbw, x, y);
  uint c;
  if (is16(m.fpsm)) { const uint v = h[ca]; c = wide(v, (v >> 15) << 7); } else c = w[ca];
  return {c, is16(m.zpsm) ? uint(h[za]) : w[za]};
}
kernel void hiresShow(texture2d<uint, access::read> from [[texture(0)]], texture2d<float, access::write> out [[texture(1)]], uint2 g [[thread_position_in_grid]]) {
  out.write(float4(float3(split(from.read(g).r).rgb) / 255, 1), g);
}
)";

class HiRes {
 public:
  struct Scissor { int x0, x1, y0, y1; bool operator==(const Scissor&) const = default; };  // native pixels, inclusive, as in SCISSOR
  static constexpr u32 kSlots = 3, kPrims = 16384;

  HiRes(id<MTLDevice> dev, u32 width, u32 height, u32 nativeWidth, u32 nativeHeight, bool centred = true) : dev_(dev) {
    if (!width || !height || width > 4096 || height > 4096 || !nativeWidth || !nativeHeight || nativeWidth > std::min(2048u, width) || nativeHeight > std::min(2048u, height))
      throw std::runtime_error("high-resolution target size");
    // Column i samples (i * num + off) / den sixteenths.
    auto rule = [&](u32 size, u32 native, int& num, int& den, int& off) {
      num = int(32 * native); den = int(2 * size); off = centred ? int(16 * native) - int(16 * size) : 0;
      const int g = std::gcd(std::gcd(num, den), off);
      num /= g; den /= g; off /= g;
    };
    auto frame = [&](u32 w, HiResFrame& f, u32& between) {
      f.width = w; f.height = height; f.left = int(width - w) / 2;
      rule(w, nativeWidth, f.numX, f.denX, f.offX); rule(height, nativeHeight, f.numY, f.denY, f.offY);
      between = f.offX % std::gcd(f.numX, 16 * f.denX) || f.offY % std::gcd(f.numY, 16 * f.denY) ? 1u << 27 : 0;
      f.scaleX = float(f.denX) / float(f.numX); f.scaleY = float(f.denY) / float(f.numY);
    };
    frame(width, f_, between_);
    const u32 television = height / 3 * 4;  // the columns of a 4:3 picture of this height, in the middle of a wider one
    frame(television >= nativeWidth ? std::min(width, television) : width, flat_, flatBetween_);

    NSError* err = nil;
    NSString* src = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n#define SURFACE_RENDERER 1\n%@\n%@\n%@\n%@", kShared, kShader, kHiResShared, kHiResShader];
    id<MTLLibrary> lib = [dev_ newLibraryWithSource:src options:nil error:&err]; need(lib, err, "high-resolution shaders");
    auto render = [&](NSString* v, id<MTLFunction> fragment, bool c = true, bool z = true, bool pair = true) {
      MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
      d.vertexFunction = [lib newFunctionWithName:v]; d.fragmentFunction = fragment;
      d.colorAttachments[0].pixelFormat = d.colorAttachments[1].pixelFormat = MTLPixelFormatR32Uint;
      if (!pair) d.colorAttachments[1].pixelFormat = MTLPixelFormatInvalid;
      if (!c) d.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
      if (!z) d.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
      NSError* e = nil;
      auto p = [dev_ newRenderPipelineStateWithDescriptor:d error:&e]; need(p, e, "high-resolution pipeline");
      return p;
    };
    lib_ = lib;
    id<MTLFunction> cover = [lib newFunctionWithName:@"hiresSeed"];
    seedColor_ = render(@"hiresCover", cover, true, false); seedDepth_ = render(@"hiresCover", cover, false, true);
    fetch_ = render(@"hiresCover", cover, true, true, false);
    decode_ = [dev_ newComputePipelineStateWithFunction:[lib newFunctionWithName:@"decodeIndexed"] error:&err]; need(decode_, err, "palette decoder");
    MTLTextureDescriptor* t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:256 height:256 mipmapped:NO];
    t.textureType = MTLTextureType2DArray; t.arrayLength = kPlanes; t.storageMode = MTLStorageModePrivate; t.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    colors_ = [dev_ newTextureWithDescriptor:t]; need(colors_, nil, "decoded colors");
    show_ = [dev_ newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hiresShow"] error:&err]; need(show_, err, "display pipeline");
    for (Slot& s : slot_) {
      auto buffer = [&](size_t n) { id<MTLBuffer> b = [dev_ newBufferWithLength:n options:MTLResourceStorageModeShared]; need(b, nil, "buffer"); return b; };
      s.prims = buffer(kPrims * sizeof(Prim)); s.setups = buffer(kPrims * sizeof(HiResSetup)); s.index = buffer(kPrims * 6 * 4);
    }
  }

  // Another texture of the same kind, and the pair the next calls draw to. Surfaces may share their depth.
  id<MTLTexture> surface() {
    MTLTextureDescriptor* t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:f_.width height:f_.height mipmapped:NO];
    t.storageMode = MTLStorageModePrivate; t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> s = [dev_ newTextureWithDescriptor:t]; need(s, nil, "surface");
    return s;
  }
  void target(id<MTLTexture> color, id<MTLTexture> depth) { color_ = color; depth_ = depth; }
  // Native rectangles that are newer in GS memory and have to be fetched before drawing.
  struct Stale { HiResMap map; std::vector<Scissor> color, depth; };
  u32 room() const { return kPrims - nPrim_; }
  bool full() const { return nPrim_ == kPrims; }
  bool empty() const { return runs_.empty(); }

  // Starts writing into one of the buffer sets. The GPU must have finished the command buffer that used this set before.
  // `palettes` is what Prim::clut will index, filled in before each `add`.
  void begin(u32 slot, const u32* palettes) { at_ = slot % kSlots; nPrim_ = nIndex_ = 0; runs_.clear(); palettes_ = palettes; lastClut_ = ~0u; }

  static u64 state(const Prim& p) {
    const bool filter = p.min == 1 || p.min >= 4, mips = p.min >= 2 && p.mxl, ztest = p.test >> 16 & 1, narrow = (p.fpsm & 7) == 2, opaque = (p.fpsm & 15) == 1;
    const u32 z = (p.zpsm & 7) == 2 ? 2 : (p.zpsm & 15) == 1;
    u64 s = u64(p.type == 3) | u64(p.type != 3 && p.iip) << 1 | p.fge << 2 | p.abe << 3 | (p.test & 1) << 5 | (p.test >> 14 & 1) << 6 | u64(p.skip >= 2) << 7 | u64(p.abe && p.pabe) << 8 |
            u64(p.fbmsk != 0) << 9 | u64(p.clampColor) << 10 | (ztest ? p.test >> 17 & 3 : 1) << 14 | p.zmsk << 16 | u64(p.dither && narrow) << 20 | u64(narrow) << 21 | u64(opaque) << 22 | u64(ztest) << 23 | u64(z) << 24;
    if (p.tme) s |= p.fst << 4 | u64(mips) << 11 | u64(!mips && filter == bool(p.mag)) << 12 | p.mag << 13 | p.tcc << 17 | u64(p.tfx) << 18;
    if (p.type == 2 && p.z[0] == p.z[1] && p.z[1] == p.z[2]) s |= 1u << 26;
    return s;
  }
  size_t pipelines() const { return draw_.size(); }
  static bool supported(const Prim& p, bool snapshot = false) {
    if (p.type != 2 && p.type != 3) return false;
    return !snapshot || (p.tme && p.wms != 3 && p.wmt != 3 && (p.tpsm == gs::C32 || p.tpsm == gs::C24 || p.tpsm == gs::C16 || p.tpsm == gs::C16S || p.tpsm == gs::T8H));
  }
  // Appends a primitive as Renderer::draw makes it, with triangles wound to a positive area and `clut` set. Its native box is not
  // used: a primitive that misses every native sample may still cover pixels here. With `snapshot` it reads the last drawing
  // `source`, a surface of the same scale, instead of GS memory. False when it cannot be drawn here; encode what was collected before drawing it some other way.
  // With `flat` it keeps 4:3 proportions, in the middle of a wider picture.
  bool add(const Prim& p, const Scissor& sc, bool snapshot = false, id<MTLTexture> source = nil, bool flat = false) {
    if (full() || !supported(p, snapshot)) return false;
    flat = flat && flat_.left;
    const HiResFrame& f = flat ? flat_ : f_;
    auto up = [](long long v, int den, int num) { v *= den; return int(v >= 0 ? (v + num - 1) / num : -(-v / num)); };  // first sample at or after v
    const int n = p.type == 3 ? 2 : 3;
    const auto [xa, xb] = std::minmax_element(p.x, p.x + n); const auto [ya, yb] = std::minmax_element(p.y, p.y + n);
    const int cx0 = std::max(0, up(sc.x0 * 16ll, f.denX, f.numX)), cx1 = std::min(int(f.width), up((sc.x1 + 1) * 16ll, f.denX, f.numX));
    const int cy0 = std::max(0, up(sc.y0 * 16ll, f.denY, f.numY)), cy1 = std::min(int(f.height), up((sc.y1 + 1) * 16ll, f.denY, f.numY));
    // Sprites have exact boxes. For triangles, one pixel of slack; the hardware decides.
    auto sample = [&](int v, int den, int num, int off) { return p.type == 3 ? up(v, den, num) : int(std::floor((double(v) * den - off) / num)); };
    const int more = p.type == 3 ? 0 : 1;
    const int x0 = std::max(cx0, sample(*xa, f.denX, f.numX, f.offX)), x1 = std::min(cx1, sample(*xb, f.denX, f.numX, f.offX) + more);
    const int y0 = std::max(cy0, sample(*ya, f.denY, f.numY, f.offY)), y1 = std::min(cy1, sample(*yb, f.denY, f.numY, f.offY) + more);
    if (x0 >= x1 || y0 >= y1) return true;

    Slot& s = slot_[at_];
    HiResSetup& o = static_cast<HiResSetup*>(s.setups.contents)[nPrim_];
    if (p.type == 2) { if (!setup(p, f, o)) return true; }
    else { o.box[0] = x0; o.box[1] = x1; o.box[2] = y0; o.box[3] = y1; }
    static_cast<Prim*>(s.prims.contents)[nPrim_] = p;
    u32 path = snapshot ? Snapshot : !p.tme ? 1 : p.tpsm == gs::T8 || p.tpsm == gs::T4 ? 2 : p.tpsm == gs::C32 ? 4 : p.tpsm == gs::C16 ? 5 : 0;
    // Repeating, clamped or region-clamped textures of up to 256 texels a side whose filter is linear at every level of detail.
    auto fits = [](u32 mode, u32 log, u32 low, u32 high) { return mode == 2 ? low <= high && high < 256 : mode < 2 && log <= 8; };
    if (path == 2 && p.type == 2 && p.mag && p.min == 1 && !p.mxl && fits(p.wms, p.tw, p.minu, p.maxu) && fits(p.wmt, p.th, p.minv, p.maxv)) {
      const int j = plane(p);
      if (j >= 0) {
        Prim& q = static_cast<Prim*>(s.prims.contents)[nPrim_];
        q.clut = u32(j); path = 7;
        // The shader clamps to these limits only; out of reach, they leave the repeating to the sampler.
        auto limit = [](u32 mode, u32 log, u32& low, u32& high) { if (!mode) { low = 1u << 31; high = ~low; } else if (mode == 1) { low = 0; high = (1u << log) - 1; } };
        limit(p.wms, p.tw, q.minu, q.maxu); limit(p.wmt, p.th, q.minv, q.maxv);
      }
    }
    const u64 indexed = path == 2 && p.type == 2 ? 1 | u32(p.tpsm == gs::T8) << 1 | (p.wms & 3) << 2 | (p.wmt & 3) << 4 : 0;
    const u64 kind = indexed << 40 | u64(path) << 32 | state(p) | (p.type == 2 ? flat ? flatBetween_ : between_ : 0) | (flat ? 1u << 28 : 0);
    const MTLScissorRect clip{NSUInteger(cx0 + f.left), NSUInteger(cy0), NSUInteger(cx1 - cx0), NSUInteger(cy1 - cy0)};
    if (runs_.empty() || runs_.back().kind != kind || runs_.back().source != source || runs_.back().flat != flat || std::memcmp(&runs_.back().clip, &clip, sizeof clip)) runs_.push_back({kind, clip, nIndex_, 0, source, flat});
    u32* index = static_cast<u32*>(s.index.contents) + nIndex_;
    const u32 base = nPrim_++ * 4;
    if (p.type == 2) for (u32 k = 0; k < 3; k++) index[k] = base + k;
    else { static constexpr u32 quad[] = {0, 1, 2, 2, 1, 3}; for (u32 k = 0; k < 6; k++) index[k] = base + quad[k]; }
    const u32 count = p.type == 2 ? 3 : 6;
    nIndex_ += count; runs_.back().count += count;
    return true;
  }

  // Draws what was added since the last call, in one render pass on top of the current contents. `palettes` is what Prim::clut indexes.
  // `shiftU` and `shiftV` are texels taken off the coordinates of unfiltered snapshot reads: 0.5 where a game addresses texel centres.
  void encode(id<MTLCommandBuffer> cb, id<MTLBuffer> vram, id<MTLTexture> indices, id<MTLBuffer> palettes, float shiftU = 0, float shiftV = 0, const Stale* stale = nullptr) {
    if (runs_.empty()) return;
    if (!decodes_.empty()) {
      id<MTLComputeCommandEncoder> decode = [cb computeCommandEncoder];
      [decode setComputePipelineState:decode_]; [decode setBuffer:vram offset:0 atIndex:1]; [decode setBuffer:palettes offset:0 atIndex:2]; [decode setTexture:colors_ atIndex:0];
      for (const Decode& d : decodes_) {
        [decode setBytes:&d.prim length:sizeof(Prim) atIndex:0]; [decode setBytes:&d.plane length:4 atIndex:3];
        [decode dispatchThreads:MTLSizeMake(256, 256, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      }
      [decode endEncoding];
      decodes_.clear();
    }
    pass_++;
    HiResFrame f = f_; f.shiftU = shiftU; f.shiftV = shiftV;
    id<MTLRenderCommandEncoder> e = pass(cb, MTLLoadActionLoad);
    const Slot& s = slot_[at_];
    if (stale) {
      [e setFragmentBytes:&f_ length:sizeof f_ atIndex:0]; [e setFragmentBytes:&stale->map length:sizeof stale->map atIndex:1];
      [e setFragmentBuffer:vram offset:0 atIndex:2]; [e setFragmentBuffer:vram offset:0 atIndex:3];
      for (bool depth : {false, true}) for (const Scissor& r : depth ? stale->depth : stale->color) {
        [e setRenderPipelineState:depth ? seedDepth_ : seedColor_]; [e setScissorRect:cells(r)];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      }
    }
    [e setViewport:MTLViewport{0, 0, 4096, 4096, 0, 1}];
    [e setVertexBuffer:s.prims offset:0 atIndex:0]; [e setVertexBuffer:s.setups offset:0 atIndex:1]; [e setVertexBytes:&f length:sizeof f atIndex:2];
    [e setFragmentBuffer:s.prims offset:0 atIndex:0];
    for (NSUInteger i = 1; i <= 3; i++) [e setFragmentBuffer:vram offset:0 atIndex:i];
    [e setFragmentBuffer:palettes offset:0 atIndex:5]; [e setFragmentBytes:&f length:sizeof f atIndex:6]; [e setFragmentBuffer:s.setups offset:0 atIndex:7];
    [e setFragmentTexture:indices atIndex:0]; [e setFragmentTexture:colors_ atIndex:2];
    u64 kind = ~0ull; bool flat = false;
    for (const Run& r : runs_) {
      if (r.flat != flat) {
        flat = r.flat;
        HiResFrame g = flat ? flat_ : f_; g.shiftU = shiftU; g.shiftV = shiftV;
        [e setVertexBytes:&g length:sizeof g atIndex:2]; [e setFragmentBytes:&g length:sizeof g atIndex:6];
      }
      if (r.kind != kind) [e setRenderPipelineState:pipeline(kind = r.kind)];
      if (pathOf(r.kind) == Snapshot) [e setFragmentTexture:r.source atIndex:1];
      [e setScissorRect:r.clip];
      [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:r.count indexType:MTLIndexTypeUInt32 indexBuffer:s.index indexBufferOffset:r.first * 4];
    }
    [e endEncoding];
    runs_.clear();
  }

  // Rectangles of one surface from GS memory.
  void fetch(id<MTLCommandBuffer> cb, id<MTLBuffer> vram, id<MTLTexture> color, const HiResMap& m, const std::vector<Scissor>& rects) {
    MTLRenderPassDescriptor* d = [MTLRenderPassDescriptor renderPassDescriptor];
    d.colorAttachments[0].texture = color; d.colorAttachments[0].loadAction = MTLLoadActionLoad; d.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:d];
    [e setRenderPipelineState:fetch_];
    [e setFragmentBytes:&f_ length:sizeof f_ atIndex:0]; [e setFragmentBytes:&m length:sizeof m atIndex:1]; [e setFragmentBuffer:vram offset:0 atIndex:2]; [e setFragmentBuffer:vram offset:0 atIndex:3];
    for (const Scissor& r : rects) { [e setScissorRect:cells(r)]; [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; }
    [e endEncoding];
  }
  void show(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> out) {
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:show_]; [e setTexture:from atIndex:0]; [e setTexture:out atIndex:1];
    [e dispatchThreads:MTLSizeMake(f_.width, f_.height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [e endEncoding];
  }

  // GS memory changed in these pages. Decodes a collected pass still waits for are made regardless.
  void changed(const std::bitset<512>& pages) { for (Plane& q : planes_) if (q.live && (q.pages & pages).any()) q.live = false; }

 private:
  // Decoded textures, kept until their memory changes or the least recently used one makes room.
  static constexpr size_t kPlanes = 64;
  struct Plane { u64 key = 0, pass = 0; bool live = false; std::bitset<512> pages; u32 colors[256]; };
  struct Decode { Prim prim; u32 plane; };
  std::vector<Plane> planes_ = std::vector<Plane>(kPlanes);
  std::vector<Decode> decodes_;
  const u32* palettes_ = nullptr;
  u64 pass_ = 1, lastKey_ = 0;
  u32 lastClut_ = ~0u; size_t last_ = 0;
  // Slice with the texture of `p`, or -1 when it has to be read the general way. Decodes at first use whatever the primitive's size:
  // waiting for enough pixels to pay for it splits the draws between two pipelines, which costs more.
  int plane(const Prim& p) {
    const u32 tw = p.wms == 2 ? 8 : p.tw, th = p.wmt == 2 ? 8 : p.th;
    const u64 key = p.tbp[0] | u64(p.tbw[0]) << 14 | u64(p.tpsm) << 20 | u64(tw) << 26 | u64(th) << 30;
    if (!planes_[last_].live || key != lastKey_ || p.clut != lastClut_) {
      const u32* colors = palettes_ + p.clut; const size_t bytes = (p.tpsm == gs::T8 ? 256 : 16) * 4;
      size_t at = kPlanes, old = kPlanes;
      for (size_t j = 0; j < kPlanes; j++) {
        const Plane& q = planes_[j];
        if (q.live && q.key == key && !std::memcmp(q.colors, colors, bytes)) { at = j; break; }
        if (q.pass != pass_ && (old == kPlanes || (q.live ? q.pass : 0) < (planes_[old].live ? planes_[old].pass : 0))) old = j;
      }
      if (at == kPlanes) {
        if (old == kPlanes) return -1;  // every slice belongs to this pass
        Plane& q = planes_[at = old];
        q.key = key; q.live = true; q.pages.reset();
        decodes_.push_back({p, u32(at)}); decodes_.back().prim.tw = tw; decodes_.back().prim.th = th;
        std::memcpy(q.colors, colors, bytes);
        const u32 ys = p.tpsm == gs::T8 ? 6 : 7;
        for (u32 y = 0; y <= ((1u << th) - 1) >> ys; y++) for (u32 x = 0; x <= ((1u << tw) - 1) >> 7; x++) {
          const u32 i = (p.tbp[0] >> 5) + y * (p.tbw[0] >> 1) + x;
          q.pages.set(i & 511); if (p.tbp[0] & 31) q.pages.set((i + 1) & 511);
        }
      }
      last_ = at; lastKey_ = key; lastClut_ = p.clut;
    }
    planes_[last_].pass = pass_;
    return int(last_);
  }
  id<MTLComputePipelineState> decode_;
  id<MTLTexture> colors_;
  static constexpr u32 Snapshot = 6;
  struct Slot { id<MTLBuffer> prims, setups, index; };
  struct Run { u64 kind; MTLScissorRect clip; u32 first, count; id<MTLTexture> source; bool flat; };
  id<MTLDevice> dev_;
  id<MTLLibrary> lib_;
  std::map<u64, id<MTLRenderPipelineState>> draw_;
  id<MTLRenderPipelineState> seedColor_, seedDepth_, fetch_;
  id<MTLComputePipelineState> show_;
  id<MTLTexture> color_, depth_;
  u32 between_ = 0, flatBetween_ = 0;
  HiResFrame f_{}, flat_{};
  Slot slot_[kSlots];
  std::vector<Run> runs_;
  u32 at_ = 0, nPrim_ = 0, nIndex_ = 0;

  static u32 pathOf(u64 kind) { return u32(kind >> 32) & 255; }
  // Made when a state first occurs, which takes milliseconds.
  id<MTLRenderPipelineState> pipeline(u64 kind) {
    auto& p = draw_[kind];
    if (p) return p;
    const bool snap = pathOf(kind) == Snapshot, count = false; const u32 path = snap ? 0 : pathOf(kind), state = u32(kind), indexed = u32(kind >> 40);
    MTLFunctionConstantValues* c = [MTLFunctionConstantValues new]; NSError* err = nil;
    [c setConstantValue:&count type:MTLDataTypeBool atIndex:0]; [c setConstantValue:&path type:MTLDataTypeUInt atIndex:1];
    [c setConstantValue:&snap type:MTLDataTypeBool atIndex:2]; [c setConstantValue:&state type:MTLDataTypeUInt atIndex:3];
    [c setConstantValue:&indexed type:MTLDataTypeUInt atIndex:4];
    MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib_ newFunctionWithName:@"hiresVertex"]; d.fragmentFunction = [lib_ newFunctionWithName:@"hiresFragment" constantValues:c error:&err];
    need(d.fragmentFunction, err, "high-resolution fragment function");
    d.colorAttachments[0].pixelFormat = d.colorAttachments[1].pixelFormat = MTLPixelFormatR32Uint;
    p = [dev_ newRenderPipelineStateWithDescriptor:d error:&err]; need(p, err, "high-resolution pipeline");
    return p;
  }
  MTLScissorRect cells(const Scissor& r) const {
    auto up = [](int v, u32 size, int den, int num) { return std::min(u32((int64_t(v) * 16 * den + num - 1) / num), size); };
    const u32 x0 = up(r.x0, f_.width, f_.denX, f_.numX), x1 = up(r.x1 + 1, f_.width, f_.denX, f_.numX), y0 = up(r.y0, f_.height, f_.denY, f_.numY), y1 = up(r.y1 + 1, f_.height, f_.denY, f_.numY);
    return {x0, y0, x1 - x0, y1 - y0};
  }
  id<MTLRenderCommandEncoder> pass(id<MTLCommandBuffer> cb, MTLLoadAction load) {
    MTLRenderPassDescriptor* d = [MTLRenderPassDescriptor renderPassDescriptor];
    d.colorAttachments[0].texture = color_; d.colorAttachments[1].texture = depth_;
    for (u32 i = 0; i < 2; i++) { d.colorAttachments[i].loadAction = load; d.colorAttachments[i].storeAction = MTLStoreActionStore; }
    return [cb renderCommandEncoderWithDescriptor:d];
  }
  // Edge functions and depth as planes over the pixel grid. The edges are exact integers, scaled by both denominators.
  static bool setup(const Prim& p, const HiResFrame& f, HiResSetup& o) {
    using Wide = __int128;
    const int64_t ax = p.x[0] - p.x[2], ay = p.y[0] - p.y[2], bx = p.x[1] - p.x[0], by = p.y[1] - p.y[0], area = ax * by - ay * bx;
    if (area <= 0) return false;
    const int64_t kx = int64_t(f.numX) * f.denY, ky = int64_t(f.numY) * f.denX, k = int64_t(f.denX) * f.denY;
    const int64_t sx = (f.offX - int64_t(p.x[0]) * f.denX) * f.denY, sy = (f.offY - int64_t(p.y[0]) * f.denY) * f.denX;  // from the first corner to pixel (0, 0)
    o.e1[0] = -ay * kx; o.e1[1] = ax * ky; o.e1[2] = ax * sy - ay * sx;
    o.e2[0] = -by * kx; o.e2[1] = bx * ky; o.e2[2] = bx * sy - by * sx;
    o.area = area * k;
    const int64_t d1 = int64_t(p.z[1]) - p.z[0], d2 = int64_t(p.z[2]) - p.z[0];
    if (!d1 && !d2) { o.z[0] = o.z[1] = o.z[2] = 0; return true; }
    const int64_t gx = -ay * d1 - by * d2, gy = ax * d1 + bx * d2;
    auto fixed = [](Wide n, Wide d) { n <<= 30; return int64_t((n + (n >= 0 ? d / 2 : -d / 2)) / d); };
    o.z[0] = fixed(Wide(gx) * f.numX, Wide(area) * f.denX);
    o.z[1] = fixed(Wide(gy) * f.numY, Wide(area) * f.denY);
    o.z[2] = fixed(Wide(gx) * sx + Wide(gy) * sy, Wide(area) * k);
    return true;
  }
};
