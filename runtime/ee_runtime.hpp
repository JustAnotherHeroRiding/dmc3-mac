// Emotion Engine machine state and helpers, shared by generated code and the reference interpreter.
#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace ee {
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
using s8 = int8_t; using s16 = int16_t; using s32 = int32_t; using s64 = int64_t;

union Q { u64 d[2]; u32 w[4]; u16 h[8]; u8 b[16]; };

enum class Stop : u32 { None, Budget, Returned, Undiscovered, Unsupported, Syscall, Fault, Break, Rpc };
inline const char* stopName(Stop s) {
  static const char* n[] = {"none", "block budget reached", "returned to caller", "undiscovered jump target",
                            "unsupported instruction", "unimplemented syscall", "memory fault", "break", "unimplemented IOP service call"};
  return n[u32(s)];
}

constexpr u32 kRam = 32u << 20, kSpad = 16u << 10, kSentinel = 0xDEAD0000u;
constexpr u64 mix(u64 h, u64 v) { h ^= v; h *= 0x9E3779B97F4A7C15ull; return h ^ (h >> 29); }
constexpr u64 sx(u32 v) { return u64(s64(s32(v))); }

// Kernel and device model (src/kernel.hpp). Out of line so that changing it does not rebuild generated code.
struct Ctx;
void eeSyscall(Ctx&, u32 at);      // leaves c.pc at the next instruction to run, which may be another thread or a guest handler
bool eeEvent(Ctx&);                // due timers and interrupts; true when c.pc was redirected
u64 eeMmioRead(Ctx&, u32 a, u32 size);
void eeMmioWrite(Ctx&, u32 a, u64 v, u32 size);

struct Ctx {
  Q r[32]{};
  u64 hi[2]{}, lo[2]{};
  u32 f[32]{}, acc = 0, fcr31 = 0x01000001, sa = 0, pc = 0;
  u32 cop0[32]{}, tlb[48][4]{};
  Q vf[32]{};
  u32 vi[32]{};  // 18 = clip flags, 22 = Q; VU0 MAC/status flags are not modelled
  Q vacc{};
  std::shared_ptr<void> os;  // ee::Kernel
  bool verbose = false;
  u64 nextEvent = ~0ull, skipped = 0;  // block count of the next event; idle cycles skipped
  u64 cycles() const { return blocks * 8 + skipped; }  // assumed average block cost, not a timing model
  std::unique_ptr<u8[]> ram{new u8[kRam]()}, spad{new u8[kSpad]()};

  Stop stop = Stop::None;
  u32 stopPc = 0, stopInfo = 0;
  s64 budget = 1'000'000;
  u64 blocks = 0, mmio = 0, syscalls = 0, writeHash = 0;
  bool tracing = false;
  std::vector<u64> trace;

  Ctx() { vf[0].w[3] = 0x3F800000; }

  void halt(Stop s, u32 at, u32 info = 0) {
    if (stop == Stop::None) { stop = s; stopPc = at; stopInfo = info; }
  }
  u64 stateHash() const {
    u64 h = mix(1, writeHash);
    for (auto& q : r) { h = mix(h, q.d[0]); h = mix(h, q.d[1]); }
    for (int i = 0; i < 2; i++) { h = mix(h, hi[i]); h = mix(h, lo[i]); }
    for (u32 v : f) h = mix(h, v);
    for (auto& q : vf) { h = mix(h, q.d[0]); h = mix(h, q.d[1]); }
    for (u32 v : vi) h = mix(h, v);
    h = mix(mix(h, vacc.d[0]), vacc.d[1]);
    return mix(mix(mix(h, acc), fcr31), sa);
  }
  // Called at every basic block leader. False means execution must unwind.
  bool block(u32 at) {
    if (stop != Stop::None) return false;
    if (budget-- <= 0) { halt(Stop::Budget, at); return false; }
    blocks++;
    if (blocks >= nextEvent) [[unlikely]] { pc = at; if (eeEvent(*this)) return false; }
    if (tracing) trace.push_back(mix(stateHash(), at));
    return true;
  }

  u8* map(u32 a, u32 n) {
    if ((a >> 28) == 7) return (a & 0x0FFFFFFF) + n <= kSpad ? &spad[a & 0x3FFF] : nullptr;
    u32 p = a & 0x1FFFFFFF;
    return p + n <= kRam ? &ram[p] : nullptr;
  }
  static bool isMmio(u32 a) { u32 p = a & 0x1FFFFFFF; return p >= 0x10000000 && p < 0x14000000; }
  template <class T> T load(u32 a) {
    T v{};
    if (a & (sizeof(T) - 1)) { halt(Stop::Fault, a, 1); return v; }
    if (u8* p = map(a, sizeof(T))) std::memcpy(&v, p, sizeof(T));
    else if (isMmio(a)) { mmio++; u64 x = eeMmioRead(*this, a, sizeof(T)); std::memcpy(&v, &x, sizeof(T)); }
    else halt(Stop::Fault, a, 2);
    return v;
  }
  template <class T> void store(u32 a, T v) {
    if (a & (sizeof(T) - 1)) { halt(Stop::Fault, a, 3); return; }
    if (u8* p = map(a, sizeof(T))) std::memcpy(p, &v, sizeof(T));
    else if (isMmio(a)) { mmio++; u64 x = 0; std::memcpy(&x, &v, sizeof(T)); eeMmioWrite(*this, a, x, sizeof(T)); }
    else { halt(Stop::Fault, a, 4); return; }
    if (tracing) {
      u64 t = 0;
      std::memcpy(&t, &v, sizeof(T));
      writeHash = mix(mix(writeHash, a), t);
    }
  }
};

using Fn = void (*)(Ctx&);

inline void lwl(Ctx& c, u32 rt, u32 a) {
  u32 m = (a & 3) * 8, w = c.load<u32>(a & ~3u);
  if (rt) c.r[rt].d[0] = sx((c.r[rt].w[0] & (0x00FFFFFFu >> m)) | (w << (24 - m)));
}
inline void lwr(Ctx& c, u32 rt, u32 a) {
  u32 m = (a & 3) * 8, w = c.load<u32>(a & ~3u);
  if (!rt) return;
  if (!m) c.r[rt].d[0] = sx(w);
  else c.r[rt].w[0] = (c.r[rt].w[0] & (0xFFFFFF00u << (24 - m))) | (w >> m);
}
inline void ldl(Ctx& c, u32 rt, u32 a) {
  u32 m = (a & 7) * 8; u64 v = c.load<u64>(a & ~7u);
  if (rt) c.r[rt].d[0] = (c.r[rt].d[0] & (0x00FFFFFFFFFFFFFFull >> m)) | (v << (56 - m));
}
inline void ldr(Ctx& c, u32 rt, u32 a) {
  u32 m = (a & 7) * 8; u64 v = c.load<u64>(a & ~7u);
  if (rt) c.r[rt].d[0] = m ? (c.r[rt].d[0] & (0xFFFFFFFFFFFFFF00ull << (56 - m))) | (v >> m) : v;
}
inline void swl(Ctx& c, u32 rt, u32 a) {
  u32 m = (a & 3) * 8, p = a & ~3u;
  c.store<u32>(p, (c.load<u32>(p) & (0xFFFFFF00u << m)) | (c.r[rt].w[0] >> (24 - m)));
}
inline void swr(Ctx& c, u32 rt, u32 a) {
  u32 m = (a & 3) * 8, p = a & ~3u;
  c.store<u32>(p, (c.load<u32>(p) & (0x00FFFFFFu >> (24 - m))) | (c.r[rt].w[0] << m));
}
inline void sdl(Ctx& c, u32 rt, u32 a) {
  u32 m = (a & 7) * 8, p = a & ~7u;
  c.store<u64>(p, (c.load<u64>(p) & (0xFFFFFFFFFFFFFF00ull << m)) | (c.r[rt].d[0] >> (56 - m)));
}
inline void sdr(Ctx& c, u32 rt, u32 a) {
  u32 m = (a & 7) * 8, p = a & ~7u;
  c.store<u64>(p, (c.load<u64>(p) & (0x00FFFFFFFFFFFFFFull >> (56 - m))) | (c.r[rt].d[0] << m));
}
inline void lq(Ctx& c, Q& dst, u32 a, bool keep) {
  Q v; a &= ~15u;
  v.d[0] = c.load<u64>(a); v.d[1] = c.load<u64>(a + 8);
  if (keep) dst = v;
}
inline void sq(Ctx& c, const Q& v, u32 a) {
  a &= ~15u;
  c.store<u64>(a, v.d[0]); c.store<u64>(a + 8, v.d[1]);
}

// Multiply/divide; p selects pipeline 0 or 1. The R5900 also writes LO to rd.
inline void setHiLo(Ctx& c, int p, u32 rd, u64 v) {
  c.lo[p] = sx(u32(v)); c.hi[p] = sx(u32(v >> 32));
  if (rd) c.r[rd].d[0] = c.lo[p];
}
inline u64 mulS(u32 a, u32 b) { return u64(s64(s32(a)) * s32(b)); }
inline u64 mulU(u32 a, u32 b) { return u64(a) * b; }
inline u64 accum(Ctx& c, int p) { return (c.hi[p] << 32) | u32(c.lo[p]); }
inline void divS(Ctx& c, int p, u32 a, u32 b) {
  if (a == 0x80000000u && b == 0xFFFFFFFFu) { c.lo[p] = sx(a); c.hi[p] = 0; }
  else if (!b) { c.lo[p] = s32(a) < 0 ? 1 : ~0ull; c.hi[p] = sx(a); }
  else { c.lo[p] = sx(u32(s32(a) / s32(b))); c.hi[p] = sx(u32(s32(a) % s32(b))); }
}
inline void divU(Ctx& c, int p, u32 a, u32 b) {
  c.lo[p] = b ? sx(a / b) : ~0ull; c.hi[p] = sx(b ? a % b : a);
}

// EE floats have no NaN, infinity or denormals. Hosts must run with round-toward-zero.
inline float fin(u32 v) {
  u32 e = (v >> 23) & 255;
  if (!e) v &= 0x80000000u; else if (e == 255) v = (v & 0x80000000u) | 0x7F7FFFFFu;
  return std::bit_cast<float>(v);
}
inline u32 fout(float x) {
  u32 v = std::bit_cast<u32>(x), e = (v >> 23) & 255;
  if (!e) return v & 0x80000000u;
  return e == 255 ? (v & 0x80000000u) | 0x7F7FFFFFu : v;
}
inline u32 fadd(u32 a, u32 b) { return fout(fin(a) + fin(b)); }
inline u32 fsub(u32 a, u32 b) { return fout(fin(a) - fin(b)); }
inline u32 fmul(u32 a, u32 b) { return fout(fin(a) * fin(b)); }
inline u32 fdiv(u32 a, u32 b) {
  return fin(b) == 0 ? (((a ^ b) & 0x80000000u) | 0x7F7FFFFFu) : fout(fin(a) / fin(b));
}
inline u32 fsqrt(u32 a) { return fout(std::sqrt(std::fabs(fin(a)))); }
inline u32 frsqrt(u32 a, u32 b) { return fdiv(a, fsqrt(b)); }
inline u32 fcvtw(u32 a) {
  float x = fin(a);
  return x >= 2147483648.f ? 0x7FFFFFFFu : x < -2147483648.f ? 0x80000000u : u32(s32(x));
}
inline u32 fcvts(u32 a) { return fout(float(s32(a))); }
inline void fcond(Ctx& c, bool v) { c.fcr31 = v ? c.fcr31 | 0x800000u : c.fcr31 & ~0x800000u; }

template <class F> Q lanesW(const Q& a, const Q& b, F f) { Q o; for (int i = 0; i < 4; i++) o.w[i] = f(a.w[i], b.w[i]); return o; }
template <class F> Q lanesH(const Q& a, const Q& b, F f) { Q o; for (int i = 0; i < 8; i++) o.h[i] = u16(f(a.h[i], b.h[i])); return o; }
template <class F> Q lanesB(const Q& a, const Q& b, F f) { Q o; for (int i = 0; i < 16; i++) o.b[i] = u8(f(a.b[i], b.b[i])); return o; }
inline Q qfsrv(const Q& s, const Q& t, u32 sa) {
  u8 v[32]; Q o;
  std::memcpy(v, &t, 16); std::memcpy(v + 16, &s, 16); std::memcpy(&o, v + (sa & 15), 16);
  return o;
}
inline u64 plzcw(u64 v) {
  auto n = [](u32 x) { return u32(std::countl_zero(s32(x) < 0 ? ~x : x) - 1); };
  return u64(n(u32(v >> 32))) << 32 | n(u32(v));
}
inline u32 satw(s64 v) { return v > 0x7FFFFFFF ? 0x7FFFFFFFu : v < -0x80000000ll ? 0x80000000u : u32(v); }
inline Q prot3w(const Q& t) { Q o; o.w[0] = t.w[1]; o.w[1] = t.w[2]; o.w[2] = t.w[0]; o.w[3] = t.w[3]; return o; }
inline Q ppacb(const Q& s, const Q& t) { Q o; for (int k = 0; k < 8; k++) { o.b[k] = t.b[k * 2]; o.b[k + 8] = s.b[k * 2]; } return o; }
inline Q pextub(const Q& s, const Q& t) { Q o; for (int k = 0; k < 8; k++) { o.b[k * 2] = t.b[k + 8]; o.b[k * 2 + 1] = s.b[k + 8]; } return o; }

// VU0 macro mode. Extended opcodes (fn >= 60) are numbered 64 + index.
constexpr u32 vu0Index(u32 raw) { u32 fn = raw & 63; return fn < 60 ? fn : 64 + ((fn & 3) | (raw >> 4 & 0x7C)); }
constexpr bool vu0Known(u32 raw) {
  u32 n = vu0Index(raw);
  if (n < 64) return n <= 28 || n == 32 || (n >= 40 && n <= 47);
  n -= 64;
  return (n < 32 && n != 30) || (n >= 40 && n <= 49 && n != 43) || (n >= 56 && n <= 59);
}
inline __attribute__((always_inline)) bool vu0(Ctx& c, u32 raw) {
  if (!vu0Known(raw)) return false;
  const u32 n = vu0Index(raw), ft = raw >> 16 & 31, fs = raw >> 11 & 31, fd = raw >> 6 & 31, bc = raw & 3;
  const Q S = c.vf[fs], T = c.vf[ft], A = c.vacc;
  const u32 x = n - 64;
  if (n >= 64 && x >= 56) {
    u32 a = S.w[raw >> 21 & 3], b = T.w[raw >> 23 & 3];
    if (x == 56) c.vi[22] = fdiv(a, b); else if (x == 57) c.vi[22] = fsqrt(b); else if (x == 58) c.vi[22] = frsqrt(a, b);
    return true;
  }
  if (n >= 64 && x == 47) return true;
  if (n >= 64 && x == 31) {  // VCLIP
    float w = std::fabs(fin(T.w[3])); u32 f = 0;
    for (int k = 0; k < 3; k++) { float v = fin(S.w[k]); f |= u32(v > w) << (2 * k) | u32(v < -w) << (2 * k + 1); }
    c.vi[18] = (c.vi[18] << 6 | f) & 0xFFFFFF;
    return true;
  }
  static constexpr u32 scale[4] = {0x3F800000, 0x41800000, 0x45800000, 0x47000000};  // 1, 16, 4096, 32768
  Q o{};
  for (u32 k = 0; k < 4; k++) {
    const u32 s = S.w[k], a = A.w[k], y = (k + 1) % 3, z = (k + 2) % 3;
    const bool cross = n == 46 || n == 64 + 46;
    const u32 p = cross ? (k < 3 ? S.w[y] : 0) : s;
    const bool q = n == 28 || n == 32 || n == 64 + 28;
    const u32 t = cross ? (k < 3 ? T.w[z] : 0) : q ? c.vi[22] : (n < 28 || (n >= 64 && x < 28)) ? T.w[bc] : T.w[k];
    u32 v = 0;
    if (n >= 64 && x >= 16 && x < 20) v = fdiv(fcvts(s), scale[bc]);
    else if (n >= 64 && x >= 20 && x < 24) v = fcvtw(fmul(s, scale[bc]));
    else if (n >= 64 && x == 29) v = s & 0x7FFFFFFF;
    else if (n >= 64 && x == 48) v = s;
    else if (n >= 64 && x == 49) v = S.w[(k + 1) & 3];
    else {
      enum { Add, Sub, Madd, Msub, Max, Min, Mul } op;
      const u32 m = n >= 64 ? x : n;
      if (m < 28) { static constexpr decltype(op) g[] = {Add, Sub, Madd, Msub, Max, Min, Mul}; op = g[m / 4]; }
      else if (m == 28) op = Mul;
      else if (m == 32) op = Add;
      else { static constexpr decltype(op) g[] = {Add, Madd, Mul, Max, Sub, Msub, Msub, Min}; op = g[m - 40]; }
      if (n == 64 + 46) op = Mul;
      switch (op) {
        case Add: v = fadd(p, t); break; case Sub: v = fsub(p, t); break; case Mul: v = fmul(p, t); break;
        case Madd: v = fadd(a, fmul(p, t)); break; case Msub: v = fsub(a, fmul(p, t)); break;
        case Max: v = fin(p) >= fin(t) ? p : t; break; case Min: v = fin(p) <= fin(t) ? p : t; break;
      }
    }
    o.w[k] = v;
  }
  const bool toFt = n >= 64 && ((x >= 16 && x < 24) || x == 29 || x >= 48), toAcc = n >= 64 && !toFt;
  const u32 dst = toFt ? ft : fd;
  if (!toAcc && !dst) return true;
  Q& out = toAcc ? c.vacc : c.vf[dst];
  for (u32 k = 0; k < 4; k++) if (raw >> (24 - k) & 1) out.w[k] = o.w[k];
  return true;
}

// TLB instructions keep the entries readable, but address mapping stays the fixed standard layout in Ctx::map.
constexpr bool tlbKnown(u32 raw) { u32 fn = raw & 63; return (raw >> 21 & 31) == 16 && (fn == 1 || fn == 2 || fn == 6 || fn == 8); }
inline bool tlbOp(Ctx& c, u32 raw) {
  if (!tlbKnown(raw)) return false;
  static constexpr u32 reg[4] = {5, 10, 2, 3};  // PageMask, EntryHi, EntryLo0, EntryLo1
  u32 fn = raw & 63, wired = c.cop0[6] % 48;
  if (fn == 8) {
    c.cop0[0] = 0x80000000u;
    for (u32 i = 0; i < 48; i++) if (((c.tlb[i][1] ^ c.cop0[10]) & ~(c.tlb[i][0] | 0x1FFFu)) == 0 && c.tlb[i][1]) { c.cop0[0] = i; break; }
    return true;
  }
  if (fn == 6) c.cop0[1] = c.cop0[1] <= wired ? 47 : c.cop0[1] - 1;
  u32* e = c.tlb[(fn == 6 ? c.cop0[1] : c.cop0[0]) % 48];
  for (int k = 0; k < 4; k++) (fn == 1 ? c.cop0[reg[k]] : e[k]) = fn == 1 ? e[k] : c.cop0[reg[k]];
  return true;
}
inline void eret(Ctx& c) {  // ERL selects ErrorEPC, otherwise EPC
  bool erl = c.cop0[12] & 4;
  c.pc = c.cop0[erl ? 30 : 14];
  c.cop0[12] &= erl ? ~4u : ~2u;
}
inline u32 mfc0(Ctx& c, u32 n) { return n == 9 ? u32(c.cycles()) + ++c.cop0[9] : c.cop0[n]; }

}  // namespace ee

// Provided by the generated module.
struct EeEntry { uint32_t pc; ee::Fn fn; };
extern const EeEntry ee_table[];
extern const uint32_t ee_table_size, ee_entry_pc;
extern const uint32_t ee_functions[];
extern const uint32_t ee_function_count;
ee::Fn ee_lookup(uint32_t pc);
