// Vector unit 1 and the VIF1 unpacker that feeds it, written from public descriptions of the instruction set.
// Flags, Q, P and vector results become visible with their documented latencies, because programs rely on them. A GIF kick is
// taken in full at the instruction that starts it. Shared by the native and the reference run, so their agreement says nothing
// about this file; `vu1Check` covers it with self-authored programs.
#pragma once
#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <utility>
#include <vector>

#include "ee_runtime.hpp"

namespace ee {
struct Vu1 {
  std::vector<u8> micro = std::vector<u8>(0x4000), data = std::vector<u8>(0x4000);
  Q vf[32]{}, acc{};
  u16 vi[16]{};
  u32 q = 0, p = 0, i = 0, rnd = 0x3F800000, mac = 0, status = 0, clip = 0, pc = 0, top = 0, itop = 0;
  // VIF1 side: double buffering, unpack modes and masks.
  u32 base = 0, offset = 0, tops = 0, itops = 0, dbf = 0, cl = 1, wl = 1, mode = 0, mask = 0, row[4]{}, col[4]{};
  u32 cycle = 0;
  u64 runs = 0, pairs = 0, kicks = 0;
  u32 badOp = 0, badPc = 0;  // first instruction that is not implemented, or a program that never ends

  struct Pending { u32 at, kind, value; };  // 0 MAC and status, 1 clip, 2 sticky status replacement
  Pending flags[32]; u32 head = 0, tail = 0;  // a ring: at most two enter per cycle and each stays for four
  u32 vfReady[32][4]{}, viReady[17]{}, qReady = 0, pReady = 0;
  u32 qNext = 0, pNext = 0, clipLast = 0;


  Vu1() { vf[0].w[3] = 0x3F800000; }

  u32 load(u32 qw, u32 k) const { u32 v; std::memcpy(&v, &data[(qw & 0x3FF) * 16 + k * 4], 4); return v; }
  void store(u32 qw, u32 k, u32 v) { std::memcpy(&data[(qw & 0x3FF) * 16 + k * 4], &v, 4); }

  // Four lanes at once of what `fin` and `fout` do to one value: no denormals, infinities or NaN.
  static uint32x4_t tame(uint32x4_t v) {
    const uint32x4_t size = vandq_u32(v, vdupq_n_u32(0x7FFFFFFF));
    const uint32x4_t kept = vandq_u32(vminq_u32(size, vdupq_n_u32(0x7F7FFFFF)), vcgeq_u32(size, vdupq_n_u32(0x00800000)));
    return vorrq_u32(kept, vandq_u32(v, vdupq_n_u32(0x80000000)));
  }
  static float32x4_t real(uint32x4_t v) { return vreinterpretq_f32_u32(tame(v)); }
  static uint32x4_t bitsOf(float32x4_t v) { return tame(vreinterpretq_u32_f32(v)); }
  static uint32x4_t lanes(u32 m) {  // all ones in the components of a field mask
    static constexpr u32 bit[4] = {1, 2, 4, 8};
    return vtstq_u32(vdupq_n_u32(m), vld1q_u32(bit));
  }

  // An instruction pair with everything known before it runs. Pairs are decoded again when their words change.
  enum Upper : u8 { Nop, Clip, Add, Sub, Madd, Msub, Mul, Max, Min, Itof, Ftoi, Abs, Bad };
  enum Source : u8 { All, Bc, UseQ, UseI, Cross };
  enum : u16 { MOVE = 64 + 48, MR32, LQI = 64 + 52, SQI, LQD, SQD, DIVQ = 64 + 56, SQRTQ, RSQRTQ, WAITQ, MTIR = 64 + 60, MFIR, ILWR, ISWR, RNEXT = 64 + 64, RGET, RINIT, RXOR,
               MFP = 64 + 100, XTOP = 64 + 104, XITOP, XGKICK = 64 + 108, ESADD = 64 + 112, ERSADD, ELENG, ERLENG, EATANXY = 64 + 116, EATANXZ, ESUM, ESQRT = 64 + 120, ERSQRT, ERCPR, WAITP,
               ESIN = 64 + 124, EATAN, EEXP, First = 192, Loi = First + 128, Idle };  // lower opcodes other than 0x40 are numbered First + opcode
  struct Pair {
    u32 lo = 0, up = 0; bool known = false;
    Upper f; Source src; u8 fs, ft, bc, ud, scale, write, out;  // write: 0 nothing, 1 vf[out], 2 the accumulator
    u8 need[4], mask[4], needI[2]; bool needQ, needP;           // registers that must have arrived; vi 16 is always there
    u16 op; u8 ld, lm, lt, ls, id, it, is, fsf, ftf, one;      // lm: components the upper half leaves to the lower one
    s32 imm; u32 to;
    u8 ends;                                                   // pairs until straight-line code ends: 2 for a branch, 1 for a kick
  };
  std::vector<Pair> pairsAt = std::vector<Pair>(0x800);

  // What a running program carries from pair to pair. `cycle` and `pc` go back to the members at kicks and at the end.
  struct Loop {
    u32 pc = 0, cycle = 0, steps = 0, target = 0;
    int oldReg = -1; u16 oldVal = 0;  // a branch does not see an integer ALU result of the pair just before it
    bool ending = false, delay = false;
    u64 before = 0;
  };
  struct Kicker { void* self; void (*call)(void*, u32); };
  enum Flow : u8 { Go, Done, Fault };
  static constexpr u32 kSteps = 4'000'000;

  // Straight-line code compiled ahead of time. It runs only where micro memory holds exactly its words; everything else is interpreted.
  struct Block { u32 at, count; const u32* words; Flow (*run)(Vu1&, Loop&, Kicker); };
  struct Blocks { const Block* list; u16 first[0x801]; };  // sorted by address
  struct Slot { u64 epoch = 0; const Block* hit = nullptr; };
  const Blocks* blocks = nullptr;
  std::vector<Slot> slots = std::vector<Slot>(0x800);
  u64 epoch = 1;  // Invalidate on microcode writes and block table changes.

  const Block* find(u32 at) {
    Slot& s = slots[at >> 3];
    if (s.epoch == epoch) return s.hit;
    s = {epoch, nullptr};
    for (u32 n = blocks->first[at >> 3]; n < blocks->first[(at >> 3) + 1]; n++)
      if (!std::memcmp(&micro[at], blocks->list[n].words, blocks->list[n].count * 8)) { s.hit = &blocks->list[n]; break; }
    return s.hit;
  }

  static constexpr void decode(Pair& d, u32 lo, u32 up, u32 at) {
    d = {}; d.lo = lo; d.up = up; d.known = true;
    // Field masks use bit k for component k.
    auto fields = [](u32 raw) { u32 v = raw >> 21 & 15; return u8((v >> 3 & 1) | (v >> 1 & 2) | (v << 1 & 4) | (v << 3 & 8)); };
    u32 needs = 0;
    auto needVf = [&](u32 r, u32 m) { if (r && m) { d.need[needs] = u8(r); d.mask[needs++] = u8(m); } };
    const u32 n = vu0Index(up), x = n - 64;
    d.ud = fields(up); d.ft = up >> 16 & 31; d.fs = up >> 11 & 31; d.bc = up & 3; d.scale = up & 3;
    if (n == 64 + 47) d.f = Nop;
    else if (n == 64 + 31) { d.f = Clip; needVf(d.fs, 7); needVf(d.ft, 8); }
    else {
      constexpr Upper byBc[] = {Add, Sub, Madd, Msub, Max, Min, Mul}, full[] = {Add, Madd, Mul, Max, Sub, Msub, Msub, Min}, half[] = {Add, Madd, Sub, Msub};
      const u32 m = n >= 64 ? x : n;
      d.f = Bad; d.src = All;
      if (n >= 64 && x >= 16 && x < 20) d.f = Itof;
      else if (n >= 64 && x >= 20 && x < 24) d.f = Ftoi;
      else if (n == 64 + 29) d.f = Abs;
      else if (m < 28) { d.f = byBc[m / 4]; d.src = Bc; }
      else if (m < 32) { constexpr Upper g[] = {Mul, Max, Mul, Min}; d.f = g[m - 28]; d.src = m == 28 ? UseQ : UseI; }
      else if (m < 40) { d.f = half[((m - 32) >> 2) * 2 + (m & 1)]; d.src = m & 2 ? UseI : UseQ; }
      else if (m < 48) d.f = m == 46 && n >= 64 ? Mul : full[m - 40];
      if (n >= 48 && n < 64) d.f = Bad;
      if (m == 46) d.src = Cross;
      needVf(d.fs, d.src == Cross ? 7 : d.ud);
      if (d.src == Bc) needVf(d.ft, 1u << d.bc); else if (d.src == Cross) needVf(d.ft, 7); else if (d.src == All && m >= 40) needVf(d.ft, d.ud);
      d.out = d.f == Itof || d.f == Ftoi || d.f == Abs ? d.ft : up >> 6 & 31;
      d.write = n >= 64 && (x < 16 || (x >= 24 && x != 29)) ? 2 : d.out ? 1 : 0;
      if (!d.ud) d.write = 0;
    }
    d.needI[0] = d.needI[1] = 16;
    if (up >> 31) { d.op = Loi; return; }
    const u32 op = lo >> 25;
    d.ld = fields(lo); d.lt = lo >> 16 & 31; d.ls = lo >> 11 & 31; d.id = lo >> 6 & 31; d.it = d.lt & 15; d.is = d.ls & 15; d.fsf = lo >> 21 & 3; d.ftf = lo >> 23 & 3;
    d.one = d.ld & 1 ? 0 : d.ld & 2 ? 1 : d.ld & 4 ? 2 : 3;
    d.lm = d.lt ? d.write == 1 && d.out == d.lt ? d.ld & ~d.ud : d.ld : 0;
    d.imm = s32(lo << 21) >> 21; d.to = (at + 8 + u32(d.imm) * 8) & 0x3FF8;
    const u32 sp = op == 0x40 ? ((lo & 63) < 60 ? lo & 63 : 64 + ((lo & 3) | (lo >> 4 & 0x7C))) : ~0u;
    d.op = u16(op == 0x40 ? sp : First + op);
    d.ends = op >= 0x20 && op < 0x30 ? 2 : sp == XGKICK ? 1 : 0;
    if (sp == MOVE && !(d.lt | d.ls)) d.op = Idle;
    const bool efu = sp >= ESADD && sp <= EEXP && sp != WAITP;
    if (op == 0x01) needVf(d.ls, d.ld);
    if (op == 0x00 || op == 0x04 || op == 0x05 || op == 0x08 || op == 0x09 || op == 0x18 || op == 0x1A || op == 0x1B || op == 0x24 || op == 0x25 || (op >= 0x28 && op <= 0x2F)) d.needI[0] = d.is;
    if (op == 0x01 || op == 0x05 || op == 0x28 || op == 0x29) d.needI[1] = d.it;
    if (sp < 64) { d.needI[0] = d.is; d.needI[1] = d.it; }
    if (sp == MOVE || sp == SQI || sp == SQD) needVf(d.ls, d.ld);
    if (sp == MR32) needVf(d.ls, 15);
    if (sp == LQI || sp == LQD || sp == MFIR || sp == ILWR || sp == ISWR || sp == XGKICK) d.needI[0] = d.is;
    if (sp == SQI || sp == SQD || sp == ISWR) d.needI[1] = d.it;
    if (sp == MTIR || sp == DIVQ || sp == RSQRTQ || sp == RINIT || sp == RXOR) needVf(d.ls, 1u << d.fsf);
    if (sp == DIVQ || sp == RSQRTQ || sp == SQRTQ) needVf(d.lt, 1u << d.ftf);
    if (efu) needVf(d.ls, sp >= ESQRT ? 1u << d.fsf : 15);
    d.needQ = sp >= DIVQ && sp <= WAITQ; d.needP = efu || sp == WAITP;
  }

  [[gnu::always_inline]] void settle(u32 t) {
    while (head != tail && flags[head & 31].at <= t) {
      const Pending f = flags[head++ & 31];
      if (f.kind == 0) {
        const u32 s = u32((f.value & 15) != 0) | u32((f.value & 0xF0) != 0) << 1;
        mac = f.value; status = (status & 0xFF0) | s | s << 6;
      } else if (f.kind == 1) clip = f.value;
      else status = (status & 0x3F) | f.value;
    }
    if (qReady && qReady <= t) { q = qNext; qReady = 0; }
    if (pReady && pReady <= t) { p = pNext; pReady = 0; }
  }

  // Runs from `pc` until the end bit. `kick(address)` receives the quadword address of each GIF packet.
  template <class Kick> bool run(Kick kick) {
    runs++;
    // Cycles count from the start of the program; what the previous one left on its way arrives accordingly earlier.
    for (auto& r : vfReady) vst1q_u32(r, vqsubq_u32(vld1q_u32(r), vdupq_n_u32(cycle)));
    for (auto& r : viReady) r -= std::min(r, cycle);
    const Kicker out{&kick, [](void* self, u32 at) { (*static_cast<Kick*>(self))(at); }};
    Loop s; s.pc = pc; s.before = pairs;
    Flow r = Go;
    for (int lead = 0; r == Go && s.steps < kSteps;) {  // `lead` is 0 where straight-line code can start
      if (blocks && !lead && !s.delay && !s.ending) {
        const Block* b = find(s.pc);
        if (b && s.steps + b->count <= kSteps) { r = b->run(*this, s, out); continue; }
      }
      u32 lo, up; std::memcpy(&lo, &micro[s.pc], 4); std::memcpy(&up, &micro[s.pc + 4], 4);
      Pair& d = pairsAt[s.pc >> 3];
      if (d.lo != lo || d.up != up || !d.known) [[unlikely]] decode(d, lo, up, s.pc);
      lead = d.ends ? d.ends - 1 : lead - 1;
      r = step(d, s.pc, s, out);
    }
    if (r == Fault) return false;
    pc = s.pc; cycle = s.cycle; pairs = s.before + s.steps;
    if (r == Go) badPc = pc;
    return r == Done;
  }

  // One pair. The interpreter passes a decoded pair and a compiled block passes constants, so both have the same meaning.
  template <bool CleanAcc = false, bool Defer = false> [[gnu::always_inline]] Flow step(const Pair& d, const u32 at, Loop& s, const Kicker& kick) {
      u32 &cycle = s.cycle, &target = s.target;
      const u32 lo = d.lo, up = d.up;
      const bool last = s.ending;
      const u32 next = s.delay ? target : (at + 8) & 0x3FF8;
      s.delay = false;
      auto sync = [&] { pc = at; this->cycle = cycle; pairs = s.before + s.steps + 1; };

      uint32x4_t wait = vandq_u32(vld1q_u32(vfReady[d.need[0]]), lanes(d.mask[0]));
      for (u32 k = 1; k < 4 && d.mask[k]; k++) wait = vmaxq_u32(wait, vandq_u32(vld1q_u32(vfReady[d.need[k]]), lanes(d.mask[k])));
      u32 t = std::max(cycle, vmaxvq_u32(wait));
      if (d.needI[0] != 16) t = std::max(t, viReady[d.needI[0]]);
      if (d.needI[1] != 16) t = std::max(t, viReady[d.needI[1]]);
      if (d.needQ) t = std::max(t, qReady);
      if (d.needP) t = std::max(t, pReady);
      cycle = t;
      if constexpr (!Defer) settle(cycle);

      // Upper half: computed from the old registers, written after the lower half.
      uint32x4_t out = vdupq_n_u32(0);
      if (d.f == Clip) {
        const Q &S = vf[d.fs], &T = vf[d.ft];
        float w = std::fabs(fin(T.w[3])); u32 f = 0;
        for (int k = 0; k < 3; k++) { float v = fin(S.w[k]); f |= u32(v > w) << (2 * k) | u32(v < -w) << (2 * k + 1); }
        clipLast = (clipLast << 6 | f) & 0xFFFFFF; flags[tail++ & 31] = {cycle + 4, 1, clipLast};
      } else if (d.f != Nop) {
        if (d.f == Bad) { badOp = up; badPc = at; sync(); return Fault; }
        uint32x4_t a = vld1q_u32(vf[d.fs].w), b;
        switch (d.src) {
          case All: b = vld1q_u32(vf[d.ft].w); break;
          case Bc: b = vdupq_n_u32(d.ft ? vf[d.ft].w[d.bc] : d.bc == 3 ? 0x3F800000u : 0u); break;
          case UseQ: b = vdupq_n_u32(q); break;
          case UseI: b = vdupq_n_u32(i); break;
          case Cross: {
            static constexpr u8 yzx[16] = {4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7}, zxy[16] = {8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
            a = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(a), vld1q_u8(yzx)));
            b = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vld1q_u32(vf[d.ft].w)), vld1q_u8(zxy)));
          }
        }
        // VF00.w is always +1. Preserve PS2 input normalization and the
        // separate accumulator addition, including signed zero and flags.
        auto product = [&]() __attribute__((always_inline)) {
          if (d.src == Bc && !d.ft && d.bc == 3) return tame(a);
          return bitsOf(vmulq_f32(real(a), real(b)));
        };
        auto accumulator = [&]() __attribute__((always_inline)) {
          const auto bits = vld1q_u32(acc.w);
          if constexpr (CleanAcc) return vreinterpretq_f32_u32(bits);
          return real(bits);
        };
        switch (d.f) {
          case Add: out = bitsOf(vaddq_f32(real(a), real(b))); break;
          case Sub: out = bitsOf(vsubq_f32(real(a), real(b))); break;
          case Mul: out = product(); break;
          case Madd: out = bitsOf(vaddq_f32(accumulator(), vreinterpretq_f32_u32(product()))); break;
          case Msub: out = bitsOf(vsubq_f32(accumulator(), vreinterpretq_f32_u32(product()))); break;
          case Max: out = vbslq_u32(vcgeq_f32(real(a), real(b)), a, b); break;
          case Min: out = vbslq_u32(vcleq_f32(real(a), real(b)), a, b); break;
          // NEON fixed-point conversions apply the power-of-two scale directly.
          // A nonzero integer divided by at most 2^15 stays normal. FTOI
          // still normalizes PS2 inputs and saturates out-of-range results.
          case Itof: {
            const auto v = vreinterpretq_s32_u32(a);
            out = vreinterpretq_u32_f32(d.scale == 0 ? vcvtq_f32_s32(v) : d.scale == 1 ? vcvtq_n_f32_s32(v, 4) :
                                       d.scale == 2 ? vcvtq_n_f32_s32(v, 12) : vcvtq_n_f32_s32(v, 15));
            break;
          }
          case Ftoi: {
            const auto v = real(a);
            out = vreinterpretq_u32_s32(d.scale == 0 ? vcvtq_s32_f32(v) : d.scale == 1 ? vcvtq_n_s32_f32(v, 4) :
                                       d.scale == 2 ? vcvtq_n_s32_f32(v, 12) : vcvtq_n_s32_f32(v, 15));
            break;
          }
          default: out = vandq_u32(a, vdupq_n_u32(0x7FFFFFFF));
        }
        if (d.f <= Mul) {
          static constexpr u32 zero[4] = {8, 4, 2, 1}, sign[4] = {128, 64, 32, 16};
          const uint32x4_t m = vorrq_u32(vandq_u32(vceqzq_u32(vshlq_n_u32(out, 1)), vld1q_u32(zero)), vandq_u32(vcltzq_s32(vreinterpretq_s32_u32(out)), vld1q_u32(sign)));
          flags[tail++ & 31] = {cycle + 4, 0, vaddvq_u32(vandq_u32(m, lanes(d.ud)))};
        }
      }

      int newReg = -1; u16 newVal = 0;
      auto setVi = [&](u32 r, u32 v) { if (r) vi[r] = u16(v); };
      auto alu = [&](u32 r, u32 v) { newReg = int(r); newVal = vi[r]; setVi(r, v); };
      auto merge = [&](u32* reg, u32* ready, uint32x4_t v, u32 m) __attribute__((always_inline)) {
        const uint32x4_t l = lanes(m);
        vst1q_u32(reg, vbslq_u32(l, v, vld1q_u32(reg)));
        if (ready) vst1q_u32(ready, vbslq_u32(l, vdupq_n_u32(cycle + 4), vld1q_u32(ready)));
      };
      auto setVf = [&](uint32x4_t v) __attribute__((always_inline)) { if (d.lm) merge(vf[d.lt].w, vfReady[d.lt], v, d.lm); };
      auto cmpVi = [&](u32 r) { return s16(int(r) == s.oldReg ? s.oldVal : vi[r]); };
      auto cell = [&](u32 qw) { return reinterpret_cast<u32*>(&data[(qw & 0x3FF) * 16]); };
      auto put = [&](u32 qw) __attribute__((always_inline)) { merge(cell(qw), nullptr, vld1q_u32(vf[d.ls].w), d.ld); };
      auto jump = [&](u32 to) { target = to & 0x3FF8; s.delay = true; };
      const u32 is = d.is, it = d.it, id = d.id & 15;
      const Q &S = vf[d.ls], &T = vf[d.lt];
      const u32 imm15 = (lo >> 10 & 0x7800) | (lo & 0x7FF), imm12 = (lo >> 10 & 0x800) | (lo & 0x7FF), imm24 = lo & 0xFFFFFF;
      auto divide = [&](u32 v, u32 cycles, u32 bits) { qNext = v; qReady = cycle + cycles; status = (status & ~0x30u) | bits | bits << 6; };
      auto efuOut = [&](float v, u32 cycles) { pNext = fout(v); pReady = cycle + cycles; };
      auto part = [&](u32 k) { return fin(S.w[k]); };
      auto square = [&] { const float x = part(0), y = part(1), z = part(2); return x * x + y * y + z * z; };
      switch (d.op) {
        case Idle: break;
        case Loi: i = lo; break;
        case 0x30: alu(id, vi[is] + vi[it]); break;
        case 0x31: alu(id, u32(vi[is]) - vi[it]); break;
        case 0x32: alu(it, u32(vi[is] + (s32(u32(d.id) << 27) >> 27))); break;
        case 0x34: alu(id, vi[is] & vi[it]); break;
        case 0x35: alu(id, vi[is] | vi[it]); break;
        case MOVE: setVf(vld1q_u32(S.w)); break;
        case MR32: { const uint32x4_t v = vld1q_u32(S.w); setVf(vextq_u32(v, v, 1)); break; }
        case LQI: setVf(vld1q_u32(cell(vi[is]))); alu(is, vi[is] + 1u); break;
        case LQD: alu(is, vi[is] - 1u); setVf(vld1q_u32(cell(vi[is]))); break;
        case SQI: put(vi[it]); alu(it, vi[it] + 1u); break;
        case SQD: alu(it, vi[it] - 1u); put(vi[it]); break;
        case DIVQ: { u32 a = S.w[d.fsf], b = T.w[d.ftf]; bool z = fin(b) == 0; divide(fdiv(a, b), 7, !z ? 0 : fin(a) == 0 ? 0x10 : 0x20); break; }
        case SQRTQ: divide(fsqrt(T.w[d.ftf]), 7, fin(T.w[d.ftf]) < 0 ? 0x10 : 0); break;
        case RSQRTQ: { u32 b = T.w[d.ftf]; divide(frsqrt(S.w[d.fsf], b), 13, fin(b) < 0 ? 0x10 : fin(b) == 0 ? 0x20 : 0); break; }
        case WAITQ: case WAITP: break;
        case MTIR: alu(it, S.w[d.fsf]); break;
        case MFIR: setVf(vdupq_n_u32(u32(s32(s16(vi[is]))))); break;
        case ILWR: if (it) { vi[it] = u16(load(vi[is], d.one)); viReady[it] = cycle + 4; } break;
        case ISWR: for (u32 k = 0; k < 4; k++) if (d.ld >> k & 1) store(vi[is], k, vi[it]); break;
        case RNEXT: rnd = 0x3F800000 | (((rnd << 1) ^ ((rnd >> 4 ^ rnd >> 22) & 1)) & 0x7FFFFF); [[fallthrough]];
        case RGET: setVf(vdupq_n_u32(rnd)); break;
        case RINIT: rnd = 0x3F800000 | (S.w[d.fsf] & 0x7FFFFF); break;
        case RXOR: rnd = 0x3F800000 | ((rnd ^ S.w[d.fsf]) & 0x7FFFFF); break;
        case MFP: setVf(vdupq_n_u32(p)); break;
        case XTOP: setVi(it, top); break;
        case XITOP: setVi(it, itop); break;
        case XGKICK: kicks++; sync(); kick.call(kick.self, vi[is] & 0x3FFu); break;
        case ESADD: efuOut(square(), 11); break;
        case ERSADD: { float v = square(); efuOut(v != 0 ? 1 / v : v, 18); break; }
        case ELENG: efuOut(std::sqrt(square()), 18); break;
        case ERLENG: { float v = std::sqrt(square()); efuOut(v != 0 ? 1 / v : v, 24); break; }
        case EATANXY: efuOut(std::atan2(part(1), part(0)), 54); break;
        case EATANXZ: efuOut(std::atan2(part(2), part(0)), 54); break;
        case ESUM: efuOut(part(0) + part(1) + part(2) + part(3), 12); break;
        case ESQRT: efuOut(std::sqrt(std::fabs(part(d.fsf))), 12); break;
        case ERSQRT: { float v = std::sqrt(std::fabs(part(d.fsf))); efuOut(v != 0 ? 1 / v : v, 18); break; }
        case ERCPR: { float v = part(d.fsf); efuOut(v != 0 ? 1 / v : v, 12); break; }
        case ESIN: efuOut(std::sin(part(d.fsf)), 29); break;
        case EATAN: efuOut(std::atan(part(d.fsf)), 54); break;
        case EEXP: efuOut(std::exp(-part(d.fsf)), 44); break;
        case First + 0x00: setVf(vld1q_u32(cell(vi[is] + u32(d.imm)))); break;
        case First + 0x01: put(vi[it] + u32(d.imm)); break;
        case First + 0x04: if (it) { vi[it] = u16(load(vi[is] + u32(d.imm), d.one)); viReady[it] = cycle + 4; } break;
        case First + 0x05: for (u32 k = 0; k < 4; k++) if (d.ld >> k & 1) store(vi[is] + u32(d.imm), k, vi[it]); break;
        case First + 0x08: alu(it, vi[is] + imm15); break;
        case First + 0x09: alu(it, u32(vi[is]) - imm15); break;
        case First + 0x10: setVi(1, clip == imm24); break;
        case First + 0x11: clipLast = imm24; flags[tail++ & 31] = {cycle + 4, 1, imm24}; break;
        case First + 0x12: setVi(1, (clip & imm24) != 0); break;
        case First + 0x13: setVi(1, (clip | imm24) == 0xFFFFFF); break;
        case First + 0x14: setVi(it, (status & 0xFFF) == imm12); break;
        case First + 0x15: flags[tail++ & 31] = {cycle + 4, 2, imm12 & 0xFC0}; break;
        case First + 0x16: setVi(it, status & imm12); break;
        case First + 0x17: setVi(it, (status & 0xFFF) | imm12); break;
        case First + 0x18: setVi(it, mac == vi[is]); break;
        case First + 0x1A: setVi(it, mac & vi[is]); break;
        case First + 0x1B: setVi(it, mac | vi[is]); break;
        case First + 0x1C: setVi(it, clip & 0xFFF); break;
        case First + 0x20: jump(d.to); break;
        case First + 0x21: jump(d.to); setVi(it, ((at + 16) & 0x3FF8) / 8); break;
        case First + 0x24: jump(u32(vi[is]) * 8); break;
        case First + 0x25: { u32 to = u32(vi[is]) * 8; jump(to); setVi(it, ((at + 16) & 0x3FF8) / 8); break; }
        case First + 0x28: if (cmpVi(is) == cmpVi(it)) jump(d.to); break;
        case First + 0x29: if (cmpVi(is) != cmpVi(it)) jump(d.to); break;
        case First + 0x2C: if (cmpVi(is) < 0) jump(d.to); break;
        case First + 0x2D: if (cmpVi(is) > 0) jump(d.to); break;
        case First + 0x2E: if (cmpVi(is) <= 0) jump(d.to); break;
        case First + 0x2F: if (cmpVi(is) >= 0) jump(d.to); break;
        default: badOp = lo; badPc = at; sync(); return Fault;
      }
      if (d.write == 1) merge(vf[d.out].w, vfReady[d.out], out, d.ud);
      else if (d.write) merge(acc.w, nullptr, out, d.ud);
      s.oldReg = newReg; s.oldVal = newVal;
      cycle++; s.steps++; s.pc = next;
      if (last) { settle(~0u); return Done; }
      s.ending = up >> 30 & 1;
      return Go;
  }

  void begin() {  // a program start swaps the double buffer
    top = tops; itop = itops;
    if (dbf) { tops = base; dbf = 0; } else { tops = base + offset; dbf = 1; }
    tops &= 0x3FF;
  }
  float wide = 1;  // horizontal scale of the 3D camera, 1 for the original picture
  // Narrows the picture of the world-to-screen matrices (columns, screen centre 2048) in `num` quadwords just unpacked to `at`.
  // Most come with a clip space twin four quadwords before or after, which is the same projection without the screen's centre and
  // scale: that relation holds for any model matrix, so it identifies both. One without a twin has to be a plain camera.
  // Menus have no perspective: their W does not depend on position. Everything is computed from the untouched `words`, so a
  // matrix recognised twice is still adjusted once.
  void widen(u32 at, u32 num, const u32* words) {
    struct Rows { double x[4], y[4], w[4]; };  // x and y from the centre
    auto rows = [&](u32 n, double centre) {
      Rows r;
      for (u32 e = 0; e < 4; e++) {
        float v[4]; std::memcpy(v, words + (n + e) * 4, 16);
        r.w[e] = v[3]; r.x[e] = v[0] - centre * v[3]; r.y[e] = v[1] - centre * v[3];
      }
      return r;
    };
    auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    auto multiple = [&](const double* a, const double* b, double least, double most) {  // a = k * b
      const double k = dot(a, b) / dot(b, b), d[3] = {a[0] - k * b[0], a[1] - k * b[1], a[2] - k * b[2]};
      return k > least && k < most && dot(d, d) < 4e-6 * dot(a, a);
    };
    auto screen = [&](const Rows& s) {
      const double ww = dot(s.w, s.w), xx = dot(s.x, s.x), yy = dot(s.y, s.y);
      return ww > 1e-12 && xx > 1e3 * ww && xx < 1e8 * ww && yy > 1e3 * ww && yy < 1e8 * ww;
    };
    auto twins = [&](const Rows& s, const Rows& t) {
      return screen(s) && multiple(s.w, t.w, 0.999, 1.001) && multiple(s.x, t.x, 1024, 4096) && multiple(s.y, t.y, 256, 4096);
    };
    auto plain = [&](const Rows& s) {  // square to the view, and of the 4:3 picture's proportions
      const double ww = dot(s.w, s.w), xx = dot(s.x, s.x), yy = dot(s.y, s.y), xw = dot(s.x, s.w), yw = dot(s.y, s.w), xy = dot(s.x, s.y);
      return screen(s) && std::abs(xw) < 0.5 * ww && std::abs(yw) < 0.5 * ww && xy * xy < 1e-4 * xx * yy && std::abs(xx / yy - 2.9388) < 0.06;
    };
    // A match one quadword off can put a GIF tag in the unchecked last column.
    // Its loop count and end bit look like a subnormal float. Scaling it corrupts the packet.
    auto numbers = [&](u32 n, u32 count) {
      for (u32 k = n * 4; k < (n + count) * 4; k++) {
        const u32 exponent = words[k] >> 23 & 255;
        if (exponent == 255 || (!exponent && (words[k] << 1))) return false;
      }
      return true;
    };
    auto put = [&](u32 n, double centre) {
      for (u32 e = 0; e < 4; e++) {
        float v[4]; std::memcpy(v, words + (n + e) * 4, 16);
        store(at + n + e, 0, std::bit_cast<u32>(float(wide * double(v[0]) + (1 - double(wide)) * centre * v[3])));
      }
    };
    for (u32 n = 0, end = 0; n + 4 <= num; n++) {  // `end` is behind the last pair, whose second half may also belong to a third matrix
      if (n < end && n + 4 != end) continue;
      const Rows s = rows(n, 2048);
      if (n + 8 <= num) {
        const bool first = twins(s, rows(n + 4, 0));
        if ((first || twins(rows(n + 4, 2048), rows(n, 0))) && numbers(n, 8)) { put(n, first ? 2048 : 0); put(n + 4, first ? 0 : 2048); end = n + 8; continue; }
      }
      if (n >= end && plain(s) && numbers(n, 4)) { put(n, 2048); end = n + 4; n += 3; }
    }
  }
  // Expands packed vertex data into data memory. `words` holds the whole payload.
  void unpack(u32 code, const u32* words) {
    const u32 cmd = code >> 24 & 0x7F, vl = cmd & 3, vn = cmd >> 2 & 3, num = code >> 16 & 255 ? code >> 16 & 255 : 256;
    const bool masked = cmd >> 4 & 1, uns = code >> 14 & 1;
    u32 addr = (code & 0x3FF) + (code >> 15 & 1 ? tops : 0);
    const u8* b = reinterpret_cast<const u8*>(words);
    const u32 size = vl == 3 ? 2 : (4u >> vl) * (vn + 1);  // bytes per vector
    const u32 w = wl ? wl : 256;
    // The common streams interleave attributes one vector at a time. Unpack a whole
    // vector before advancing the destination, including the wrap at 16 KiB.
    if (!masked && w == 1 && cl) {
      auto expand = [&](auto read) {
        for (u32 n = 0; n < num; n++, addr += cl, b += size)
          vst1q_u8(&data[(addr & 1023) * 16], vreinterpretq_u8_u32(read(b)));
      };
      if (vn == 2 && vl == 0 && !mode) {
        expand([](const u8* p) {
          u32 z;
          std::memcpy(&z, p + 8, 4);
          return vcombine_u32(vreinterpret_u32_u8(vld1_u8(p)), vcreate_u32(z));
        });
        return;
      }
      if (vn == 1 && vl == 1 && !uns && mode == 1) {
        const uint32x4_t bias = vld1q_u32(row);
        expand([&](const u8* p) {
          u32 xy;
          std::memcpy(&xy, p, 4);
          return vaddq_u32(bias, vreinterpretq_u32_s32(vmovl_s16(vreinterpret_s16_u32(vdup_n_u32(xy)))));
        });
        return;
      }
      if (vn == 3 && vl == 2 && uns && !mode) {
        expand([](const u8* p) {
          u32 rgba;
          std::memcpy(&rgba, p, 4);
          return vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vcreate_u32(rgba)))));
        });
        return;
      }
      if (vn == 3 && vl == 3) {
        expand([](const u8* p) {
          u16 t;
          std::memcpy(&t, p, 2);
          return uint32x4_t{u32(t & 31) << 3, u32(t >> 5 & 31) << 3, u32(t >> 10 & 31) << 3, u32(t >> 15) << 7};
        });
        return;
      }
    }
    if (!masked && !mode && vn == 3 && vl == 0 && cl == w && (addr & 1023) + num <= 1024) {
      std::memcpy(&data[(addr & 1023) * 16], b, num * 16);
      if (wide != 1) widen(addr, num, words);
      return;
    }
    for (u32 n = 0, k = 0; n < num; n++) {
      Q v{}; const bool fromData = k < cl || cl >= w;
      if (fromData) {
        auto elem = [&](u32 e) -> u32 {
          if (vl == 0) { u32 t; std::memcpy(&t, b + e * 4, 4); return t; }
          if (vl == 1) { u16 t; std::memcpy(&t, b + e * 2, 2); return uns ? t : u32(s32(s16(t))); }
          return uns ? b[e] : u32(s32(s8(b[e])));
        };
        if (vl == 3) { u16 t; std::memcpy(&t, b, 2); v.w[0] = (t & 31) << 3; v.w[1] = (t >> 5 & 31) << 3; v.w[2] = (t >> 10 & 31) << 3; v.w[3] = u32(t >> 15) << 7; }
        else for (u32 e = 0; e < 4; e++) v.w[e] = vn == 0 ? elem(0) : vn == 1 ? elem(e & 1) : e <= vn ? elem(e) : 0;
        b += size;
      }
      for (u32 e = 0; e < 4; e++) {
        const u32 how = masked ? mask >> (std::min(k, 3u) * 8 + e * 2) & 3 : fromData ? 0 : 1;
        if (how == 3) continue;
        u32 t = how == 1 ? row[e] : how == 2 ? col[std::min(k, 3u)] : v.w[e];
        if (how == 0 && mode && vl != 3) { t += row[e]; if (mode == 2) row[e] = t; }
        store(addr, e, t);
      }
      addr++;
      if (++k == w) { k = 0; if (cl > w) addr += cl - w; }
    }
  }
};

// A compiled block. `Code` holds its address and words, and is only a number by name so that symbols do not spell out programs.
// Decoding happens in the compiler.
template <class Code> struct Vu1Block {
  static constexpr u32 At = Code::at, count = sizeof Code::words / 8;
  static constexpr const u32* words = Code::words;
  static_assert(sizeof Code::words % 8 == 0 && At % 8 == 0 && At + count * 8 <= 0x4000);
  static constexpr auto pairs = [] {
    std::array<Vu1::Pair, count> p{};
    for (u32 n = 0; n < count; n++) Vu1::decode(p[n], words[2 * n], words[2 * n + 1], At + 8 * n);
    // Within a straight-line block, each read waits for all requested lanes.
    // Later reads of those lanes need no check until another write. A kick ends the block.
    u8 ready[32]{};
    bool integers[17]{};
    for (auto& d : p) {
      u32 count = 0;
      for (u32 j = 0; j < 4 && d.mask[j]; j++) {
        const u32 r = d.need[j], mask = d.mask[j] & ~ready[r];
        ready[r] |= d.mask[j];
        if (mask) { d.need[count] = r; d.mask[count++] = mask; }
      }
      while (count < 4) d.mask[count++] = 0;
      for (auto& r : d.needI) {
        if (integers[r]) r = 16;
        else integers[r] = true;
      }
      if (d.write == 1) ready[d.out] &= ~d.ud;
      ready[d.lt] &= ~d.lm;  // conservatively include all potential lower writes
      if (d.op == Vu1::ILWR || d.op == Vu1::First + 4) integers[d.it] = false;
    }
    return p;
  }();
  // A full accumulator write by a normalized arithmetic operation already
  // handled PS2 denormals and overflow. Reuse that result in the next pair.
  static constexpr bool cleanAcc(size_t n) {
    if (!n) return false;
    const auto& d = pairs[n - 1];
    return d.write == 2 && d.ud == 15 && d.f >= Vu1::Add && d.f <= Vu1::Mul && d.op != Vu1::XGKICK;
  }
  // Retire pending results together while neither half observes flags, P or Q.
  // Keep the cycle stamps and FIFO order. At most eight entries are pending
  // on entry and these pairs add at most one each to the 32-entry ring.
  static constexpr bool defer(size_t n) {
    const auto& d = pairs[n];
    if (n + 1 == count || n % 16 == 15 || d.f == Vu1::Bad || d.src == Vu1::UseQ || d.needQ || d.needP) return false;
    switch (d.op) {
      case Vu1::Idle: case Vu1::Loi: case Vu1::MOVE: case Vu1::MR32:
      case Vu1::LQI: case Vu1::SQI: case Vu1::LQD: case Vu1::SQD:
      case Vu1::First: case Vu1::First + 1: case Vu1::First + 4: case Vu1::First + 5:
        return true;
      default: return false;
    }
  }
  static constexpr bool loops = [] {  // ends in a branch to its own start and cannot have been changed by a kick
    for (auto& p : pairs) if (p.ends == 1) return false;
    return count > 1 && pairs[count - 2].ends == 2 && pairs[count - 2].to == At;
  }();
  static Vu1::Flow run(Vu1& v, Vu1::Loop& shared, Vu1::Kicker kick) {
    Vu1::Loop s = shared;  // a copy whose address stays here, so it can live in registers
    s.delay = s.ending = false;
    Vu1::Flow r = Vu1::Go;
    do {
      [&]<size_t... N>(std::index_sequence<N...>) __attribute__((always_inline)) { (void)(((r = v.step<cleanAcc(N), defer(N)>(pairs[N], At + 8 * N, s, kick)) == Vu1::Go) && ...); }(std::make_index_sequence<count>{});
    } while (loops && r == Vu1::Go && s.pc == At && !s.delay && !s.ending && s.steps + count <= Vu1::kSteps);
    shared = s;
    return r;
  }
  static constexpr Vu1::Block entry{At, count, words, run};
};
constexpr Vu1::Blocks vu1Index(const Vu1::Block* list, size_t count) {
  Vu1::Blocks b{list, {}};
  for (size_t n = 0; n < count; n++) b.first[(list[n].at >> 3) + 1]++;
  for (u32 n = 0; n < 0x800; n++) b.first[n + 1] = u16(b.first[n + 1] + b.first[n]);
  return b;
}

// Self-authored programs covering the parts games depend on: latencies, delay slots, flags, division, kicks and unpacking.
inline bool vu1Check() {
  Vu1 v;
  std::vector<u32> kicked;
  u32 at = 0;
  auto pair = [&](u32 lo, u32 up) { std::memcpy(&v.micro[at], &lo, 4); std::memcpy(&v.micro[at + 4], &up, 4); at += 8; };
  constexpr u32 NOP = 0x2FF, XYZW = 15u << 21, IDLE = 0x8000033C, E = 1u << 30;  // idle lower half: MOVE vf0, vf0
  auto r3 = [](u32 op, u32 d, u32 t, u32 s, u32 f) { return op | d | t << 16 | s << 11 | f << 6; };
  auto iaddiu = [](u32 t, u32 s, u32 imm) { return 0x08u << 25 | t << 16 | s << 11 | (imm & 0x7800) << 10 | (imm & 0x7FF); };
  auto lq = [&](u32 t, u32 s, u32 imm) { return XYZW | t << 16 | s << 11 | imm; };
  auto sq = [&](u32 s, u32 t, u32 imm) { return 1u << 25 | XYZW | t << 16 | s << 11 | imm; };
  auto f = [](float x) { return std::bit_cast<u32>(x); };
  const u32 vec[4] = {f(1), f(-2), f(3), f(4)}; for (u32 k = 0; k < 4; k++) v.store(0, k, vec[k]);
  pair(lq(1, 0, 0), NOP);
  pair(iaddiu(1, 0, 3), r3(42, XYZW, 1, 1, 2));                                          // MUL vf2 = vf1 * vf1, after the load arrives
  pair(0x80000000 | 0x3BC | 3u << 23 | 0u << 21 | 1u << 16, r3(44, XYZW, 1, 0, 3));       // DIV Q = vf0.x / vf1.w with SUB vf3 = vf0 - vf1
  pair(0x80000000 | 0x3BF, NOP);                                                         // WAITQ
  pair(0x1Au << 25 | 2u << 16 | 0u << 11, r3(28, XYZW, 0, 1, 4));                         // FMAND vi2 = MAC & vi0, MUL vf4 = vf1 * Q
  pair(0x80000000 | 0x32 | 1u << 16 | 1u << 11 | 31u << 6, NOP);                          // loop: IADDI vi1 = vi1 - 1
  pair(IDLE, NOP);
  pair(0x29u << 25 | 0u << 16 | 1u << 11 | (u32(-3) & 0x7FF), NOP);                       // IBNE vi1, vi0, loop
  pair(iaddiu(3, 3, 5), NOP);                                                            // delay slot, runs three times
  pair(sq(2, 0, 1), NOP); pair(sq(3, 0, 2), NOP); pair(sq(4, 0, 3), NOP);
  pair(0x80000000 | 0x6FC | 3u << 11, NOP);                                              // XGKICK vi3
  pair(IDLE, NOP | E); pair(iaddiu(4, 0, 9), NOP); pair(iaddiu(4, 0, 1), NOP);
  bool ok = v.run([&](u32 a) { kicked.push_back(a); });
  auto is = [&](u32 qw, float a, float b, float c, float d) { return v.load(qw, 0) == f(a) && v.load(qw, 1) == f(b) && v.load(qw, 2) == f(c) && v.load(qw, 3) == f(d); };
  ok = ok && is(1, 1, 4, 9, 16) && is(2, -1, 2, -3, -3) && v.load(3, 0) == 0 && v.vi[3] == 15 && v.vi[4] == 9 && v.vi[1] == 0 && kicked == std::vector<u32>{15};
  // V3-16 signed into every second quadword with the row added to w only through the mask.
  v.cl = 2; v.wl = 1; v.mask = 0x40; v.row[3] = 77;
  const u16 packed[6] = {1, u16(-2), 3, 4, 5, u16(-6)}; u32 raw[3]; std::memcpy(raw, packed, 12);
  v.unpack(0x79020010, raw);
  ok = ok && v.load(16, 1) == u32(-2) && v.load(16, 3) == 77 && v.load(18, 0) == 4 && v.load(18, 2) == u32(-6) && v.load(17, 0) == 0;
  return ok;
}
}  // namespace ee
