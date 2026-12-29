// Lockstep check: runs generated native code and a separately written interpreter from the same state
// and compares a full register/memory-write hash at every basic block.
// Unaligned access, divide, FPU, VU0 and syscall helpers are shared by both sides, so this does not prove those.
#include <cfenv>
#include <cstdio>
#include <random>

#include "kernel.hpp"
#include "program.hpp"
using namespace ee;

static std::set<Op> gOps;
static std::deque<u32> gLast;
static std::unordered_set<u32> gBlocks;  // leaders reached by the reference run, whose trace must equal the native one

static void put32(Ctx& c, u32 n, u32 v) { if (n) c.r[n].d[0] = sx(v); }
static void put64(Ctx& c, u32 n, u64 v) { if (n) c.r[n].d[0] = v; }

// Diagnostics for working out device protocols: reports who touches a guest range, as offsets and widths only.
// Ranges come from WATCH=lo:hi[,lo:hi...] (hex) and apply to the reference run.
struct Watch { u32 lo, hi; };
static std::vector<Watch> gWatch;
static u64 gWatchLeft = 200;
static u32 accessSize(Op o) {
  using enum Op;
  switch (o) {
    case LB: case LBU: case SB: return 1;
    case LH: case LHU: case SH: return 2;
    case LW: case LWU: case SW: case LWC1: case SWC1: case LWL: case LWR: case SWL: case SWR: return 4;
    case LD: case SD: case LDL: case LDR: case SDL: case SDR: return 8;
    case LQ: case SQ: case LQC2: case SQC2: return 16;
    default: return 0;
  }
}
static bool isStore(Op o) {
  using enum Op;
  return o == SB || o == SH || o == SW || o == SD || o == SQ || o == SWC1 || o == SQC2 || o == SWL || o == SWR || o == SDL || o == SDR;
}
// PROBE=from:to (decimal block counts) summarises the distinct access sites, syscalls and entered functions in a window.
// Values are shown only where memory no longer equals the shipped image, so original data is never printed.
static u64 gProbeFrom = 0, gProbeTo = 0;
static const u8* gImage = nullptr;
struct Site { u64 n = 0; u32 ea = 0, last = 0; std::set<u32> all; };
static std::map<std::pair<u32, u32>, Site> gSites;  // pc, syscall number or ~0
static std::map<u32, u64> gEntered;
static bool probing(const Ctx& c) { return c.blocks >= gProbeFrom && c.blocks < gProbeTo; }
static void probeReport(Ctx& c) {
  if (!gProbeTo) return;
  std::printf("probe: functions entered:");
  for (auto [f, n] : gEntered) std::printf(" 0x%08x x%llu", f, n);
  std::printf("\n");
  for (auto& [k, s] : gSites) {
    if (k.second != ~0u) { std::printf("  probe pc=0x%08x syscall 0x%x x%llu a0=0x%x a1=0x%x\n", k.first, k.second, s.n, s.ea, s.last); continue; }
    Insn i = decode(c.load<u32>(k.first));
    std::printf("  probe pc=0x%08x %s size=%u x%llu at", k.first, isStore(i.op) ? "write" : "read ", accessSize(i.op), s.n);
    for (u32 a : s.all) std::printf(" 0x%08x", a);
    if (s.all.size() == 6) std::printf(" .. 0x%08x", s.last);
    u32 v, o, p = s.last & 0x1FFFFFFC;
    if (s.last >> 28 != 7 && p + 4 <= kRam) { std::memcpy(&v, &c.ram[p], 4); std::memcpy(&o, gImage + p, 4); if (v != o) std::printf(" state=0x%x", v); }
    std::printf("\n");
  }
}
static void watch(Ctx& c, Insn i, u32 pc) {
  u32 n = accessSize(i.op);
  if (!n) return;
  if (gProbeTo && probing(c) && i.rs() != 29) {
    auto& s = gSites[{pc, ~0u}];
    s.last = c.r[i.rs()].w[0] + u32(i.simm());
    s.n++;
    if (s.all.size() < 6) s.all.insert(s.last);
  }
  static const u64 from = std::getenv("SINCE") ? std::strtoull(std::getenv("SINCE"), nullptr, 10) : 10000;  // skips the start-up clear of uninitialised data
  if (!gWatchLeft || c.blocks < from) return;
  u32 ea = (c.r[i.rs()].w[0] + u32(i.simm())) & 0x1FFFFFFF;
  for (auto& w : gWatch)
    if (ea < w.hi && ea + n > w.lo) {
      static std::set<std::pair<u32, u32>> seen;  // one line per access site and offset
      if ((n == 16 && isStore(i.op)) || !seen.insert({pc, ea}).second) continue;  // nor block clears
      gWatchLeft--;
      std::printf("  watch [%llu] pc=0x%08x ra=0x%08x thread=%d %s 0x%08x+0x%x size=%u\n", c.blocks, pc, c.r[31].w[0], K(c).cur,
                  isStore(i.op) ? "write" : "read ", w.lo, ea - w.lo, n);
    }
}

static bool step(Ctx& c, Insn i) {
  using enum Op;
  const u32 s = i.rs(), t = i.rt(), d = i.rd(), sa = i.sa();
  const Q S = c.r[s], T = c.r[t];
  const u32 ea = S.w[0] + u32(i.simm());
  const s64 im = i.simm();
  Q o{};
  auto quad = [&] { if (d) c.r[d] = o; };
  switch (i.op) {
    case NOP: case SYNC: case PREF: case CACHE: break;
    case SLL: put32(c, d, T.w[0] << sa); break;
    case SRL: put32(c, d, T.w[0] >> sa); break;
    case SRA: put32(c, d, u32(s32(T.w[0]) >> sa)); break;
    case SLLV: put32(c, d, T.w[0] << (S.b[0] & 31)); break;
    case SRLV: put32(c, d, T.w[0] >> (S.b[0] & 31)); break;
    case SRAV: put32(c, d, u32(s32(T.w[0]) >> (S.b[0] & 31))); break;
    case DSLL: case DSLL32: put64(c, d, T.d[0] << (sa + (i.op == DSLL32) * 32)); break;
    case DSRL: case DSRL32: put64(c, d, T.d[0] >> (sa + (i.op == DSRL32) * 32)); break;
    case DSRA: case DSRA32: put64(c, d, u64(s64(T.d[0]) >> (sa + (i.op == DSRA32) * 32))); break;
    case DSLLV: put64(c, d, T.d[0] << (S.b[0] & 63)); break;
    case DSRLV: put64(c, d, T.d[0] >> (S.b[0] & 63)); break;
    case DSRAV: put64(c, d, u64(s64(T.d[0]) >> (S.b[0] & 63))); break;
    case MOVZ: if (T.d[0] == 0) put64(c, d, S.d[0]); break;
    case MOVN: if (T.d[0] != 0) put64(c, d, S.d[0]); break;
    case MFHI: put64(c, d, c.hi[0]); break;
    case MFHI1: put64(c, d, c.hi[1]); break;
    case MFLO: put64(c, d, c.lo[0]); break;
    case MFLO1: put64(c, d, c.lo[1]); break;
    case MTHI: c.hi[0] = S.d[0]; break;
    case MTHI1: c.hi[1] = S.d[0]; break;
    case MTLO: c.lo[0] = S.d[0]; break;
    case MTLO1: c.lo[1] = S.d[0]; break;
    case MULT: case MULT1: case MULTU: case MULTU1: case MADD: case MADD1: case MADDU: case MADDU1: {
      int p = i.op == MULT1 || i.op == MULTU1 || i.op == MADD1 || i.op == MADDU1;
      bool sign = i.op == MULT || i.op == MULT1 || i.op == MADD || i.op == MADD1;
      bool add = i.op == MADD || i.op == MADD1 || i.op == MADDU || i.op == MADDU1;
      u64 v = sign ? u64(s64(s32(S.w[0])) * s64(s32(T.w[0]))) : u64(S.w[0]) * u64(T.w[0]);
      if (add) v += (u64(u32(c.hi[p])) << 32) + u32(c.lo[p]);
      c.lo[p] = u64(s64(s32(v & 0xFFFFFFFF))); c.hi[p] = u64(s64(v) >> 32);
      put64(c, d, c.lo[p]);
      break;
    }
    case DIV: case DIV1: divS(c, i.op == DIV1, S.w[0], T.w[0]); break;
    case DIVU: case DIVU1: divU(c, i.op == DIVU1, S.w[0], T.w[0]); break;
    case ADD: case ADDU: put32(c, d, S.w[0] + T.w[0]); break;
    case SUB: case SUBU: put32(c, d, S.w[0] - T.w[0]); break;
    case DADD: case DADDU: put64(c, d, S.d[0] + T.d[0]); break;
    case DSUB: case DSUBU: put64(c, d, S.d[0] - T.d[0]); break;
    case AND: put64(c, d, S.d[0] & T.d[0]); break;
    case OR: put64(c, d, S.d[0] | T.d[0]); break;
    case XOR: put64(c, d, S.d[0] ^ T.d[0]); break;
    case NOR: put64(c, d, ~S.d[0] & ~T.d[0]); break;
    case SLT: put64(c, d, s64(S.d[0]) < s64(T.d[0])); break;
    case SLTU: put64(c, d, S.d[0] < T.d[0]); break;
    case MFSA: put64(c, d, c.sa); break;
    case MTSA: c.sa = S.w[0] % 16; break;
    case MTSAB: c.sa = (S.w[0] ^ i.imm()) % 16; break;
    case MTSAH: c.sa = (S.w[0] ^ i.imm()) % 8 * 2; break;
    case ADDI: case ADDIU: put32(c, t, ea); break;
    case DADDI: case DADDIU: put64(c, t, S.d[0] + u64(im)); break;
    case SLTI: put64(c, t, s64(S.d[0]) < im); break;
    case SLTIU: put64(c, t, S.d[0] < u64(im)); break;
    case ANDI: put64(c, t, S.d[0] & i.imm()); break;
    case ORI: put64(c, t, S.d[0] | i.imm()); break;
    case XORI: put64(c, t, S.d[0] ^ i.imm()); break;
    case LUI: put64(c, t, u64(im * 65536)); break;
    case LB: { s64 v = c.load<s8>(ea); put64(c, t, u64(v)); break; }
    case LBU: { u64 v = c.load<u8>(ea); put64(c, t, v); break; }
    case LH: { s64 v = c.load<s16>(ea); put64(c, t, u64(v)); break; }
    case LHU: { u64 v = c.load<u16>(ea); put64(c, t, v); break; }
    case LW: { s64 v = c.load<s32>(ea); put64(c, t, u64(v)); break; }
    case LWU: { u64 v = c.load<u32>(ea); put64(c, t, v); break; }
    case LD: { u64 v = c.load<u64>(ea); put64(c, t, v); break; }
    case SB: c.store<u8>(ea, T.b[0]); break;
    case SH: c.store<u16>(ea, T.h[0]); break;
    case SW: c.store<u32>(ea, T.w[0]); break;
    case SD: c.store<u64>(ea, T.d[0]); break;
    case LWL: lwl(c, t, ea); break; case LWR: lwr(c, t, ea); break;
    case LDL: ldl(c, t, ea); break; case LDR: ldr(c, t, ea); break;
    case SWL: swl(c, t, ea); break; case SWR: swr(c, t, ea); break;
    case SDL: sdl(c, t, ea); break; case SDR: sdr(c, t, ea); break;
    case LQ: lq(c, c.r[t], ea, t != 0); break;
    case SQ: sq(c, T, ea); break;
    case LQC2: lq(c, c.vf[t], ea, t != 0); break;
    case SQC2: sq(c, c.vf[t], ea); break;
    case LWC1: c.f[t] = c.load<u32>(ea); break;
    case SWC1: c.store<u32>(ea, c.f[t]); break;
    case MFC0: if (t) put32(c, t, mfc0(c, d)); break;
    case MTC0: c.cop0[d] = T.w[0]; break;
    case EI: c.cop0[12] |= 1u << 16; break;
    case DI: c.cop0[12] &= ~(1u << 16); break;
    case MFC1: put32(c, t, c.f[d]); break;
    case MTC1: c.f[d] = T.w[0]; break;
    case CFC1: put32(c, t, d == 31 ? c.fcr31 : d == 0 ? 0x2E30 : 0); break;
    case CTC1: if (d == 31) c.fcr31 = (T.w[0] & 0x83C078) | 0x1000001; break;
    case QMFC2: if (t) c.r[t] = c.vf[d]; break;
    case QMTC2: if (d) c.vf[d] = T; break;
    case CFC2: put32(c, t, c.vi[d]); break;
    case CTC2: if (d) c.vi[d] = T.w[0]; break;
    case ADD_S: c.f[sa] = fadd(c.f[d], c.f[t]); break;
    case SUB_S: c.f[sa] = fsub(c.f[d], c.f[t]); break;
    case MUL_S: c.f[sa] = fmul(c.f[d], c.f[t]); break;
    case DIV_S: c.f[sa] = fdiv(c.f[d], c.f[t]); break;
    case RSQRT_S: c.f[sa] = frsqrt(c.f[d], c.f[t]); break;
    case SQRT_S: c.f[sa] = fsqrt(c.f[t]); break;
    case ABS_S: c.f[sa] = c.f[d] << 1 >> 1; break;
    case NEG_S: c.f[sa] = c.f[d] + 0x80000000u; break;
    case MOV_S: c.f[sa] = c.f[d]; break;
    case ADDA_S: c.acc = fadd(c.f[d], c.f[t]); break;
    case SUBA_S: c.acc = fsub(c.f[d], c.f[t]); break;
    case MULA_S: c.acc = fmul(c.f[d], c.f[t]); break;
    case MADD_S: c.f[sa] = fadd(c.acc, fmul(c.f[d], c.f[t])); break;
    case MSUB_S: c.f[sa] = fsub(c.acc, fmul(c.f[d], c.f[t])); break;
    case MADDA_S: c.acc = fadd(c.acc, fmul(c.f[d], c.f[t])); break;
    case MSUBA_S: c.acc = fsub(c.acc, fmul(c.f[d], c.f[t])); break;
    case CVT_W: c.f[sa] = fcvtw(c.f[d]); break;
    case CVT_S: c.f[sa] = fcvts(c.f[d]); break;
    case MAX_S: c.f[sa] = fin(c.f[d]) < fin(c.f[t]) ? c.f[t] : c.f[d]; break;
    case MIN_S: c.f[sa] = fin(c.f[d]) > fin(c.f[t]) ? c.f[t] : c.f[d]; break;
    case C_F: fcond(c, false); break;
    case C_EQ: fcond(c, fin(c.f[d]) == fin(c.f[t])); break;
    case C_LT: fcond(c, fin(c.f[t]) > fin(c.f[d])); break;
    case C_LE: fcond(c, fin(c.f[t]) >= fin(c.f[d])); break;
    case PLZCW: put64(c, d, plzcw(S.d[0])); break;
    case PADDW: for (int k = 0; k < 4; k++) o.w[k] = S.w[k] + T.w[k]; quad(); break;
    case PSUBW: for (int k = 0; k < 4; k++) o.w[k] = S.w[k] - T.w[k]; quad(); break;
    case PADDH: for (int k = 0; k < 8; k++) o.h[k] = u16(S.h[k] + T.h[k]); quad(); break;
    case PSUBH: for (int k = 0; k < 8; k++) o.h[k] = u16(S.h[k] - T.h[k]); quad(); break;
    case PADDB: for (int k = 0; k < 16; k++) o.b[k] = u8(S.b[k] + T.b[k]); quad(); break;
    case PSUBB: for (int k = 0; k < 16; k++) o.b[k] = u8(S.b[k] - T.b[k]); quad(); break;
    case PCGTW: for (int k = 0; k < 4; k++) o.w[k] = s32(S.w[k]) > s32(T.w[k]) ? 0xFFFFFFFF : 0; quad(); break;
    case PCEQW: for (int k = 0; k < 4; k++) o.w[k] = S.w[k] == T.w[k] ? 0xFFFFFFFF : 0; quad(); break;
    case PMAXW: for (int k = 0; k < 4; k++) o.w[k] = u32(std::max(s32(S.w[k]), s32(T.w[k]))); quad(); break;
    case PMINW: for (int k = 0; k < 4; k++) o.w[k] = u32(std::min(s32(S.w[k]), s32(T.w[k]))); quad(); break;
    case PAND: for (int k = 0; k < 2; k++) o.d[k] = S.d[k] & T.d[k]; quad(); break;
    case POR: for (int k = 0; k < 2; k++) o.d[k] = S.d[k] | T.d[k]; quad(); break;
    case PXOR: for (int k = 0; k < 2; k++) o.d[k] = S.d[k] ^ T.d[k]; quad(); break;
    case PNOR: for (int k = 0; k < 2; k++) o.d[k] = ~(S.d[k] | T.d[k]); quad(); break;
    case PSLLW: for (int k = 0; k < 4; k++) o.w[k] = T.w[k] << sa; quad(); break;
    case PSRLW: for (int k = 0; k < 4; k++) o.w[k] = T.w[k] >> sa; quad(); break;
    case PSRAW: for (int k = 0; k < 4; k++) o.w[k] = u32(s32(T.w[k]) >> sa); quad(); break;
    case PSLLH: for (int k = 0; k < 8; k++) o.h[k] = u16(T.h[k] << (sa & 15)); quad(); break;
    case PSRLH: for (int k = 0; k < 8; k++) o.h[k] = u16(T.h[k] >> (sa & 15)); quad(); break;
    case PSRAH: for (int k = 0; k < 8; k++) o.h[k] = u16(s16(T.h[k]) >> (sa & 15)); quad(); break;
    case PCPYLD: o.d[0] = T.d[0]; o.d[1] = S.d[0]; quad(); break;
    case PCPYUD: o.d[0] = S.d[1]; o.d[1] = T.d[1]; quad(); break;
    case PCPYH: for (int k = 0; k < 8; k++) o.h[k] = T.h[k & 4]; quad(); break;
    case PEXTLW: for (int k = 0; k < 2; k++) { o.w[2 * k] = T.w[k]; o.w[2 * k + 1] = S.w[k]; } quad(); break;
    case PEXTUW: for (int k = 0; k < 2; k++) { o.w[2 * k] = T.w[k + 2]; o.w[2 * k + 1] = S.w[k + 2]; } quad(); break;
    case PPACW: for (int k = 0; k < 2; k++) { o.w[k] = T.w[2 * k]; o.w[k + 2] = S.w[2 * k]; } quad(); break;
    case PEXTLH: for (int k = 0; k < 4; k++) { o.h[2 * k] = T.h[k]; o.h[2 * k + 1] = S.h[k]; } quad(); break;
    case PPACH: for (int k = 0; k < 4; k++) { o.h[k] = T.h[2 * k]; o.h[k + 4] = S.h[2 * k]; } quad(); break;
    case PEXTLB: for (int k = 0; k < 8; k++) { o.b[2 * k] = T.b[k]; o.b[2 * k + 1] = S.b[k]; } quad(); break;
    case QFSRV: for (u32 k = 0; k < 16; k++) { u32 x = k + c.sa; o.b[k] = x < 16 ? T.b[x] : S.b[x - 16]; } quad(); break;
    case COP0_OTHER: return tlbOp(c, i.raw);
    case VU0_MACRO: return vu0(c, i.raw);
    case PADDUW: for (int k = 0; k < 4; k++) o.w[k] = u32(std::min<u64>(u64(S.w[k]) + T.w[k], 0xFFFFFFFF)); quad(); break;
    case PADDUB: for (int k = 0; k < 16; k++) o.b[k] = u8(std::min(S.b[k] + T.b[k], 255)); quad(); break;
    case PADDSW:
      for (int k = 0; k < 4; k++) {
        s32 v;
        bool over = __builtin_add_overflow(s32(S.w[k]), s32(T.w[k]), &v);
        o.w[k] = !over ? u32(v) : s32(S.w[k]) < 0 ? 0x80000000 : 0x7FFFFFFF;
      }
      quad(); break;
    case PCGTH: for (int k = 0; k < 8; k++) o.h[k] = s16(T.h[k]) < s16(S.h[k]) ? 0xFFFF : 0; quad(); break;
    case PMAXH: for (int k = 0; k < 8; k++) o.h[k] = u16(std::max(s16(S.h[k]), s16(T.h[k]))); quad(); break;
    case PMINH: for (int k = 0; k < 8; k++) o.h[k] = u16(std::min(s16(S.h[k]), s16(T.h[k]))); quad(); break;
    case PROT3W: for (int k = 0; k < 3; k++) o.w[k] = T.w[(k + 1) % 3]; o.w[3] = T.w[3]; quad(); break;
    case PPACB: for (int k = 0; k < 16; k++) o.b[k] = k < 8 ? T.b[2 * k] : S.b[2 * k - 16]; quad(); break;
    case PEXTUB: for (int k = 0; k < 16; k++) o.b[k] = k % 2 ? S.b[8 + k / 2] : T.b[8 + k / 2]; quad(); break;
    default: return false;
  }
  return true;
}

static bool taken(const Ctx& c, Insn i) {
  using enum Op;
  s64 s = s64(c.r[i.rs()].d[0]), t = s64(c.r[i.rt()].d[0]);
  bool f = c.fcr31 >> 23 & 1;
  switch (i.op) {
    case BEQ: case BEQL: return s == t;
    case BNE: case BNEL: return s != t;
    case BLEZ: case BLEZL: return s <= 0;
    case BGTZ: case BGTZL: return s > 0;
    case BLTZ: case BLTZL: case BLTZAL: case BLTZALL: return s < 0;
    case BGEZ: case BGEZL: case BGEZAL: case BGEZALL: return s >= 0;
    case BC1T: case BC1TL: return f;
    default: return !f;
  }
}

// Fetches from live guest memory, so code that was moved or overwritten after translation shows up as a mismatch.
static void interpret(Ctx& c) {
  auto fetch = [&](u32 pc) { u32 w = 0xFFFFFFFFu; if (u8* p = pc & 3 ? nullptr : c.map(pc, 4)) std::memcpy(&w, p, 4); return decode(w); };
  auto one = [&](u32 pc) {
    Insn i = fetch(pc);
    if (gProbeTo || !gWatch.empty()) [[unlikely]] watch(c, i, pc);
    if (i.hasDelay() || !step(c, i)) { c.halt(Stop::Unsupported, pc, u32(i.op)); return false; }
    gOps.insert(i.op);
    return true;
  };
  bool entered = true;  // control arrived by a transfer, so the target must be a known block
  while (true) {
    if (entered && c.stop != Stop::None) return;  // like native code, a fault inside a block unwinds at the block's end
    if (entered && eeKernelPc(c)) continue;
    if (entered && !ee_lookup(c.pc)) { c.halt(c.pc == kSentinel ? Stop::Returned : Stop::Undiscovered, c.pc); return; }
    entered = false;
    if (ee_lookup(c.pc)) {
      if (!c.block(c.pc)) { entered = true; continue; }
      gBlocks.insert(c.pc);
      if (gProbeTo && probing(c) && std::binary_search(ee_functions, ee_functions + ee_function_count, c.pc)) gEntered[c.pc]++;
      gLast.push_back(c.pc);
      if (gLast.size() > 8) gLast.pop_front();
    }
    u32 pc = c.pc, next = pc + 4;
    Insn i = fetch(pc);
    if (i.op == Op::SYSCALL) {
      gOps.insert(i.op);
      if (gProbeTo && probing(c)) { auto& s = gSites[{pc, c.r[3].w[0]}]; s.n++; s.ea = c.r[4].w[0]; s.last = c.r[5].w[0]; }
      eeSyscall(c, pc);
      next = c.pc;
    } else if (i.op == Op::ERET) {
      gOps.insert(i.op);
      eret(c);
      next = c.pc;
    } else if (i.op == Op::BREAK) {
      gOps.insert(i.op);
      c.halt(Stop::Break, pc);
      return;
    } else if (!i.hasDelay()) {
      if (!one(pc)) return;
      c.pc = next;
      continue;
    } else {
      gOps.insert(i.op);
      next = pc + 8;
      if (i.isBranch()) {
        bool b = taken(c, i);
        if (i.isLinkBranch()) put32(c, 31, pc + 8);
        if ((b || !i.isLikely()) && !one(pc + 4)) return;
        if (b) next = i.branch(pc);
      } else {
        next = i.op == Op::J || i.op == Op::JAL ? i.jump(pc) : c.r[i.rs()].w[0];
        if (i.op == Op::JAL) put32(c, 31, pc + 8);
        if (i.op == Op::JALR) put32(c, i.rd(), pc + 8);
        if (!one(pc + 4)) return;
      }
    }
    c.pc = next;
    entered = true;
  }
}

static void runNative(Ctx& c) {
  while (c.stop == Stop::None) {
    if (eeKernelPc(c)) continue;
    Fn f = ee_lookup(c.pc);
    if (!f) c.halt(c.pc == kSentinel ? Stop::Returned : Stop::Undiscovered, c.pc);
    else f(c);
  }
}

// Long runs keep one chained hash of all block hashes per display field, because eight bytes per block would not fit in memory.
static std::map<const Ctx*, std::vector<u64>> gFields;
static void foldField(Ctx& c) {
  auto& f = gFields[&c];
  u64 h = f.empty() ? 1 : f.back();
  for (u64 v : c.trace) h = mix(h, v);
  f.push_back(mix(h, c.trace.size())); c.trace.clear();
}

static bool compare(const Ctx& a, const Ctx& b, u32 fn) {
  size_t n = std::min(a.trace.size(), b.trace.size()), k = 0;
  while (k < n && a.trace[k] == b.trace[k]) k++;
  const auto &fa = gFields[&a], &fb = gFields[&b];
  size_t field = 0;
  while (field < std::min(fa.size(), fb.size()) && fa[field] == fb[field]) field++;
  const bool fields = fa == fb;
  if (!fields) std::printf("MISMATCH first in field %zu; run again with BUDGET below 100000000 or a lower FIELDS to find the block\n", field);
  else if (!fa.empty()) std::printf("every block of %zu fields has the same state hash on both sides\n", fa.size());
  bool same = fields && k == n && a.trace.size() == b.trace.size() && a.stop == b.stop && a.stopPc == b.stopPc && a.stateHash() == b.stateHash() &&
              !std::memcmp(a.ram.get(), b.ram.get(), kRam) && !std::memcmp(a.spad.get(), b.spad.get(), kSpad);
  if (!same)
    std::printf("MISMATCH function=0x%08x block=%zu native=%s@0x%08x reference=%s@0x%08x\n", fn, k, stopName(a.stop), a.stopPc,
                stopName(b.stop), b.stopPc);
  return same;
}

int main(int argc, char** argv) try {
  if (argc < 2) fail("usage: validate <elf> [entry-block-budget] [fuzz-functions] [expected-v0-at-break] [gs-stream-file] [disc.iso]");
  std::fesetround(FE_TOWARDZERO);
  MappedFile file(argv[1]);
  Elf elf(file.bytes());
  if (elf.entry != ee_entry_pc) fail("ELF does not match the generated module");
  std::unique_ptr<MappedFile> image0;
  std::unique_ptr<Iso> disc;
  if (argc > 6) { image0 = std::make_unique<MappedFile>(argv[6]); disc = std::make_unique<Iso>(image0->bytes()); gDisc = disc.get(); }
  s64 budget = argc > 2 ? std::stoll(argv[2]) : 200000;
  u32 fuzz = argc > 3 ? u32(std::stoul(argv[3])) : 0;

  std::vector<u8> image(kRam);
  bool any = false;
  for (auto& s : elf.segs) {
    if (uint64_t(s.va) + s.mem > kRam) fail("segment outside main memory");
    if (s.data.empty()) continue;
    std::memcpy(&image[s.va], s.data.data(), s.data.size());
    any = true;
  }
  if (!any) fail("no loadable segments");

  auto fresh = [&](s64 b) {
    Ctx c;
    std::memcpy(c.ram.get(), image.data(), kRam);
    boot(c);
    c.tracing = true; c.budget = b;
    c.r[31].d[0] = sx(kSentinel);
    c.r[29].d[0] = 0x01FF0000;
    return c;
  };
  if (const char* w = std::getenv("WATCH"))
    for (const char* q = w; q; q = std::strchr(q, ','), q = q ? q + 1 : q) { Watch r{}; if (std::sscanf(q, "%x:%x", &r.lo, &r.hi) == 2) gWatch.push_back(r); }
  PadScript script;
  if (const char* w = std::getenv("INPUT")) { script.parse(w); gPadInput = [&script](u64 field) { return script.at(field); }; }
  if (const char* w = std::getenv("PROBE")) std::sscanf(w, "%llu:%llu", &gProbeFrom, &gProbeTo);
  gImage = image.data();
  Ctx a = fresh(budget), b = fresh(budget);
  a.pc = b.pc = elf.entry;
  a.verbose = true;
  if (const char* dir = std::getenv("CARD"); dir && *dir) for (Ctx* c : {&a, &b}) K(*c).card.load(dir, false);  // read only, the same card for both
  if (const char* f = std::getenv("FIELDS"); f && *f) gStopField = std::stoull(f);
  if (budget >= 100'000'000) gOnField = foldField;
  K(a).gif.begin();
  runNative(a);
  interpret(b);
  bool ok = compare(a, b, elf.entry);
  gOnField = nullptr; gStopField = ~0ull; gFields.clear();
  probeReport(b);
  gWatch.clear(); gProbeTo = 0;
  std::printf("entry: %s blocks=%llu syscalls=%llu mmio=%llu stop=\"%s\" at 0x%08x info=0x%x%s%s\n", ok ? "MATCH" : "FAILED", a.blocks,
              a.syscalls, a.mmio, stopName(a.stop), a.stopPc, a.stopInfo, a.stop == Stop::Unsupported ? " op=" : "",
              a.stop == Stop::Unsupported ? opName(Op(a.stopInfo)) : "");
  std::printf("entry result: v0=0x%llx\n", a.r[2].d[0]);
  if (argc > 4 && std::string(argv[4]) != "-") {
    bool done = a.stop == Stop::Break && a.r[2].w[0] == u32(std::stoul(argv[4], nullptr, 16));
    std::printf("program completed with the expected value: %s\n", done ? "yes" : "NO");
    ok &= done;
  }
  auto& k = K(a);
  std::printf("last blocks:");
  for (u32 pc : gLast) std::printf(" 0x%08x", pc);
  std::printf(" ra=0x%08x thread=%d\n", a.r[31].w[0], k.cur);
  std::set<u32> hit;
  for (u32 pc : gBlocks) if (std::binary_search(ee_functions, ee_functions + ee_function_count, pc)) hit.insert(pc);
  std::printf("coverage: functions compiled=%u entered=%zu, block leaders compiled=%u executed=%zu\n", ee_function_count, hit.size(), ee_table_size, gBlocks.size());
  std::printf("kernel: threads=%zu semaphores=%zu switches=%llu interrupts=%llu vblanks=%llu guest_syscall_handlers=%llu idle_steps=%llu\n", k.threads.size() - 1,
              k.semas.size(), k.switches, k.interrupts, k.vblanks, k.guestHandlers, k.idles);
  std::printf("syscalls:");
  for (auto [n, v] : k.sysHist) std::printf(" 0x%x x%llu", n, v);
  std::printf("\niop: rpc_calls=%llu modules_requested=%llu (none executed) disc_sectors_read=%llu", k.rpcCalls, k.modules, k.discSectors);
  std::printf("\ndma starts:");
  for (int i = 0; i < 10; i++) std::printf(" ch%d=%llu", i, k.dmaRuns[i]);
  std::printf("\ngs: privileged_writes=%llu first_at_block=%llu gif_quadwords=%llu first_at_block=%llu tags=%llu image_qw=%llu prim_writes=%llu vertex_kicks=%llu\n",
              k.gsPriv, k.firstPriv, k.gif.qwords, k.firstGif, k.gif.tags, k.gif.imageQw, k.gif.prims, k.gif.kicks);
  std::printf("gs registers written:");
  for (u32 n = 0; n < 256; n++) if (k.gif.hist[n]) std::printf(" %02x x%llu", n, k.gif.hist[n]);
  std::printf("\nvif: codes=%llu unpacks=%llu vu_upload_bytes=%llu vu_starts=%llu vu_instruction_pairs=%llu gif_packets_from_vu=%llu\n", k.vifCodes, k.unpacks,
              k.vuUpload, k.vuStarts, k.vu.pairs, k.vu.kicks);
  const bool vuOk = vu1Check();
  std::printf("vu1 self-check (self-authored programs): %s\n", vuOk ? "PASS" : "FAIL");
  ok &= vuOk;
  if (k.gif.prims) {
    std::printf("activity per 50 fields (primitives/vertices/image quadwords/VU1 programs):");
    for (size_t i = 0; i < k.activity.size(); i++) std::printf("%s %zu:%llu/%llu/%llu/%llu", i % 5 ? "" : "\n ", i * 50, k.activity[i][0], k.activity[i][1], k.activity[i][2], k.activity[i][3]);
    std::printf("\n");
  }
  if (argc > 5) k.gif.save(argv[5]);

  std::mt19937_64 rng(3);
  u32 bad = 0; u64 blocks = 0; std::map<Stop, u32> stops;
  u32 stride = fuzz && fuzz < ee_function_count ? ee_function_count / fuzz : 1, tried = 0;
  for (u32 k = 0; k < ee_function_count && tried < fuzz; k += stride, tried++) {
    Ctx x = fresh(5000), y = fresh(5000);
    for (int r = 1; r < 29; r++) {
      u64 v = rng();
      x.r[r].d[0] = v & 1 ? 0x01800000 + (v >> 8 & 0x3FFFF0) : sx(u32(v >> 32) >> (v >> 1 & 31));
      x.r[r].d[1] = rng();
      y.r[r] = x.r[r];
    }
    for (int r = 0; r < 32; r++) x.f[r] = y.f[r] = std::bit_cast<u32>(float(s32(u32(rng()))) / 65536.f);
    x.pc = y.pc = ee_functions[k];
    runNative(x);
    interpret(y);
    if (!compare(x, y, ee_functions[k])) bad++;
    blocks += x.blocks; stops[x.stop]++;
  }
  if (fuzz) {
    std::printf("randomised functions: tried=%u mismatched=%u blocks=%llu\n", tried, bad, blocks);
    for (auto [s, n] : stops) std::printf("  ended by %s: %u\n", stopName(s), n);
  }
  std::printf("distinct opcodes executed: %zu\n", gOps.size());
  return ok && !bad ? 0 : 1;
} catch (const std::exception& e) { std::fprintf(stderr, "error: %s\n", e.what()); return 2; }
