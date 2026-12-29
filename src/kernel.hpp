// High-level EE kernel, interrupt, DMA, GIF and SIF model, written from public interface descriptions. Contains no firmware.
// Everything not modelled either stops the run or is counted and reported; nothing is silently pretended to work.
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <map>
#include <set>
#include <string>

#include "card.hpp"
#include "container.hpp"
#include "ee_runtime.hpp"
#include "gif.hpp"
#include "iop.hpp"
#include "ipu.hpp"
#include "pad.hpp"
#include "vu1.hpp"

namespace ee {
inline const Iso* gDisc = nullptr;  // read-only disc image behind the CD/DVD service
inline u64 gStopField = ~0ull;      // ends the run at this display field
inline std::function<void(Ctx&)> gOnField;
inline std::function<void(const s16*, size_t)> gOnSound;  // stereo frames at 48000 Hz, as the sound chip puts them out
inline std::function<void(const std::string&)> gOnSoundProblem;  // each kind of fault of the sound processor once; one that stops it also ends the run
inline u64 gSpent[3]{};  // nanoseconds of real time spent in the image unit, on disc requests and in the sound processor
struct Spent {
  u64& to; std::chrono::steady_clock::time_point from = std::chrono::steady_clock::now();
  explicit Spent(u32 what) : to(gSpent[what]) {}
  ~Spent() { to += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - from).count()); }
};
constexpr u64 kSoundStep = 147456;                       // EE cycles between looks at the sound processor, half a millisecond
constexpr u32 kKernRet = 0xBFFF0000u, kIdle = 0xBFFF0010u;           // pseudo addresses the dispatcher hands to eeKernelPc
constexpr u32 kSysTable = 0x80014000u, kSysStub = 0x80010000u;        // guest-visible syscall table and its default entries
constexpr u32 kTimer3Slot = 0x12C;
constexpr u32 kTimerDiv[] = {2, 32, 512, 18874};                      // EE cycles per tick: bus clock, /16, /256, PAL line
constexpr u32 kIntStack = 0x80080000u, kIopCmd = 0x00018000u, kIopRam = 2u << 20;
constexpr u64 kFrame = 294912000ull / 50, kBlank = kFrame / 12;       // PAL
enum : u32 { ThRun = 1, ThReady = 2, ThWait = 4, ThSuspend = 8, ThDormant = 16 };

struct Regs {
  Q r[32]; u64 hi[2], lo[2]; u32 f[32], acc, fcr31, sa, pc;
  void save(const Ctx& c) {
    std::memcpy(r, c.r, sizeof r); std::memcpy(hi, c.hi, sizeof hi); std::memcpy(lo, c.lo, sizeof lo);
    std::memcpy(f, c.f, sizeof f); acc = c.acc; fcr31 = c.fcr31; sa = c.sa; pc = c.pc;
  }
  void restore(Ctx& c) const {
    std::memcpy(c.r, r, sizeof r); std::memcpy(c.hi, hi, sizeof hi); std::memcpy(c.lo, lo, sizeof lo);
    std::memcpy(c.f, f, sizeof f); c.acc = acc; c.fcr31 = fcr31; c.sa = sa; c.pc = pc;
  }
};
struct SysFrame { u64 ra; u32 pc; };  // return record of a guest-installed syscall handler
struct Thread {
  u32 status = 0, entry = 0, stack = 0, stackSize = 0, gp = 0, attr = 0, option = 0;
  s32 initPrio = 0, prio = 0, wakeups = 0, sema = -1;
  u64 order = 0;
  Regs regs{};
  std::vector<SysFrame> frames;
};
struct Sema { s32 count, max, init; u32 attr, option; bool live; std::deque<int> waiters; };
struct Handler { int id; u32 fn, arg, gp; };
struct Call { u32 fn, a0, a1, gp; };
struct Open { const IsoFile* file = nullptr; u32 at = 0; };
struct SifPacket { std::vector<u32> cmd; u32 dst; std::vector<u32> data; u64 due; };

struct Kernel {
  std::vector<Thread> threads{1};  // index 0 unused
  std::vector<Sema> semas;
  int cur = 1, nextHandler = 1;
  u64 order = 1;
  u32 stackBase = 0, heapEnd = 0, osd = 1u << 4 | 1u << 13 | 1u << 16;
  u8 osd2[4]{};
  std::map<u32, std::vector<Handler>> intc, dmac;
  u32 intcMask = 0, dmacMask = 0, pendIntc = 0, pendDmac = 0;
  bool inInt = false, dispatch = true;
  Regs intRegs{};
  int intThread = 0;
  std::vector<SysFrame> intFrames;
  std::deque<Call> calls;

  std::map<u32, u32> io;  // plain device registers
  u32 intcStat = 0, dStat = 0, csr = 0;
  u64 imr = 0x7F00, nextStart = kFrame, nextEnd = kFrame + kBlank, vblanks = 0, vsyncFlag[2]{};
  u64 timerBase[4]{}, timerDue[4]{~0ull, ~0ull, ~0ull, ~0ull};
  std::map<u64, u32> dmaDone;  // completion time -> channel mask
  Gif gif;
  Vu1 vu;
  Ipu ipu;
  bool ipuLast = false;  // the input chain has reached its last block
  Q ipuHeld{};           // quadword being read from the output FIFO
  u64 ipuIn = 0;         // first half of one being written to the input FIFO
  Card card;
  u64 vifCodes = 0, vuStarts = 0, vuUpload = 0, unpacks = 0, dmaRuns[10]{}, interrupts = 0, switches = 0, guestHandlers = 0, idles = 0, consoleLines = 0;
  std::vector<std::array<u64, 4>> activity;  // per 50 fields: PRIM writes, vertex kicks, image quadwords, VU starts
  u64 counted[4]{};
  std::vector<u32> vif[2];  // unconsumed words
  u64 gsPriv = 0, firstGif = 0, firstPriv = 0;

  std::map<u32, u32> sif;
  std::vector<u8> iop;
  u32 eeCmd = 0, dmaId = 1;
  std::unique_ptr<Iop> sound;  // runs the sound modules, once the game has loaded one
  u64 iopBoot = 0, discSectors = 0, modules = 0, rpcCalls = 0;
  // IOP system memory: first fit in 256-byte units above an assumed 512 KB of resident modules and transport buffers.
  std::map<u32, u32> iopHeap;
  template <class F> void iopGaps(F f) const {
    u32 at = 0x80000;
    for (auto [a, n] : iopHeap) { if (a > at) f(at, a - at); at = a + n; }
    if (at < kIopRam) f(at, kIopRam - at);
  }
  u32 iopAlloc(u32 n) {
    n = (std::max(n, 1u) + 255) & ~255u; u32 hit = 0;
    iopGaps([&](u32 a, u32 room) { if (!hit && room >= n) hit = a; });
    if (hit) iopHeap[hit] = n;
    return hit;
  }
  u32 iopFree(bool largest) const { u32 v = 0; iopGaps([&](u32, u32 room) { v = largest ? std::max(v, room) : v + room; }); return v; }
  std::vector<Open> open{2};  // descriptors 0 and 1 stay unused
  std::deque<SifPacket> replies;
  std::vector<SifPacket> later;  // announced after the current RPC call has been answered
  std::map<u32, u32> servers;  // sid -> IOP buffer
  std::vector<IopModule> iopModules;  // resident set after the last reset
  std::map<std::string, u32> loaded;  // modules the game asked for since, with versions
  std::map<std::string, u32> moduleIds;
  std::map<std::string, std::set<u32>> moduleConstants;
  std::map<u32, Pad> pads;           // open controller ports, by port << 4 | slot
  u32 padSlots = 0, padFrame = 0;
  u32 fsReply[2]{};            // EE buffers registered by the file-service client
  std::map<std::string, u64> notes;
  std::map<u32, u64> sysHist;

  Kernel() { threads.push_back({}); auto& t = threads[1]; t.status = ThRun; t.prio = t.initPrio = 0; sif[4] = 0x70000; sif[2] = kIopCmd; }
};
inline Kernel& K(Ctx& c) { return *static_cast<Kernel*>(c.os.get()); }

inline void boot(Ctx& c) {
  c.os = std::make_shared<Kernel>();
  c.cop0[12] = 0x70030C01;  // interrupts on, as the kernel hands control to a program
  for (u32 n = 0; n < 256; n++) { u32 v = kSysStub + n * 8; std::memcpy(&c.ram[(kSysTable & 0x1FFFFFFF) + n * 4], &v, 4); }
  c.nextEvent = kFrame / 8;
}

template <class... A> void note(Ctx& c, const char* f, A... a) {
  char b[256]; std::snprintf(b, sizeof b, f, a...);
  static const u64 from = std::getenv("NOTES") ? std::strtoull(std::getenv("NOTES"), nullptr, 10) : 0;
  static u32 shown = 0;
  if (!K(c).notes[b]++ && c.verbose && c.blocks >= from && shown < 400) { shown++; std::printf("  [%llu] %s\n", c.blocks, b); }
}
inline void ret(Ctx& c, s64 v) { c.r[2].d[0] = u64(v); }
inline void soon(Ctx& c, u64 at) { u64 b = at <= c.cycles() ? c.blocks + 1 : c.blocks + (at - c.cycles() + 7) / 8; c.nextEvent = std::min(c.nextEvent, b); }

// Threads ------------------------------------------------------------------------------------------------------------
inline void ready(Kernel& k, int id) { auto& t = k.threads[id]; t.status = (t.status & ThSuspend) ? ThSuspend : ThReady; t.order = k.order++; t.sema = -1; }
// Switches when the running thread is no longer the best choice. True when c.pc changed owner.
inline bool reschedule(Ctx& c) {
  auto& k = K(c);
  if (k.inInt || !k.dispatch) return false;
  int best = 0;
  for (int i = 1; i < int(k.threads.size()); i++) {
    auto& t = k.threads[i];
    if (t.status != ThReady && t.status != ThRun) continue;
    if (!best || t.prio < k.threads[best].prio ||
        (t.prio == k.threads[best].prio && k.threads[best].status != ThRun && (t.status == ThRun || t.order < k.threads[best].order))) best = i;
  }
  if (best && best == k.cur) { k.threads[best].status = ThRun; return false; }
  if (k.cur) { auto& t = k.threads[k.cur]; t.regs.save(c); if (t.status == ThRun) t.status = ThReady; }
  k.cur = best; k.switches++;
  if (!best) { c.pc = kIdle; return true; }
  k.threads[best].status = ThRun;
  k.threads[best].regs.restore(c);
  return true;
}
inline void startThread(Kernel& k, int id, u32 arg) {
  auto& t = k.threads[id];
  t.regs = {}; t.regs.fcr31 = 0x01000001; t.regs.pc = t.entry; t.frames.clear();
  t.regs.r[4].d[0] = sx(arg); t.regs.r[28].d[0] = sx(t.gp);
  t.regs.r[29].d[0] = sx(t.stack + t.stackSize - 0x2A0); t.regs.r[31].d[0] = sx(kSentinel);
  t.prio = t.initPrio; t.wakeups = 0; ready(k, id);
}

// GIF / VIF / DMA ----------------------------------------------------------------------------------------------------
inline void gsEvents(Ctx& c) {
  auto& k = K(c);
  u32 raised = 0;
  if (k.gif.signal) { k.csr |= 1; raised |= 1; k.io[0x12001080] = u32(k.gif.signalV); }
  if (k.gif.finish) { k.csr |= 2; raised |= 2; }
  k.gif.signal = k.gif.finish = false;
  if (raised & ~u32(k.imr >> 8)) { k.intcStat |= 1; k.pendIntc |= 1; soon(c, c.cycles() + 64); }
}
inline void gifFeed(Ctx& c, u64 lo, u64 hi) {
  auto& k = K(c);
  if (!k.gif.qwords) { k.firstGif = c.blocks; note(c, "first GIF quadword reaches the GS path"); }
  k.gif.qword(lo, hi);
}
// A packet kicked by VU1: tags and their data are read from its data memory, wrapping, until a tag ends the packet.
inline void vuKick(Ctx& c, u32 at) {
  auto& vu = K(c).vu;
  auto next = [&] { u64 v[2]; std::memcpy(v, &vu.data[(at++ & 0x3FF) * 16], 16); gifFeed(c, v[0], v[1]); return std::pair{v[0], v[1]}; };
  for (u32 used = 0; used < 1024;) {
    u64 tag = next().first; u32 loops = tag & 0x7FFF, form = tag >> 58 & 3, regs = tag >> 60 ? u32(tag >> 60) : 16;
    u32 n = form == 0 ? loops * regs : form == 1 ? (loops * regs + 1) / 2 : loops;
    for (u32 i = 0; i < n; i++) next();
    used += 1 + n;
    if (tag >> 15 & 1) return;
  }
  note(c, "VU1 packet longer than its data memory");
}
inline void vuStart(Ctx& c) {
  auto& k = K(c);
  k.vuStarts++; k.vu.begin();
  if (!k.vu.run([&](u32 at) { vuKick(c, at); })) {
    note(c, "VU1 program stopped at 0x%04x, instruction word 0x%08x not implemented", k.vu.badPc, k.vu.badOp);
    c.halt(Stop::Unsupported, k.vu.badPc, 0);
  }
  gsEvents(c);
}
inline void vifRun(Ctx& c, int n) {
  auto& k = K(c); auto& w = k.vif[n];
  size_t p = 0;
  while (p < w.size()) {
    u32 code = w[p], cmd = code >> 24 & 0x7F, num = code >> 16 & 255, imm = code & 0xFFFF; size_t len = 0;
    if (cmd == 0x20) len = 1; else if (cmd == 0x30 || cmd == 0x31) len = 4;
    else if (cmd == 0x4A) len = (num ? num : 256) * 2;
    else if (cmd == 0x50 || cmd == 0x51) len = size_t(imm ? imm : 65536) * 4;
    else if (cmd >= 0x60) {
      u32 vl = cmd & 3, vn = cmd >> 2 & 3, cnt = num ? num : 256, cy = k.io[0x10003C40 - (n ? 0 : 0x400)], cl = cy & 255, wl = cy >> 8 & 255;
      if (wl > cl && wl) cnt = cl * (cnt / wl) + std::min(cnt % wl, cl);
      len = vl == 3 && vn == 3 ? (cnt * 16 + 31) / 32 : (((32u >> vl) * (vn + 1)) * cnt + 31) / 32;
    }
    if (p + 1 + len > w.size()) break;
    k.vifCodes++;
    if (cmd == 0x01) { k.io[0x10003C40 - (n ? 0 : 0x400)] = imm; if (n) { k.vu.cl = imm & 255; k.vu.wl = imm >> 8; } }
    else if (!n && (cmd == 0x14 || cmd == 0x15 || cmd == 0x17)) { note(c, "VU0 microprogram start requested: not implemented"); c.halt(Stop::Unsupported, imm, 0); }
    else if (cmd == 0x4A) {
      k.vuUpload += len * 4;
      if (n) {
        ++k.vu.epoch;
        const size_t start = (imm * 8) & 0x3FFF, bytes = len * 4;
        const size_t first = std::min(bytes, 0x4000 - start);
        std::memcpy(&k.vu.micro[start], &w[p + 1], first);
        if (first < bytes) std::memcpy(&k.vu.micro[0], &w[p + 1 + first / 4], bytes - first);
      } else note(c, "VU0 microprogram uploaded: not used");
    } else if (cmd >= 0x60) {
      k.unpacks++;
      if (n) k.vu.unpack(code, &w[p] + 1); else note(c, "VU0 unpack: not implemented");
    } else if (n && cmd == 0x02) { k.vu.offset = imm & 0x3FF; k.vu.dbf = 0; k.vu.tops = k.vu.base; }
    else if (n && cmd == 0x03) k.vu.base = imm & 0x3FF;
    else if (n && cmd == 0x04) k.vu.itops = imm & 0x3FF;
    else if (n && cmd == 0x05) k.vu.mode = imm & 3;
    else if (n && cmd == 0x14) { k.vu.pc = imm * 8 & 0x3FF8; vuStart(c); }
    else if (n && cmd == 0x15) { k.vu.pc = imm * 8 & 0x3FF8; vuStart(c); }
    else if (n && cmd == 0x17) vuStart(c);
    else if (n && cmd == 0x20) k.vu.mask = w[p + 1];
    else if (n && (cmd == 0x30 || cmd == 0x31)) std::memcpy(cmd == 0x30 ? k.vu.row : k.vu.col, &w[p + 1], 16);
    else if (cmd == 0x50 || cmd == 0x51) {
      for (size_t q = 0; q < len; q += 4) gifFeed(c, w[p + 1 + q] | u64(w[p + 2 + q]) << 32, w[p + 3 + q] | u64(w[p + 4 + q]) << 32);
      gsEvents(c);
    } else if (cmd > 0x17 && cmd != 0x20 && cmd != 0x30 && cmd != 0x31) note(c, "VIF%d unknown code 0x%02x", n, cmd);
    p += 1 + len;
  }
  w.erase(w.begin(), w.begin() + long(p));
}
// Moves IPU data and runs its current command until nothing can advance. The input FIFO holds eight quadwords, and a command that
// needs more takes them one at a time, so the transfer registers always tell the client how far the unit has read.
inline void ipuRun(Ctx& c) {
  Spent spent(0); auto& k = K(c); auto& u = k.ipu;
  constexpr u32 to = 0x1000B400, from = 0x1000B000;
  auto finish = [&](u32 ch, u32 base) { k.io[base] &= ~0x100u; k.dStat |= 1u << ch; k.pendDmac |= 1u << ch; soon(c, c.cycles() + 64); };
  auto fetch = [&]() -> bool {  // one quadword into the unit, following the source chain
    u32 &chcr = k.io[to], &madr = k.io[to + 0x10], &qwc = k.io[to + 0x20], &tadr = k.io[to + 0x30];
    for (u32 n = 0; n < 4096; n++) {
      if (!(chcr & 0x100)) return false;
      if (qwc & 0xFFFF) {
        u8* p = madr >> 31 ? c.map(0x70000000 | (madr & 0x3FF0), 16) : c.map(madr & 0x1FFFFFF0, 16);
        if (!p) { c.halt(Stop::Fault, madr, 5); return false; }
        Q q; std::memcpy(&q, p, 16); u.in.push_back(q); madr += 16; qwc--;
        if (!(qwc & 0xFFFF) && ((chcr >> 2 & 3) != 1 || k.ipuLast)) finish(4, to);
        return true;
      }
      if ((chcr >> 2 & 3) != 1 || k.ipuLast) { finish(4, to); return false; }
      u8* t = c.map(tadr & 0x1FFFFFF0, 16);
      if (!t) { c.halt(Stop::Fault, tadr, 6); return false; }
      u32 w[2]; std::memcpy(w, t, 8);
      const u32 id = w[0] >> 28 & 7;
      chcr = (chcr & 0xFFFF) | (w[0] & 0xFFFF0000); qwc = w[0] & 0xFFFF;
      if (id == 5 || id == 6) { note(c, "IPU input chain with calls: not implemented"); c.halt(Stop::Unsupported, tadr, id); return false; }
      if (id == 0 || id == 3 || id == 4) { madr = w[1]; tadr += 16; }
      else { madr = tadr + 16; tadr = id == 2 ? w[1] : madr + qwc * 16; }
      k.ipuLast = id == 0 || id == 7 || (w[0] >> 31 && chcr & 0x80);
    }
    return false;
  };
  for (bool moved = true; moved && c.stop == Stop::None;) {
    moved = false;
    while (u.in.size() < 8 + u.fp && fetch()) moved = true;
    if (u.busy) { if (u.step()) moved = true; else if (fetch()) moved = true; }
    u32 &chcr = k.io[from], &madr = k.io[from + 0x10], &qwc = k.io[from + 0x20];
    while (chcr & 0x100 && !u.out.empty() && qwc & 0xFFFF) {
      u8* p = c.map(madr >> 31 ? 0x70000000 | (madr & 0x3FF0) : madr & 0x1FFFFFF0, 16);
      if (!p) { c.halt(Stop::Fault, madr, 5); return; }
      std::memcpy(p, &u.out.front(), 16); u.out.pop_front(); madr += 16; qwc--; moved = true;
      if (!(qwc & 0xFFFF)) finish(3, from);
    }
    if (u.finished) { u.finished = false; k.intcStat |= 1u << 8; k.pendIntc |= 1u << 8; if (k.intcMask >> 8 & 1) soon(c, c.cycles() + 64); }
  }
}
inline void dmaStart(Ctx& c, u32 ch, u32 base) {
  auto& k = K(c);
  u32 &chcr = k.io[base], &madr = k.io[base + 0x10], &qwc = k.io[base + 0x20], &tadr = k.io[base + 0x30];
  k.dmaRuns[ch]++;
  if (ch >= 5 && ch <= 7) return;  // SIF channels are driven through the kernel calls
  if (ch == 3 || ch == 4) { ipuRun(c); return; }  // these two move data only as fast as the unit takes or makes it
  auto ptr = [&](u32 a, u32 q) -> u8* { return a >> 31 ? c.map(0x70000000 | (a & 0x3FF0), q * 16) : c.map(a & 0x1FFFFFF0, q * 16); };
  u64 total = 0;
  auto feed = [&](u32 a, u32 q) {
    if (!q) return true;
    total += q;
    if (ch >= 8) {
      u32& sadr = k.io[base + 0x80];
      for (u32 i = 0; i < q; i++, sadr = (sadr + 16) & 0x3FF0) {
        u8 *m = ptr(a + i * 16, 1), *s = &c.spad[sadr & 0x3FF0];
        if (!m) { c.halt(Stop::Fault, a, 5); return false; }
        std::memcpy(ch == 9 ? s : m, ch == 9 ? m : s, 16);
      }
      return true;
    }
    u8* p = ptr(a, q);
    if (!p) { c.halt(Stop::Fault, a, 5); return false; }
    if (ch == 2) for (u32 i = 0; i < q; i++) { u64 v[2]; std::memcpy(v, p + i * 16, 16); gifFeed(c, v[0], v[1]); }
    else { size_t o = k.vif[ch].size(); k.vif[ch].resize(o + q * 4); std::memcpy(&k.vif[ch][o], p, q * 16); }
    return true;
  };
  u32 mode = chcr >> 2 & 3;
  if (!feed(madr, qwc & 0xFFFF)) return;
  if (mode == 0) madr += (qwc & 0xFFFF) * 16;
  qwc = 0;
  if (mode == 2) { note(c, "interleaved DMA on channel %u: treated as unsupported", ch); c.halt(Stop::Unsupported, base, 0); return; }
  if (mode == 1 && ch == 8) { note(c, "destination-chain DMA from scratchpad: unsupported"); c.halt(Stop::Unsupported, base, 1); return; }
  u32 asr[2] = {k.io[base + 0x40], k.io[base + 0x50]}, asp = chcr >> 4 & 3;
  bool more = mode == 1;
  for (u32 n = 0; more; n++) {
    u8* t = ptr(tadr, 1);
    if (!t || n > 1000000) { c.halt(Stop::Fault, tadr, 6); return; }
    u32 w[4]; std::memcpy(w, t, 16);
    u32 q = w[0] & 0xFFFF, id = w[0] >> 28 & 7, addr = w[1], data = addr;
    chcr = (chcr & 0xFFFF) | (w[0] & 0xFFFF0000);
    if ((chcr & 0x40) && ch < 2) { k.vif[ch].push_back(w[2]); k.vif[ch].push_back(w[3]); }
    u32 next = tadr + 16;
    switch (id) {
      case 0: more = false; break;
      case 1: data = tadr + 16; next = data + q * 16; break;
      case 2: data = tadr + 16; next = addr; break;
      case 3: case 4: break;
      case 5: data = tadr + 16; if (asp < 2) asr[asp++] = data + q * 16; next = addr; break;
      case 6: data = tadr + 16; if (asp) next = asr[--asp]; else more = false; break;
      default: data = tadr + 16; more = false;
    }
    if (!feed(data, q)) return;
    madr = data + q * 16;
    if ((w[0] >> 31) && (chcr & 0x80)) more = false;
    tadr = next;
  }
  if (ch < 2) vifRun(c, int(ch));
  gsEvents(c);
  k.dmaDone[c.cycles() + 200 + total * 2] |= 1u << ch;
  soon(c, c.cycles() + 200 + total * 2);
}
inline u32 dmaChannel(u32 p) {
  static constexpr u32 b[] = {0x10008000, 0x10009000, 0x1000A000, 0x1000B000, 0x1000B400, 0x1000C000, 0x1000C400, 0x1000C800, 0x1000D000, 0x1000D400};
  for (u32 i = 0; i < 10; i++) if (p == b[i]) return i;
  return ~0u;
}

// Timers: count, compare interrupt and zero-return. Gates are not modelled.
inline u32 timerCount(Ctx& c, u32 t) {
  auto& k = K(c); u32 b = 0x10000000 + t * 0x800, m = k.io[b + 0x10];
  return m & 0x80 ? u32((c.cycles() - k.timerBase[t]) / kTimerDiv[m & 3]) & 0xFFFF : k.io[b];
}
inline void timerPlan(Ctx& c, u32 t) {
  auto& k = K(c); u32 b = 0x10000000 + t * 0x800, m = k.io[b + 0x10];
  k.timerDue[t] = ~0ull;
  if (m & 4) note(c, "timer %u uses a gate: not modelled", t);
  if ((m & 0x180) != 0x180) return;  // counting with the compare interrupt on
  u32 left = (k.io[b + 0x20] - timerCount(c, t)) & 0xFFFF;
  k.timerDue[t] = c.cycles() + u64(left ? left : 65536) * kTimerDiv[m & 3];
  soon(c, k.timerDue[t]);
}
inline void timerWrite(Ctx& c, u32 t, u32 reg, u32 v) {
  auto& k = K(c); u32 b = 0x10000000 + t * 0x800, now = timerCount(c, t);
  if (reg == 0x10) { v = (v & 0x3FF) | (k.io[b + 0x10] & 0xC00 & ~v); k.io[b] = now; }
  if (reg == 0x00) now = v & 0xFFFF;
  k.io[b + reg] = v;
  if (reg < 0x20) k.timerBase[t] = c.cycles() - u64(now) * kTimerDiv[k.io[b + 0x10] & 3];
  timerPlan(c, t);
}
inline void timerFire(Ctx& c, u32 t) {
  auto& k = K(c); u32 b = 0x10000000 + t * 0x800;
  k.io[b + 0x10] |= 0x400; k.intcStat |= 512u << t; k.pendIntc |= 512u << t;
  if (k.io[b + 0x10] & 0x40) k.timerBase[t] = c.cycles();
  timerPlan(c, t);
}

inline u64 eeMmioReadImpl(Ctx& c, u32 p) {
  auto& k = K(c);
  if (p >= 0x11008000 && p < 0x11010000) {
    u64 v = 0; p &= 0x7FFF;
    std::memcpy(&v, &(p < 0x4000 ? k.vu.micro : k.vu.data)[p & 0x3FFF], std::min(8u, 0x4000 - (p & 0x3FFF)));
    return v;
  }
  if (p >= 0x11000000 && p < 0x11008000) note(c, "read of VU0 memory: not modelled");
  if (p < 0x10002000 && (p & 0x7F0) == 0) {
    return timerCount(c, p >> 11 & 3);
  }
  switch (p) {
    case 0x1000F000: return k.intcStat;
    case 0x1000F010: return k.intcMask;
    case 0x1000E010: return k.dStat;
    case 0x10002000: return k.ipu.data | u64(k.ipu.busy) << 63;
    case 0x10002010: return (k.ipu.ctrl & 0x7FFFFF00) | std::min<u32>(8, u32(k.ipu.in.size()) - k.ipu.fp) | std::min<u32>(8, u32(k.ipu.out.size())) << 4 | u32(k.ipu.busy) << 31;
    case 0x10002020: return k.ipu.bp | std::min<u32>(8, u32(k.ipu.in.size()) - k.ipu.fp) << 8 | k.ipu.fp << 16;
    case 0x10002030: return k.ipu.top | u64(k.ipu.busy) << 63;
    case 0x10007000: if (!k.ipu.out.empty()) { k.ipuHeld = k.ipu.out.front(); k.ipu.out.pop_front(); } return k.ipuHeld.d[0];
    case 0x10007008: return k.ipuHeld.d[1];
    case 0x10003020: return 0;                       // GIF idle, FIFO empty
    case 0x10003800: case 0x10003C00: return 0;      // VIF idle
    case 0x1000F520: return k.io[0x1000F590];        // D_ENABLER mirrors D_ENABLEW
    case 0x12001000: return k.csr | 0x551B4000u | u32(k.vblanks & 1) << 13;
  }
  if (p >= 0x10003000 && p < 0x10008000) note(c, "read of unmodelled VIF/GIF register 0x%08x", p);
  if (p >= 0x10002000 && p < 0x10003000) note(c, "read of unmodelled IPU register 0x%08x", p);
  auto i = k.io.find(p);
  return i == k.io.end() ? 0 : i->second | (p >> 24 == 0x12 && k.io.count(p + 4) ? u64(k.io[p + 4]) << 32 : 0);
}
inline void eeMmioWriteImpl(Ctx& c, u32 p, u64 v, u32 size) {
  auto& k = K(c);
  if (p >= 0x11008000 && p < 0x11010000) {
    if (p < 0x1100C000) ++k.vu.epoch;
    std::memcpy(&(p < 0x1100C000 ? k.vu.micro : k.vu.data)[p & 0x3FFF & ~(size - 1)], &v, size);
    return;
  }
  if (p >= 0x11000000 && p < 0x11008000) note(c, "write to VU0 memory: not modelled");
  if (p >= 0x12000000) {
    if (!k.gsPriv++) { k.firstPriv = c.blocks; note(c, "first GS privileged register write"); }
    if (p == 0x12001000) { if (v & 0x200) k.csr = 0; k.csr &= ~u32(v & 0x1F); return; }
    if (p == 0x12001010) k.imr = v;
    k.io[p] = u32(v);
    if (size == 8) k.io[p + 4] = u32(v >> 32);
    return;
  }
  if (p >= 0x10006000 && p < 0x10006010) {  // GIF FIFO, written as quadwords
    if (p & 8) { gifFeed(c, k.io[0x10006000] | u64(k.io[0x10006004]) << 32, v); gsEvents(c); }
    else { k.io[0x10006000] = u32(v); k.io[0x10006004] = u32(v >> 32); }
    return;
  }
  if (p == 0x10002000) { k.ipu.command(u32(v)); ipuRun(c); return; }
  if (p == 0x10002010) {
    if (v >> 30 & 1) { k.ipu.reset(); k.intcStat &= ~(1u << 8); }
    else k.ipu.ctrl = (k.ipu.ctrl & 0x3F00) | (u32(v) & 0x07F30000) | (k.ipu.ctrl & ~u32(v) & 0xC000);  // the pattern is read-only, the two flags clear
    return;
  }
  if (p == 0x10007010 || p == 0x10007018) {
    if (p & 8) { k.ipu.in.push_back({{k.ipuIn, v}}); ipuRun(c); } else k.ipuIn = v;
    return;
  }
  if (p >= 0x10004000 && p < 0x10006000) {  // VIF FIFOs
    int n = p >= 0x10005000;
    k.vif[n].push_back(u32(v)); if (size == 8) k.vif[n].push_back(u32(v >> 32));
    if (p & 8) vifRun(c, n);
    return;
  }
  switch (p) {
    case 0x1000F000: k.intcStat &= ~u32(v); return;
    case 0x1000F010: k.intcMask ^= u32(v); return;
    case 0x1000E010: k.dStat = (k.dStat & ~u32(v & 0xFFFF)) ^ u32(v & 0xFFFF0000); return;
  }
  if (p < 0x10002000 && (p & 0x7F0) <= 0x30) { timerWrite(c, p >> 11 & 3, p & 0x7F0, u32(v)); return; }
  k.io[p] = u32(v);
  if (u32 ch = dmaChannel(p); ch != ~0u && (v & 0x100)) {
    if (ch == 4) { const u32 id = u32(v) >> 28 & 7; k.ipuLast = k.io[p + 0x20] & 0xFFFF && (id == 0 || id == 7); }  // a resumed chain continues from its last tag
    dmaStart(c, ch, p);
  }
}
// The four entry points called by generated code are emitted here, so this header belongs in exactly one translation unit.
u64 eeMmioRead(Ctx& c, u32 a, u32) {
  c.skipped += 64;  // an uncached register read stalls the core for tens of cycles
  if (c.nextEvent != ~0ull) c.nextEvent = std::max(c.blocks + 1, c.nextEvent - std::min<u64>(c.nextEvent, 8));
  return eeMmioReadImpl(c, a & 0x1FFFFFFF);
}
void eeMmioWrite(Ctx& c, u32 a, u64 v, u32 size) { eeMmioWriteImpl(c, a & 0x1FFFFFFF, v, size); }

// SIF ----------------------------------------------------------------------------------------------------------------
// The IOP side of the command and RPC transport. Services exist only where listed in rpcServe; a bind to anything else gets
// the same "not registered" answer a real IOP gives, and is reported.
inline bool rpcKnown(u32 sid) {
  return sid == 0x80000592 || sid == 0x80000593 || sid == 0x80000595 || sid == 0x80000597 || sid == 0x8000059A || sid == 0x8000059C ||
         sid == 0x80000001 || sid == 0x80000006 || sid == 0x80000003;
}
// A loaded module owns a service when its code builds the service number.
inline std::string rpcOwner(const Kernel& k, u32 sid) {
  for (auto& [name, ids] : k.moduleConstants) if (ids.count(sid)) return name;
  return "";
}
// Services that exist only once the game has loaded the module providing them.
inline bool rpcLoaded(const Kernel& k, u32 sid) {
  return !rpcOwner(k, sid).empty();
}
inline void sifReply(Ctx& c, SifPacket p);
// The controller and card modules are replaced by services here. Every other module the game uploads is executed.
inline bool moduleReplaced(const std::string& name) { return name == "sio2man" || name == "padman" || name == "mcman" || name == "mcserv"; }
// Without its sound processor the game would wait forever for answers, so the run ends when that has stopped.
inline void soundFaults(Ctx& c) {
  auto& k = K(c);
  if (!k.sound->faults(k.notes, gOnSoundProblem)) c.halt(Stop::Rpc, k.sound->c.pc);
}
// Lets the sound processor catch up with the EE and hands on what it played.
inline void soundRun(Ctx& c) {
  auto& k = K(c);
  if (!k.sound) return;
  Spent spent(2); auto& s = *k.sound;
  s.run(c.cycles() / 8);
  soundFaults(c);
  if (gOnSound && !s.spu.out.empty()) gOnSound(s.spu.out.data(), s.spu.out.size() / 2);
  s.spu.out.clear();
}
inline bool soundModule(Ctx& c, Bytes file, const IopModule& m, u32 base, const std::string& args) {
  auto& k = K(c);
  if (!k.sound) {
    k.sound = std::make_unique<Iop>(k.iop, c.cycles() / 8);
    auto& s = *k.sound;
    s.alloc = [&k](u32 n) { return k.iopAlloc(n); };
    s.release = [&k](u32 at) { k.iopHeap.erase(at); };
    s.toEe = [&c](u32 dst, const u8* from, u32 n) { dst &= 0x1FFFFFFF; if (u64(dst) + n <= kRam) std::memcpy(&c.ram[dst], from, n); else note(c, "sound processor writes outside EE memory"); };
    s.fromEe = [&c](u32 src, u8* to, u32 n) { src &= 0x1FFFFFFF; if (u64(src) + n <= kRam) std::memcpy(to, &c.ram[src], n); else note(c, "sound processor reads outside EE memory"); };
    s.reply = [&c, &k](const Iop::Request& q, u32 result) {
      std::vector<u32> data(result ? (q.room + 3) / 4 : 0);
      if (u8* p = k.sound->at(result, u32(data.size() * 4)); p && !data.empty()) std::memcpy(data.data(), p, data.size() * 4);
      if (q.mode) sifReply(c, {{64, 0, 0x80000008, 0, q.words[0], q.words[1], q.words[2], q.words[3], 0x8000000A, q.sid, k.servers[q.sid], 0, 0, 0, 0, 0}, q.recv, std::move(data), 0});
      else {
        if (!data.empty() && u64(q.recv) + data.size() * 4 <= kRam) std::memcpy(&c.ram[q.recv], data.data(), data.size() * 4);
        if (q.packet + 28 <= kRam) { std::memset(&c.ram[q.packet + 16], 0, 4); std::memset(&c.ram[q.packet + 24], 0, 4); }  // no reply wanted: release the packet
      }
    };
  }
  const bool started = k.sound->start(file, base, m.memory, args);
  soundFaults(c);
  return started;
}
// Returns false for functions that are not modelled. `in` is the request, `out` the reply already sized by the caller.
inline bool rpcServe(Ctx& c, u32 sid, u32 fn, const u8* in, std::vector<u32>& out) {
  Spent spent(1); auto& k = K(c);
  auto arg = [&](u32 i) { u32 v; std::memcpy(&v, in + i * 4, 4); return v; };
  auto set = [&](u32 i, u32 v) { if (i < out.size()) out[i] = v; };
  // Answers with the release number of the resident module, which clients compare with their own.
  auto release = [&](const char* file) {
    for (auto& m : k.iopModules) if (m.file == file && !m.releases.empty()) { std::memcpy(out.data(), m.releases.begin()->data() + 8, 4); return true; }
    return false;
  };
  switch (sid) {
    case 0x80000592: set(0, 1); set(1, 0x200); set(2, 0x200); set(3, 0); return true;  // sceCdInit
    case 0x8000059A: case 0x8000059C: set(0, gDisc ? 2 : 6); return true;  // sceCdDiskReady: complete / not ready
    case 0x80000593:
      if (fn == 1 && out.size() > 3) {  // clock in BCD. Starts at a fixed date so runs are repeatable; advances with emulated time.
        u32 s = u32(c.cycles() / 294912000), v[] = {0, s % 60, s / 60 % 60, s / 3600 % 24, 0, 1, 1, 5};  // status, time, pad, 1 January 2005
        set(0, 1);
        for (u32 i = 0; i < 8; i++) reinterpret_cast<u8*>(out.data())[4 + i] = u8(v[i] / 10 << 4 | v[i] % 10);
        return true;
      }
      if (fn == 3) { set(0, gDisc ? 0x14 : 0); return true; }  // PS2 DVD
      if (fn == 4) { set(0, 0); return true; }                 // no error
      if (fn == 0x22) { set(0, 1); return true; }              // sceCdMmode
      return false;
    case 0x80000595: {
      if (fn == 5 || fn == 6 || fn == 7 || fn == 8) { set(0, 1); return true; }  // seek, standby, stop, pause
      if (fn == 14) { set(0, gDisc ? 2 : 6); return true; }                      // disk ready: complete / not ready
      if (fn != 1 || !gDisc) return false;
      u32 lsn = arg(0), n = arg(1), dst = arg(2) & 0x1FFFFFFF, intr = arg(4) & 0x1FFFFFFF;
      if ((arg(3) >> 16 & 255) || u64(dst) + u64(n) * 2048 > kRam || u64(lsn) + n > gDisc->imageSectors()) return false;
      note(c, "disc read lsn=%u sectors=%u to 0x%08x", lsn, n, dst);
      for (u32 i = 0; i < n; i++) std::memcpy(&c.ram[dst + i * 2048], gDisc->sector(lsn + i).data(), 2048);
      if (intr && intr + 16 <= kRam) std::memset(&c.ram[intr], 0, 16);  // no unaligned head or tail left for the client to copy
      k.discSectors += n; set(0, 1);
      return true;
    }
    case 0x80000597: {  // sceCdSearchFile: file record, 256-byte path, client address of the record
      const u32 at = 36; std::string path(reinterpret_cast<const char*>(in + at), strnlen(reinterpret_cast<const char*>(in + at), 256));
      const IsoFile* f = gDisc ? gDisc->find(path) : nullptr;
      note(c, "disc search \"%s\": %s", path.c_str(), f ? "found" : "not found");
      u32 dst = arg((at + 256) / 4) & 0x1FFFFFFF;
      if (f && dst + 32 <= kRam) {
        char name[16]{}; std::string base = f->path.substr(f->path.rfind('/') + 1); std::memcpy(name, base.data(), std::min<size_t>(15, base.size()));
        std::memcpy(&c.ram[dst], &f->lba, 4); std::memcpy(&c.ram[dst + 4], &f->size, 4); std::memcpy(&c.ram[dst + 8], name, 16);
      }
      set(0, f != nullptr);
      return true;
    }
    case 0x80000001: {  // file service, disc device only
      if (fn == 255) {  // init: the client registers its reply buffers and checks the module's release number
        k.fsReply[0] = arg(0) & 0x1FFFFFFF; k.fsReply[1] = arg(1) & 0x1FFFFFFF;
        return release("FILEIO");
      }
      // Release 2800 is asynchronous. A request starts with the client's semaphore, result address and result size; the call itself
      // only acknowledges. The outcome is written to the registered buffer and announced with SIF command 0x80000011,
      // one of the two the client registers handlers for.
      if (!k.fsReply[0]) return false;
      auto file = [&]() -> Open* { return arg(3) < k.open.size() && k.open[arg(3)].file ? &k.open[arg(3)] : nullptr; };
      u32 result = 0, moved = 0;
      if (fn == 0) {
        std::string path(reinterpret_cast<const char*>(in + 20), strnlen(reinterpret_cast<const char*>(in + 20), 1024));
        size_t colon = path.find(':');
        const IsoFile* f = gDisc && path.rfind("cdrom", 0) == 0 && colon != path.npos ? gDisc->find(path.substr(colon + 1)) : nullptr;
        note(c, "file open \"%s\" flags=0x%x: %s", path.c_str(), arg(3), f ? "found" : "not found");
        if (f) { k.open.push_back({f, 0}); result = u32(k.open.size() - 1); } else result = u32(-2);
      } else if (fn == 1) {
        auto o = file(); if (o) o->file = nullptr; else result = u32(-9);
      } else if (fn == 2) {
        auto o = file(); u32 dst = arg(4) & 0x1FFFFFFF;
        note(c, "file read descriptor=%u to=0x%08x size=%u", arg(3), arg(4), arg(5));
        if (!o) result = u32(-9);
        else {
          u32 n = result = std::min(arg(5), o->file->size - std::min(o->at, o->file->size));
          if (u64(dst) + n > kRam) return false;
          for (u32 i = 0; i < n;) {
            u32 at = o->at + i, part = std::min(n - i, 2048 - at % 2048);
            std::memcpy(&c.ram[dst + i], gDisc->sector(o->file->lba + at / 2048).data() + at % 2048, part); i += part;
          }
          o->at += n; moved = n;
        }
      } else if (fn == 4) {
        auto o = file();
        if (!o) result = u32(-9);
        else if (arg(5) > 2) result = u32(-22);
        else result = o->at = arg(4) + (arg(5) == 1 ? o->at : arg(5) == 2 ? o->file->size : 0);
      } else return false;
      set(0, 1);
      k.later.push_back({{16, 0, 0x80000011, 0}, k.fsReply[0], {arg(0), fn, arg(1), arg(2), result, 0, 0, 0}, 20000 + u64(moved) * 54});  // about 5.4 MB/s
      return true;
    }
    case 0x80000100: case 0x80000101: {  // controllers. The driver answers in the request buffer; each command has its own result word.
      u32 cmd = arg(0);
      if (fn != 1 || out.size() < 32) return false;
      std::memcpy(out.data(), in, 128);
      note(c, "pad command 0x%x port=%u slot=%u arguments 0x%x 0x%x", cmd, arg(1), arg(2), arg(3), arg(4));
      auto at = k.pads.find(arg(1) << 4 | arg(2));
      const bool there = at != k.pads.end() && at->first == 0 && gPadInput;
      switch (cmd) {
        case 0x01: k.pads[arg(1) << 4 | arg(2)] = {}; k.pads[arg(1) << 4 | arg(2)].area = arg(4) & 0x1FFFFFFF; set(3, 1); return true;
        case 0x06: if (there) { at->second.mode = arg(3) ? 7 : 4; at->second.busy = 3; } set(5, there); return true;  // main mode by table index
        case 0x07: if (there) std::memcpy(at->second.motor, in + 12, 2); set(5, there); return true;                  // motor levels
        case 0x08: if (there) { std::memcpy(at->second.align, in + 12, 6); at->second.busy = 3; } set(5, there); return true;  // motor assignment
        case 0x09: set(3, there && at->second.mode == 7 ? 0x3FFFF : 0); return true;                                  // buttons with pressure
        case 0x0A: if (there) { at->second.buttons = arg(3) != 0; at->second.busy = 3; } set(4, there); return true;  // report pressure values
        case 0x0C: set(3, 2); return true;  // ports
        case 0x0D: set(3, 1); return true;  // slots per port without a multitap
        case 0x0E: k.pads.erase(arg(1) << 4 | arg(2)); set(3, 1); return true;
        case 0x0F: k.pads.clear(); set(3, 1); return true;
        case 0x10: k.padSlots = arg(4) & 0x1FFFFFFF; set(3, 1); return true;
        case 0x12: set(3, k.loaded["padman"]); return true;
      }
      return false;
    }
    case 0x80000400: {  // memory cards: one virtual card in port 1. Requests are a descriptor or a name block, by function.
      if (fn == 0xFE) { set(0, 0); set(1, k.loaded["mcserv"]); set(2, k.loaded["mcman"]); return true; }
      const bool named = fn == 2 || (fn >= 12 && fn <= 15) || fn == 18;
      const u32 port = named || fn == 20 ? arg(0) : arg(1);
      auto name = [&] { return std::string(reinterpret_cast<const char*>(in + 20), strnlen(reinterpret_cast<const char*>(in + 20), 1023)); };
      auto put = [&](u32 at, const void* p, u32 n) {
        at &= 0x1FFFFFFF;
        if (u64(at) + n > kRam) return false;
        if (n) std::memcpy(&c.ram[at], p, n);
        return true;
      };
      const u32 s = u32(c.cycles() / 294912000), day = 1 + s / 86400 % 28;
      const u64 now = u64(s % 60) << 8 | u64(s / 60 % 60) << 16 | u64(s / 3600 % 24) << 24 | u64(day) << 32 | 1ull << 40 | 2005ull << 48;
      auto& card = k.card;
      s32 r = 0; std::vector<u8> d;
      if (fn != 3 && fn != 4 && fn != 5 && fn != 6 && fn != 10 && (port || !card.present)) r = -11;  // nothing in this port
      if (fn == 1) {  // type 2 is a PS2 card
        u32 v[48]{};
        if (!r) { v[0] = 2; v[1] = card.room(); v[36] = 1; r = card.seen ? 0 : Card::Changed; card.seen = true; }
        if (arg(7) && !put(arg(7), v, sizeof v)) return false;
      } else if (r) {
      } else if (fn == 2) r = card.openFile(name(), arg(2), now);
      else if (fn == 3) r = card.closeFile(arg(0));
      else if (fn == 4) r = card.seek(arg(0), s32(arg(4)), arg(5));
      else if (fn == 5) {  // the bytes go straight to the buffer, so the end block reports nothing left to copy
        r = card.read(arg(0), arg(3), d); u32 none[12]{};
        if (r > 0 && !put(arg(6), d.data(), u32(r))) return false;
        if (arg(7) && !put(arg(7), none, sizeof none)) return false;
      } else if (fn == 6) {  // up to 16 leading bytes travel in the request, the aligned rest is fetched
        u32 head = arg(5), rest = arg(3), at = arg(6) & 0x1FFFFFFF;
        if (head > 16 || u64(at) + rest > kRam) return false;
        r = card.write(arg(0), in + 32, head, now);
        if (r >= 0 && rest) { s32 q = card.write(arg(0), &c.ram[at], rest, now); r = q < 0 ? q : r + q; }
      } else if (fn == 10) r = card.flush(arg(0));
      else if (fn == 12) { std::string old = card.cwd.empty() ? "/" : card.cwd; r = card.chdir(name()); if (arg(4) && !put(arg(4), old.c_str(), u32(old.size() + 1))) return false; }
      else if (fn == 13) { r = card.list(name(), arg(2) != 0, arg(3), d); if (r > 0 && !put(arg(4), d.data(), u32(d.size()))) return false; }
      else if (fn == 14) { u32 at = arg(4) & 0x1FFFFFFF; if (at + 64 > kRam) return false; r = card.info(name(), arg(2), &c.ram[at]); }
      else if (fn == 15) r = card.remove(name());
      else if (fn == 16) r = card.nodes.empty() ? 0 : Card::Denied;  // formatting never discards saves
      else if (fn == 18) r = s32(std::min(card.room() * 2, 1000u));
      else if (fn != 20) return false;
      if (++card.calls <= 2000) note(c, "card call %llu: function %u port=%u%s%s: %d", card.calls, fn, port, named ? " " : "", named ? Card::escape(name()).c_str() : "", r);
      set(0, u32(r));
      return true;
    }
    case 0x80000006:
      if (fn == 0) {
        std::string path(reinterpret_cast<const char*>(in + 8), strnlen(reinterpret_cast<const char*>(in + 8), 252));
        note(c, "IOP module requested: \"%s\" (its code is not executed)", path.c_str());
        k.modules++; set(0, 0x20 + u32(k.modules)); set(1, 0);
        return true;
      }
      if (fn == 6) {  // from a buffer in IOP memory; its size is not part of the request
        u32 at = arg(0) & 0x1FFFFFFF;
        if (at >= kIopRam) return false;
        IopModule m;
        try { m = iopModule(Bytes(k.iop).subspan(at), "buffer"); } catch (const std::exception&) {}
        note(c, "IOP module from buffer 0x%06x args=%u: \"%s\" version %u.%u%s", at, arg(1), m.name.c_str(), m.version >> 8, m.version & 255, moduleReplaced(m.name) ? " (replaced by a built-in service)" : "");
        if (m.name.empty()) { set(0, u32(-201)); return true; }  // illegal object, as the module loader reports
        const u32 base = k.iopAlloc(m.memory);
        if (!base) { set(0, u32(-400)); return true; }  // no memory
        if (!moduleReplaced(m.name)) {
          const u32 n = std::min(arg(1), 252u);
          if (!soundModule(c, Bytes(k.iop).subspan(at), m, base, std::string(reinterpret_cast<const char*>(in + 260), n))) { note(c, "IOP module \"%s\" did not start: not working", m.name.c_str()); return false; }
        }
        k.modules++; set(0, 0x20 + u32(k.modules)); set(1, 0); k.loaded[m.name] = m.version; k.moduleIds[m.name] = 0x20 + u32(k.modules); k.moduleConstants[m.name] = m.constants;
        return true;
      }
      if (fn == 9) {  // look a resident module up by name
        std::string name(reinterpret_cast<const char*>(in + 8), strnlen(reinterpret_cast<const char*>(in + 8), 252));
        auto i = k.moduleIds.find(name);
        note(c, "IOP module lookup \"%s\": %s", name.c_str(), i == k.moduleIds.end() ? "not loaded" : "loaded");
        set(0, i == k.moduleIds.end() ? u32(-202) : i->second);
        return true;
      }
      if (fn == 255) return release("LOADFILE");
      return false;
    case 0x80000003:
      switch (fn) {
        case 1: set(0, k.iopAlloc(arg(0))); return true;
        case 2: set(0, k.iopHeap.erase(arg(0)) ? 0 : u32(-1)); return true;
        case 4: if (arg(0) != 0) return false; set(0, k.iopAlloc(arg(1))); return true;  // lowest-address allocation only
        case 5: set(0, k.iopHeap.erase(arg(0)) ? 0 : u32(-1)); return true;
        case 6: set(0, kIopRam); return true;
        case 7: case 8: set(0, k.iopFree(fn == 7)); return true;
      }
      return false;
  }
  return false;
}
// Queues a command packet for the EE, with data the IOP writes to EE memory just before announcing it. Delivery is in order.
inline void sifReply(Ctx& c, SifPacket p) {
  auto& k = K(c);
  p.due = std::max(std::max(c.cycles(), k.sound ? k.sound->now * 8 : 0) + std::max<u64>(p.due, 4000), k.replies.empty() ? 0 : k.replies.back().due);  // starting a module puts the IOP ahead
  soon(c, p.due); k.replies.push_back(std::move(p));
}
// The reset packet names the replacement image the IOP restarts with; its module list decides which service versions answer.
inline void iopReset(Ctx& c, const u8* raw, u32 size) {
  auto& k = K(c);
  std::string arg = size > 24 ? std::string(reinterpret_cast<const char*>(raw + 24), strnlen(reinterpret_cast<const char*>(raw + 24), size - 24)) : "";
  note(c, "SIF command: IOP reset requested, argument \"%s\"", arg.c_str());
  k.iopModules.clear(); k.iopHeap.clear(); k.loaded.clear(); k.sound.reset(); k.moduleIds.clear(); k.moduleConstants.clear();
  size_t disc = arg.find("cdrom"), colon = disc == arg.npos ? disc : arg.find(':', disc);
  const IsoFile* f = gDisc && colon != arg.npos ? gDisc->find(arg.substr(colon + 1)) : nullptr;
  if (!f) { note(c, "no replacement image on the disc for this reset"); return; }
  for (auto& m : iopImage(gDisc->read(*f))) {
    std::string rel; for (auto& r : m.releases) rel += " " + r;
    note(c, "  IOP image module %s \"%s\" version %u.%u size %zu release strings:%s", m.file.c_str(), m.name.c_str(), m.version >> 8, m.version & 255, m.size, rel.c_str());
    k.iopModules.push_back(m);
  }
}
inline void sifCommand(Ctx& c, const u8* raw, u32 size) {
  auto& k = K(c);
  u32 w[28]{}; std::memcpy(w, raw, std::min<u32>(size, sizeof w));
  auto end = [&](u32 cid, u32 server, u32 buf) {
    sifReply(c, {{64, 0, 0x80000008, 0, w[4], w[5], w[6], w[7], cid, server, buf, 0, 0, 0, 0, 0}, 0, {}, 0});
  };
  switch (w[2]) {
    case 0x80000000: k.eeCmd = w[4]; note(c, "SIF command: change EE buffer"); break;
    case 0x80000002:
      note(c, "SIF command: init opt=%u", w[3]);
      if (!w[3]) k.eeCmd = w[4]; else sifReply(c, {{24, 0, 0x80000001, 0, 0, 1}, 0, {}, 0});
      break;
    case 0x80000001: break;
    case 0x80000003: iopReset(c, raw, size); k.iopBoot = c.cycles() + 3000000; k.servers.clear(); k.replies.clear(); soon(c, k.iopBoot); break;
    case 0x80000009: {
      u32 sid = w[8];
      if (k.sound && k.sound->servers.count(sid)) { k.servers[sid] = k.sound->servers[sid].buffer; end(w[2], sid, k.servers[sid]); }
      else if (k.sound && !rpcOwner(k, sid).empty() && !moduleReplaced(rpcOwner(k, sid))) end(w[2], 0, 0);  // its module has not registered it yet; the client asks again
      else if (rpcKnown(sid) || rpcLoaded(k, sid)) { if (!k.servers.count(sid)) k.servers[sid] = 0x20000 + u32(k.servers.size()) * 0x4000; end(w[2], sid, k.servers[sid]); }
      else {
        note(c, "RPC bind to IOP service 0x%08x: not implemented", sid);
        for (auto& [name, ids] : k.moduleConstants) {  // service-like numbers the loaded modules build, for finding the owner
          std::string s;
          for (u32 v : ids) if (v >> 16 == sid >> 16) { char b[12]; std::snprintf(b, sizeof b, " %08x", v); s += b; }
          note(c, "  loaded module \"%s\" builds:%.180s", name.c_str(), s.c_str());
        }
        end(w[2], 0, 0);
      }
      break;
    }
    case 0x8000000A: {  // the bind reply hands out the service id as its server handle
      u32 sid = w[13], recv = w[10] & 0x1FFFFFFF, size = w[11];
      if (k.sound && k.sound->request({sid, w[8], w[9], recv, size, w[12], w[5] & 0x1FFFFFFF, {w[4], w[5], w[6], w[7]}})) {
        note(c, "sound service 0x%08x function 0x%x send=%u receive=%u", sid, w[8], w[9], size);
        k.rpcCalls++;
        break;
      }
      std::vector<u32> out(size / 4 + 1);
      if (!k.servers.count(sid) || u64(recv) + size > kRam || !rpcServe(c, sid, w[8], &k.iop[k.servers[sid]], out)) {
        note(c, "RPC call to service 0x%08x (%s) function %u send=%u receive=%u mode=%u: not implemented", sid, rpcOwner(k, sid).c_str(), w[8], w[9], size, w[12]);
        if (k.servers.count(sid)) {
          u32 q[8]; std::memcpy(q, &k.iop[k.servers[sid]], 32);
          note(c, "  request words 0x%x 0x%x 0x%x 0x%x 0x%x 0x%x 0x%x 0x%x, reply to 0x%08x", q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], recv);
        }
        c.halt(Stop::Rpc, sid, w[8]);
        break;
      }
      note(c, "RPC service 0x%08x function %u served, reply to 0x%08x", sid, w[8], recv);
      k.rpcCalls++;
      if (size) std::memcpy(&c.ram[recv], out.data(), size);
      if (w[12]) end(w[2], sid, k.servers[sid]);
      else if (u32 pkt = w[5] & 0x1FFFFFFF; pkt + 28 <= kRam) { std::memset(&c.ram[pkt + 16], 0, 4); std::memset(&c.ram[pkt + 24], 0, 4); }  // no reply wanted: release the packet
      for (auto& p : k.later) sifReply(c, std::move(p));
      k.later.clear();
      break;
    }
    default: note(c, "SIF command 0x%08x size %u: no handler", w[2], size);
  }
}
inline u32 sifSetDma(Ctx& c, u32 list, u32 n) {
  auto& k = K(c);
  if (k.iop.empty()) k.iop.resize(kIopRam);
  soundRun(c);
  for (u32 i = 0; i < n && c.stop == Stop::None; i++) {
    u32 src = c.load<u32>(list + i * 16), dst = c.load<u32>(list + i * 16 + 4) & 0x1FFFFFFF, size = c.load<u32>(list + i * 16 + 8);
    u32 sz = (size + 15) & ~15u;
    u8* s = c.map(src & 0x1FFFFFFF, sz);
    if (!s || dst + u64(sz) > kIopRam) { c.halt(Stop::Fault, s ? dst : src, 7); break; }
    std::memcpy(&k.iop[dst], s, sz);
    if (dst == kIopCmd) sifCommand(c, s, sz);
  }
  return k.dmaId++;
}

// Interrupts ---------------------------------------------------------------------------------------------------------
inline bool nextCall(Ctx& c) {
  auto& k = K(c);
  if (k.calls.empty()) return false;
  Call h = k.calls.front(); k.calls.pop_front();
  c.r[4].d[0] = sx(h.a0); c.r[5].d[0] = sx(h.a1); c.r[28].d[0] = sx(h.gp); c.r[29].d[0] = sx(kIntStack - 0x100); c.r[31].d[0] = sx(kKernRet);
  c.pc = h.fn;
  return true;
}
inline bool deliver(Ctx& c) {
  auto& k = K(c);
  if (k.inInt || !(c.cop0[12] & 0x10000)) return false;
  for (u32 i = 0; i < 16; i++) {
    if (k.pendIntc >> i & 1 && k.intcMask >> i & 1) {
      k.pendIntc &= ~(1u << i); k.intcStat &= ~(1u << i);
      for (auto& h : k.intc[i]) k.calls.push_back({h.fn, i, h.arg, h.gp});
    }
    if (k.pendDmac >> i & 1 && k.dmacMask >> i & 1) {
      k.pendDmac &= ~(1u << i); k.dStat &= ~(1u << i);
      for (auto& h : k.dmac[i]) k.calls.push_back({h.fn, i, h.arg, h.gp});
    }
  }
  if (k.calls.empty()) return false;
  k.inInt = true; k.interrupts++; k.intThread = k.cur; k.intRegs.save(c);
  return nextCall(c);
}
bool eeEvent(Ctx& c) {
  auto& k = K(c);
  u64 now = c.cycles();
  soundRun(c);
  if (now >= k.nextStart) {
    static const u64 stopField = std::getenv("FIELD") ? std::strtoull(std::getenv("FIELD"), nullptr, 10) : ~0ull;
    if (k.gif.capture) {
      std::vector<std::pair<u32, u64>> display;
      for (u32 n : {0x0, 0x2, 0x7, 0x8, 0x9, 0xA, 0xE}) display.push_back({n, k.io[0x12000000 + n * 16] | u64(k.io[0x12000004 + n * 16]) << 32});
      k.gif.field(display, k.vblanks & 1);
      if (k.vblanks >= stopField) k.gif.capture = false;
    }
    if (c.verbose) {
      auto& a = k.activity; size_t at = size_t(k.vblanks / 50);
      if (a.size() <= at) a.resize(at + 1);
      const u64 total[4] = {k.gif.prims, k.gif.kicks, k.gif.imageQw, k.vuStarts};
      for (int i = 0; i < 4; i++) { a[at][i] += total[i] - k.counted[i]; k.counted[i] = total[i]; }
    }
    if (gOnField) gOnField(c);
    if (k.vblanks >= gStopField) c.halt(Stop::Budget, c.pc);
    k.nextStart += kFrame; k.vblanks++; k.csr |= 8; k.intcStat |= 4; k.pendIntc |= 4;
    if (k.vsyncFlag[0]) c.store<u32>(u32(k.vsyncFlag[0]), 1);
    if (k.vsyncFlag[1]) c.store<u64>(u32(k.vsyncFlag[1]), eeMmioReadImpl(c, 0x12001000));
    k.vsyncFlag[0] = k.vsyncFlag[1] = 0;
    if (~u32(k.imr >> 8) & 8) { k.intcStat |= 1; k.pendIntc |= 1; }
    // The pad driver refreshes one half of each double-buffered 128-byte status area per field; +88 is its frame counter.
    if (!k.pads.empty()) k.padFrame++;
    for (auto& [port, pad] : k.pads)
      if (u8* p = c.map(pad.area + (k.padFrame & 1) * 128, 128)) {
        if (port == 0 && gPadInput) { pad.fill(p, gPadInput(k.vblanks), k.padFrame); pad.age++; pad.busy -= pad.busy != 0; }
        else { std::memset(p, 0, 128); std::memcpy(p + 88, &k.padFrame, 4); }  // nothing plugged in
      }
  }
  if (now >= k.nextEnd) { k.nextEnd += kFrame; k.intcStat |= 8; k.pendIntc |= 8; if (k.sound) k.sound->blank(); }
  for (u32 t = 0; t < 4; t++) if (now >= k.timerDue[t]) timerFire(c, t);
  if (k.iopBoot && now >= k.iopBoot) { k.iopBoot = 0; k.sif[4] |= 0x70000; note(c, "IOP reset complete"); }
  while (!k.dmaDone.empty() && k.dmaDone.begin()->first <= now) {
    u32 m = k.dmaDone.begin()->second; k.dmaDone.erase(k.dmaDone.begin());
    static constexpr u32 b[] = {0x10008000, 0x10009000, 0x1000A000, 0x1000B000, 0x1000B400, 0x1000C000, 0x1000C400, 0x1000C800, 0x1000D000, 0x1000D400};
    for (u32 i = 0; i < 10; i++) if (m >> i & 1) k.io[b[i]] &= ~0x100u;
    k.dStat |= m; k.pendDmac |= m;
  }
  if (!k.replies.empty() && k.replies.front().due <= now && k.eeCmd && !(k.pendDmac >> 5 & 1) && !k.inInt) {
    u8* p = c.map(k.eeCmd & 0x1FFFFFFF, 128);
    if (p && !p[0]) {
      auto& r = k.replies.front();
      if (u8* d = r.data.empty() ? nullptr : c.map(r.dst, u32(r.data.size() * 4))) std::memcpy(d, r.data.data(), r.data.size() * 4);
      std::memcpy(p, r.cmd.data(), r.cmd.size() * 4); k.replies.pop_front(); k.dStat |= 32; k.pendDmac |= 32;
    }
  }
  bool moved = deliver(c);
  u64 at = std::min(k.nextStart, k.nextEnd);
  for (u64 d : k.timerDue) at = std::min(at, d);
  if (k.iopBoot) at = std::min(at, k.iopBoot);
  if (k.sound) at = std::min(at, now + kSoundStep);
  if (!k.dmaDone.empty()) at = std::min(at, k.dmaDone.begin()->first);
  if ((k.pendIntc & k.intcMask) || (k.pendDmac & k.dmacMask)) at = std::min(at, now + 256);
  if (!k.replies.empty()) at = std::min(at, std::max(now + 256, k.replies.front().due));
  c.nextEvent = ~0ull; soon(c, at);
  return moved;
}

inline void callBuiltin(Ctx& c, u32 at, s32 n);
// Handles the pseudo addresses used by the kernel. False when c.pc is an ordinary address.
inline bool eeKernelPc(Ctx& c) {
  auto& k = K(c);
  if (c.pc == kKernRet) {
    auto& fr = k.inInt ? k.intFrames : k.threads[k.cur].frames;
    if (!fr.empty()) { c.r[31].d[0] = fr.back().ra; c.pc = fr.back().pc; fr.pop_back(); return true; }
    if (!k.inInt) { c.halt(Stop::Undiscovered, c.pc); return true; }
    if (nextCall(c)) return true;
    k.inInt = false; k.intRegs.restore(c);
    reschedule(c);
    return true;
  }
  if (c.pc == kIdle) {
    k.idles++;
    if ((c.budget -= 200) <= 0) { c.halt(Stop::Budget, c.pc); return true; }
    if (c.nextEvent > c.blocks) c.skipped += (c.nextEvent - c.blocks) * 8;
    if (!eeEvent(c)) reschedule(c);
    return true;
  }
  if (c.pc >= kSysStub && c.pc < kSysStub + 256 * 8) {  // guest code calling a kernel entry it looked up
    u32 n = (c.pc - kSysStub) / 8;
    c.pc = c.r[31].w[0];
    callBuiltin(c, c.pc, s32(n));
    return true;
  }
  return false;
}

inline void callBuiltin(Ctx& c, u32 at, s32 sn) {
  auto& k = K(c);
  const u32 n = u32(sn < 0 ? -sn : sn), a0 = c.r[4].w[0], a1 = c.r[5].w[0], a2 = c.r[6].w[0], a3 = c.r[7].w[0];
  auto thread = [&](u32 id) -> Thread* { return id && id < k.threads.size() && k.threads[id].status ? &k.threads[id] : nullptr; };
  auto self = [&]() -> Thread& { return k.threads[k.cur]; };
  auto sema = [&]() -> Sema* { return a0 < k.semas.size() && k.semas[a0].live ? &k.semas[a0] : nullptr; };
  auto unwait = [&](Thread& t, u32 id) { if (t.sema >= 0) { auto& q = k.semas[t.sema].waiters; q.erase(std::remove(q.begin(), q.end(), int(id)), q.end()); } };
  auto wait = [&](int s) { self().status = ThWait; self().sema = s; reschedule(c); };
  switch (n) {
    case 0x02: note(c, "SetGsCrt interlace=%u mode=0x%x field=%u", a0, a1, a2); ret(c, 0); break;
    case 0x04: note(c, "Exit(%d) from pc=0x%08x", s32(a0), at); c.halt(Stop::Returned, at, a0); break;
    case 0x10: case 0x12: {
      auto& v = (n == 0x10 ? k.intc : k.dmac)[a0];
      Handler h{k.nextHandler++, a1, a3, c.r[28].w[0]};
      if (s32(a2) == 0) v.insert(v.begin(), h); else v.push_back(h);
      note(c, "%s handler cause=%u fn=0x%08x", n == 0x10 ? "INTC" : "DMAC", a0, a1);
      ret(c, h.id); break;
    }
    case 0x11: case 0x13: {
      auto& v = (n == 0x11 ? k.intc : k.dmac)[a0];
      std::erase_if(v, [&](auto& h) { return h.id == int(a1); });
      ret(c, s64(v.size())); break;
    }
    case 0x14: case 0x1A: ret(c, !(k.intcMask >> a0 & 1)); k.intcMask |= 1u << (a0 & 31); soon(c, c.cycles()); break;
    case 0x15: case 0x1B: ret(c, k.intcMask >> a0 & 1); k.intcMask &= ~(1u << (a0 & 31)); break;
    case 0x16: case 0x1C: ret(c, !(k.dmacMask >> a0 & 1)); k.dmacMask |= 1u << (a0 & 31); soon(c, c.cycles()); break;
    case 0x17: case 0x1D: ret(c, k.dmacMask >> a0 & 1); k.dmacMask &= ~(1u << (a0 & 31)); break;
    case 0x20: {
      Thread t; t.status = ThDormant;
      t.entry = c.load<u32>(a0 + 4); t.stack = c.load<u32>(a0 + 8); t.stackSize = c.load<u32>(a0 + 12); t.gp = c.load<u32>(a0 + 16);
      t.initPrio = t.prio = s32(c.load<u32>(a0 + 20)); t.attr = c.load<u32>(a0 + 28); t.option = c.load<u32>(a0 + 32);
      note(c, "CreateThread entry=0x%08x priority=%d", t.entry, t.initPrio);
      u32 id = 1; while (id < k.threads.size() && k.threads[id].status) id++;
      if (id > 255) { ret(c, -1); break; }
      if (id == k.threads.size()) k.threads.push_back(t); else k.threads[id] = t;
      ret(c, id); break;
    }
    case 0x21: if (auto t = thread(a0); t && t->status == ThDormant) { t->status = 0; ret(c, a0); } else ret(c, -1); break;
    case 0x22:
      if (auto t = thread(a0); t && t->status == ThDormant) { startThread(k, int(a0), a1); ret(c, a0); reschedule(c); } else ret(c, -1);
      break;
    case 0x23: case 0x24: self().status = n == 0x23 ? ThDormant : 0; reschedule(c); break;
    case 0x25: case 0x26: if (auto t = thread(a0); t && int(a0) != k.cur) { unwait(*t, a0); t->status = ThDormant; ret(c, a0); } else ret(c, -1); break;
    case 0x27: ret(c, k.dispatch); k.dispatch = false; break;
    case 0x28: ret(c, k.dispatch); k.dispatch = true; reschedule(c); break;
    case 0x29: case 0x2A:
      if (auto t = thread(a0 ? a0 : u32(k.cur)); t && a1 < 128) { ret(c, t->prio); t->prio = s32(a1); reschedule(c); } else ret(c, -1);
      break;
    case 0x2B: case 0x2C: ret(c, a0); if (self().prio == s32(a0) && self().status == ThRun) { self().status = ThReady; self().order = k.order++; reschedule(c); } break;
    case 0x2D: case 0x2E:
      if (auto t = thread(a0); t && (t->status & ThWait)) { unwait(*t, a0); t->regs.r[2].d[0] = ~0ull; ready(k, int(a0)); ret(c, a0); reschedule(c); } else ret(c, -1);
      break;
    case 0x2F: ret(c, k.cur); break;
    case 0x30: case 0x31: {
      auto t = thread(a0 ? a0 : u32(k.cur));
      if (!t) { ret(c, -1); break; }
      if (a1) {
        const u32 v[] = {t->status, t->entry, t->stack, t->stackSize, t->gp, u32(t->initPrio), u32(t->prio), t->attr, t->option,
                         !(t->status & ThWait) ? 0u : t->sema >= 0 ? 2u : 1u, u32(std::max(t->sema, 0)), u32(t->wakeups)};
        for (u32 i = 0; i < 12; i++) c.store<u32>(a1 + i * 4, v[i]);
      }
      ret(c, t->status); break;
    }
    case 0x32: ret(c, k.cur); if (self().wakeups > 0) self().wakeups--; else wait(-1); break;
    case 0x33: case 0x34:
      if (auto t = thread(a0); t && t->status != ThDormant) {
        ret(c, a0);
        if ((t->status & ThWait) && t->sema < 0) { ready(k, int(a0)); reschedule(c); } else t->wakeups++;
      } else ret(c, -1);
      break;
    case 0x35: case 0x36: if (auto t = thread(a0 ? a0 : u32(k.cur))) { ret(c, t->wakeups); t->wakeups = 0; } else ret(c, -1); break;
    case 0x37: case 0x38: if (auto t = thread(a0)) { ret(c, a0); t->status = ThSuspend | (t->status & ThWait); reschedule(c); } else ret(c, -1); break;
    case 0x39: case 0x3A:
      if (auto t = thread(a0); t && (t->status & ThSuspend)) { ret(c, a0); if (t->status & ThWait) t->status = ThWait; else { t->status = 0; ready(k, int(a0)); } reschedule(c); } else ret(c, -1);
      break;
    case 0x3C: {  // SetupThread(gp, stack, size, args, root)
      u32 top = a1 == 0xFFFFFFFFu ? kRam : a1 + a2;
      k.stackBase = top - a2;
      auto& t = self(); t.gp = a0; t.stack = k.stackBase; t.stackSize = a2;
      ret(c, s32(top - 0x2A0));  // the kernel reserves a thread context at the top
      break;
    }
    case 0x3D: k.heapEnd = a1 == 0xFFFFFFFFu ? k.stackBase : a0 + a1; ret(c, s32(k.heapEnd)); break;
    case 0x3E: ret(c, s32(k.heapEnd)); break;
    case 0x40: {
      Sema s{s32(c.load<u32>(a0 + 8)), s32(c.load<u32>(a0 + 4)), 0, c.load<u32>(a0 + 16), c.load<u32>(a0 + 20), true, {}};
      s.init = s.count;
      u32 id = 0; while (id < k.semas.size() && k.semas[id].live) id++;
      if (id > 255) { ret(c, -1); break; }
      if (id == k.semas.size()) k.semas.push_back(s); else k.semas[id] = s;
      ret(c, id); break;
    }
    case 0x41: case 0x49: {
      auto s = sema();
      if (!s) { ret(c, -1); break; }
      ret(c, a0); s->live = false;
      for (int w : s->waiters) { k.threads[w].regs.r[2].d[0] = ~0ull; ready(k, w); }
      s->waiters.clear(); reschedule(c); break;
    }
    case 0x42: case 0x43: {
      auto s = sema();
      if (!s) { ret(c, -1); break; }
      ret(c, a0);
      if (!s->waiters.empty()) { int w = s->waiters.front(); s->waiters.pop_front(); ready(k, w); reschedule(c); } else s->count++;
      break;
    }
    case 0x44: case 0x45: case 0x46: {
      auto s = sema();
      if (!s) { ret(c, -1); break; }
      ret(c, a0);
      if (s->count > 0) s->count--;
      else if (n != 0x44) ret(c, -1);
      else if (k.inInt) c.halt(Stop::Syscall, at, n);
      else { s->waiters.push_back(k.cur); wait(int(a0)); }
      break;
    }
    case 0x47: case 0x48: {
      auto s = sema();
      if (!s) { ret(c, -1); break; }
      const u32 v[] = {u32(s->count), u32(s->max), u32(s->init), u32(s->waiters.size()), s->attr, s->option};
      for (u32 i = 0; i < 6; i++) c.store<u32>(a1 + i * 4, v[i]);
      ret(c, a0); break;
    }
    // Console settings: 4:3, RGB, non-Japanese browser (bit 4), config version 1 (bit 13), English (bit 16), GMT.
    case 0x4A: k.osd = c.load<u32>(a0); ret(c, 0); break;
    case 0x4B: c.store<u32>(a0, k.osd); ret(c, 0); break;
    case 0x6E: for (u32 i = 0; i < a1 && a2 + i < 4; i++) k.osd2[a2 + i] = c.load<u8>(a0 + i); ret(c, s32(a1)); break;
    case 0x6F: for (u32 i = 0; i < a1; i++) c.store<u8>(a0 + i, a2 + i < 4 ? k.osd2[a2 + i] : 0); ret(c, s32(a1)); break;
    case 0x64: case 0x68: ret(c, 0); break;  // cache maintenance: code is translated ahead of time
    case 0x6B: ret(c, 0); break;  // SifStopDma: no transfer is ever in flight between calls
    case 0x70: ret(c, s64(k.imr)); break;
    case 0x71: ret(c, s64(k.imr)); k.imr = c.r[4].d[0]; break;
    case 0x73: k.vsyncFlag[0] = a0; k.vsyncFlag[1] = a1; ret(c, 0); break;
    case 0x74:
      note(c, "SetSyscall index=0x%x handler=0x%08x", a0, a1);
      if (a0 < 256 || a0 == kTimer3Slot) c.store<u32>(kSysTable + a0 * 4, a1); else c.halt(Stop::Syscall, at, n);
      // The retail call has no bounds check, and SCE's alarm library relies on this index reaching the Timer 3 interrupt slot.
      if (a0 == kTimer3Slot) k.intc[12] = {{0, a1, 0, c.r[28].w[0]}};
      ret(c, 0); break;
    case 0x76: ret(c, -1); break;  // SifDmaStat: transfers complete immediately
    case 0x77: ret(c, sifSetDma(c, a0, a1)); break;
    case 0x78: ret(c, 0); break;
    case 0x79: if (a0 == 4) k.sif[4] &= ~a1; else k.sif[a0] = a1; ret(c, 0); break;
    case 0x7A: ret(c, s32(k.sif[a0])); break;
    case 0x7C:  // Deci2Call: only the console output function. The text is counted, not shown.
      if (a0 != 0x10) { note(c, "Deci2Call function 0x%x: not implemented", a0); c.halt(Stop::Syscall, at, n); break; }
      k.consoleLines++; ret(c, 0); break;
    case 0x7F: ret(c, kRam); break;
    default: note(c, "syscall 0x%x args 0x%x 0x%x 0x%x 0x%x: not implemented", n, a0, a1, a2, a3); c.halt(Stop::Syscall, at, n);
  }
}

void eeSyscall(Ctx& c, u32 at) {
  auto& k = K(c);
  s32 n = s32(c.r[3].w[0]);
  u32 idx = u32(n < 0 ? -n : n);
  c.syscalls++; k.sysHist[idx]++;
  c.pc = at + 4;
  if (idx >= 256) { c.halt(Stop::Syscall, at, idx); return; }
  u32 fn = c.load<u32>(kSysTable + idx * 4);
  if (fn == kSysStub + idx * 8) { callBuiltin(c, at, n); return; }
  // A handler the game installed: run the game's own translated code and come back through kKernRet.
  k.guestHandlers++;
  note(c, "guest handler for syscall 0x%x at 0x%08x args 0x%x 0x%x 0x%x", idx, fn, c.r[4].w[0], c.r[5].w[0], c.r[6].w[0]);
  (k.inInt ? k.intFrames : k.threads[k.cur].frames).push_back({c.r[31].d[0], at + 4});
  c.r[31].d[0] = sx(kKernRet);
  c.pc = fn;
}
}  // namespace ee
